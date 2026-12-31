"""The focus-stack decision: which frames to use and which frame sets the framing.

The model sees one thumbnail per frame plus a focus map (each pixel coloured by the frame
that is sharpest there), and per frame: share of the result it would supply, its peak
sharpness relative to the sharpest frame, magnification relative to the first frame (focus
breathing) and how well it aligned. It decides the reference frame, frames to leave out
(wind moved the subject, the camera was bumped, a frame is soft everywhere) and whether to
align. The rule fallback drops frames that supply almost nothing and are soft everywhere or
failed to align, and frames on the most magnified frame so no borders show.

The photographer can mark areas (`load_areas`): where to measure alignment and exposure, and
what to take whole from one frame. They are given, not decided: a frame that supplies an area
cannot be excluded.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

if TYPE_CHECKING:
    from lumora.multi.focus import FocusAreas

MAX_FRAMES = 24
SOFT_REL = 0.35  # rule: peak sharpness below this share of the best frame is "soft"
MIN_COVERAGE_PCT = 1.0
MIN_CORRELATION = 0.8


def load_areas(spec: dict[str, Any], shape: tuple[int, int], n: int) -> FocusAreas:
    """Read the masks of a tool's `areas` argument for `n` frames of `shape` (H, W)."""
    from lumora.multi.focus import FocusAreaError, FocusAreas

    take = spec.get("take") or []
    bad = [t["frame"] for t in take if not 0 <= t["frame"] < n]
    if bad:
        raise FocusAreaError(f"take: there is no frame {bad[0]} (frames 0..{n - 1})")
    align, exposure = (_read_area(spec[k], shape) if spec.get(k) else None
                       for k in ("align", "exposure"))
    return FocusAreas(align, exposure, [(t["frame"], _read_area(t, shape)) for t in take])


def _read_area(m: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    import cv2

    from lumora.ai.frames import read_mask
    from lumora.multi.focus import FocusAreaError

    name = Path(m["path"]).name
    try:
        mask = read_mask(Path(m["path"]))
    except FileNotFoundError:
        raise FocusAreaError(f"mask {name} does not exist") from None
    except (AttributeError, cv2.error):
        raise FocusAreaError(f"mask {name} is not an image") from None
    h, w = mask.shape
    if abs(w / h - shape[1] / shape[0]) > 0.01 * shape[1] / shape[0]:
        raise FocusAreaError(f"mask {name} is {w} x {h}, not the shape of the photos "
                             f"({shape[1]} x {shape[0]})")
    if mask.shape != shape:
        mask = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_AREA
                          if h > shape[0] else cv2.INTER_LINEAR)
    if m.get("invert"):
        mask = 1 - mask
    if not (mask >= 0.5).any():
        raise FocusAreaError(f"mask {name} is empty")
    return mask


class FocusFrame(BaseModel):
    index: int
    coverage_pct: float = Field(..., description="Share of pixels where this frame is sharpest")
    sharpness_rel: float = Field(..., description="Peak sharpness / best frame's (0..1)")
    magnification: float = Field(1.0, description="Scale relative to frame 0 (focus breathing)")
    alignment: float = Field(1.0, description="Alignment correlation to frame 0 (1 = perfect)")
    # only when the photographer gave an align area:
    alignment_ok: bool | None = Field(None, description="The frame lines up on the align area")
    residual_px: float | None = Field(None, description="Median miss there, in px of the frames")


class FocusRequest(BaseModel):
    frames: list[FocusFrame]
    prompt: str | None = None
    required: list[int] = Field([], description="Frames that supply an area the photographer "
                                                "marked: they cannot be excluded")
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class FocusPlan(BaseModel):
    reference: int = Field(0, description="Frame whose framing the result keeps")
    exclude: list[int] = Field([], description="Frames to leave out")
    align: bool = True
    reason: str = ""


SYSTEM = """You decide how to focus-stack a set of frames shot at different focus distances.
You get one thumbnail per frame (in index order) followed by a focus map: each pixel coloured
by the frame that is sharpest there (frame 0 = dark blue ... last frame = dark red, rainbow
order). Measurements per frame: coverage_pct (share of the result it supplies), sharpness_rel
(its peak sharpness relative to the sharpest frame), magnification relative to frame 0 (focus
breathing) and alignment (correlation with frame 0; below ~0.8 the alignment failed).
Decide:
- reference: the frame whose framing the result keeps. With focus breathing pick the most
  magnified frame so no empty borders appear.
- exclude: frames to leave out: the subject moved (wind, insects), the camera was bumped,
  alignment failed, or a frame is soft everywhere and only adds blur. Never exclude the
  reference; at least 2 frames must remain.
- align: false only for a locked-off rig where alignment would make things worse.
Answer with one JSON object only:
{"reference": int, "exclude": [int], "align": bool, "reason": str}"""


def _misaligned(f: FocusFrame) -> bool:
    return f.alignment < MIN_CORRELATION if f.alignment_ok is None else not f.alignment_ok


class FocusStackTask(AITask[FocusRequest, FocusPlan]):
    name = "focus"
    old_names = ("focus_stack",)
    output = FocusPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: FocusRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.frames)} frames. Images 0..N-1 are the frames, the last image is "
                 "the focus map."]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        if req.required:
            lines.append(f"The photographer takes marked areas whole from frames {req.required} "
                         "(the focus map shows them): do not exclude these.")
        if any(f.alignment_ok is not None for f in req.frames):
            lines.append("Alignment was measured only on an area that stands still: alignment is "
                         "the share of it that agrees on one move, residual_px the median miss; "
                         "alignment_ok false means the frame cannot be stacked aligned.")
        lines += [json.dumps(f.model_dump(exclude_none=True)) for f in req.frames]
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: FocusRequest, out: FocusPlan) -> None:
        n = len(req.frames)
        if not 0 <= out.reference < n:
            raise TaskError(f"reference must be a frame index 0..{n - 1}")
        bad = [i for i in out.exclude if not 0 <= i < n]
        if bad:
            raise TaskError(f"exclude has unknown frame indices {bad}")
        if out.reference in out.exclude:
            raise TaskError("the reference frame cannot be excluded")
        needed = sorted(set(out.exclude) & set(req.required))
        if needed:
            raise TaskError(f"frame {needed[0]} supplies an area the photographer marked and "
                            "cannot be excluded")
        if n - len(set(out.exclude)) < 2:
            raise TaskError("at least 2 frames must remain after exclusions")

    def fallback(self, req: FocusRequest) -> FocusPlan:
        exclude = [f.index for f in req.frames
                   if f.coverage_pct < MIN_COVERAGE_PCT and f.index not in req.required
                   and (f.sharpness_rel < SOFT_REL or _misaligned(f))]
        if len(req.frames) - len(exclude) < 2:
            exclude = []
        kept = [f for f in req.frames if f.index not in exclude]
        ref = max(kept, key=lambda f: (round(f.magnification, 3), -f.index)).index
        why = f", dropped {exclude} (soft everywhere or misaligned)" if exclude else ""
        return FocusPlan(reference=ref, exclude=exclude, align=True,
                         reason=f"rule: most magnified frame as reference{why}")

    def confidence(self, req: FocusRequest, out: FocusPlan) -> float:
        kept = [f for f in req.frames if f.index not in out.exclude]
        if any(_misaligned(f) for f in kept):
            return 0.4
        return 0.9 if len(out.exclude) * 2 <= len(req.frames) else 0.5

    def dump(self, req: FocusRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> FocusRequest:
        return FocusRequest.model_validate({**data, "thumbnails": images})


FOCUS_TASK = register_task(FocusStackTask())


def focus_map_jpeg(idx: np.ndarray, n: int) -> bytes:
    import cv2

    from lumora.ai.frames import THUMB_MAX_SIDE, downscale
    from lumora.ai.request import encode_jpeg

    u8 = (idx.astype(np.float32) * (255.0 / max(n - 1, 1))).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    small = downscale(rgb.astype(np.float32) / 255.0, THUMB_MAX_SIDE)
    return encode_jpeg(small)


def build_focus_request(frames: Sequence[np.ndarray], prompt: str | None = None,
                        max_side: int = 1024, areas: FocusAreas | None = None) -> FocusRequest:
    """Align and measure downscaled copies of a focus bracket and package it for a model."""
    from lumora.ai.frames import downscale, thumbnail_jpeg
    from lumora.multi.align import align_affine
    from lumora.multi.focus import focus_energy

    if not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"a focus stack needs 2..{MAX_FRAMES} frames")
    small = [downscale(f, max_side) for f in frames]
    if areas:
        return _build_with_areas(frames, small, prompt, areas, max_side)
    aligned, info = align_affine(small, 0, max_side)
    energy = focus_energy(aligned)
    idx = np.argmax(energy, axis=0)
    infos = _measure(energy, idx, info)
    thumbs = [thumbnail_jpeg(f) for f in small] + [focus_map_jpeg(idx, len(frames))]
    return FocusRequest(frames=infos, prompt=prompt, thumbnails=thumbs)


def _measure(energy: np.ndarray, idx: np.ndarray, info: list[dict]) -> list[FocusFrame]:
    peaks = np.array([float(np.percentile(e, 95)) for e in energy])
    peaks = peaks / max(float(peaks.max()), 1e-12)
    return [FocusFrame(index=i, coverage_pct=round(float((idx == i).mean() * 100), 2),
                       sharpness_rel=round(float(peaks[i]), 3),
                       magnification=round(info[i]["scale"], 4),
                       alignment=round(info[i]["correlation"], 3))
            for i in range(len(energy))]


def _build_with_areas(frames: Sequence[np.ndarray], small: list[np.ndarray], prompt: str | None,
                      areas: FocusAreas, max_side: int) -> FocusRequest:
    from lumora.ai.frames import downscale, thumbnail_jpeg
    from lumora.multi.focus import FocusAreas, area_energy, prepare_areas

    def fit(m: np.ndarray | None) -> np.ndarray | None:
        return None if m is None else downscale(m, max_side)

    p = prepare_areas(small, FocusAreas(fit(areas.align), fit(areas.exposure),
                                        [(k, fit(m)) for k, m in areas.take]))
    energy = area_energy(p)
    idx = np.where(p.owner >= 0, p.owner, np.argmax(energy, axis=0))
    checked = areas.align is not None
    infos = _measure(energy, idx, [
        {"scale": r.get("scale", 1.0),
         "correlation": r.get("agree_pct", 100.0) / 100 if checked else r.get("correlation", 1.0)}
        for r in p.info])
    if checked:
        full = max(frames[0].shape[:2]) / max(small[0].shape[:2])
        for f, r in zip(infos, p.info, strict=True):
            f.alignment_ok = r["ok"]
            if r.get("residual_px") is not None:
                f.residual_px = round(r["residual_px"] * full, 2)
    thumbs = [thumbnail_jpeg(f) for f in small] + [focus_map_jpeg(idx, len(frames))]
    return FocusRequest(frames=infos, prompt=prompt, thumbnails=thumbs,
                        required=sorted({k for k, _ in areas.take}))


def execute_focus(frames: Sequence[np.ndarray], plan: FocusPlan,
                  align: bool | None = None) -> np.ndarray:
    from lumora.multi.focus import stack_pyramid

    keep = [i for i in range(len(frames)) if i not in set(plan.exclude)]
    do_align = plan.align if align is None else (plan.align and align)
    return stack_pyramid([frames[i] for i in keep], align=do_align,
                         ref_index=keep.index(plan.reference))


def execute_focus_areas(frames: Sequence[np.ndarray], plan: FocusPlan, areas: FocusAreas,
                        align: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """`execute_focus` guided by the photographer's areas. Returns the stack and the report of
    `stack_areas`, with frames numbered as in `frames`. Raises FocusAreaError."""
    from lumora.multi.focus import FocusAreaError, FocusAreas, stack_areas

    keep = [i for i in range(len(frames)) if i not in set(plan.exclude)]
    lost = [k for k, _ in areas.take if k not in keep]
    if lost:
        raise FocusAreaError(f"frame {lost[0]} supplies an area but the plan excludes it")
    return stack_areas([frames[i] for i in keep],
                       FocusAreas(areas.align, areas.exposure,
                                  [(keep.index(k), m) for k, m in areas.take]),
                       align=plan.align and align, ref_index=keep.index(plan.reference),
                       labels=keep)
