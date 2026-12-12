"""The focus-stack decision: which frames to use and which frame sets the framing.

The model sees one thumbnail per frame plus a focus map (each pixel coloured by the frame
that is sharpest there), and per frame: share of the result it would supply, its peak
sharpness relative to the sharpest frame, magnification relative to the first frame (focus
breathing) and how well it aligned. It decides the reference frame, frames to leave out
(wind moved the subject, the camera was bumped, a frame is soft everywhere) and whether to
align. The rule fallback drops frames that supply almost nothing and are soft everywhere or
failed to align, and frames on the most magnified frame so no borders show.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

MAX_FRAMES = 24
SOFT_REL = 0.35  # rule: peak sharpness below this share of the best frame is "soft"
MIN_COVERAGE_PCT = 1.0
MIN_CORRELATION = 0.8


class FocusFrame(BaseModel):
    index: int
    coverage_pct: float = Field(..., description="Share of pixels where this frame is sharpest")
    sharpness_rel: float = Field(..., description="Peak sharpness / best frame's (0..1)")
    magnification: float = Field(1.0, description="Scale relative to frame 0 (focus breathing)")
    alignment: float = Field(1.0, description="Alignment correlation to frame 0 (1 = perfect)")


class FocusRequest(BaseModel):
    frames: list[FocusFrame]
    prompt: str | None = None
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


class FocusStackTask(AITask[FocusRequest, FocusPlan]):
    name = "focus_stack"
    output = FocusPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: FocusRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.frames)} frames. Images 0..N-1 are the frames, the last image is "
                 "the focus map."]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        lines += [json.dumps(f.model_dump()) for f in req.frames]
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
        if n - len(set(out.exclude)) < 2:
            raise TaskError("at least 2 frames must remain after exclusions")

    def fallback(self, req: FocusRequest) -> FocusPlan:
        exclude = [f.index for f in req.frames
                   if f.coverage_pct < MIN_COVERAGE_PCT
                   and (f.sharpness_rel < SOFT_REL or f.alignment < MIN_CORRELATION)]
        if len(req.frames) - len(exclude) < 2:
            exclude = []
        kept = [f for f in req.frames if f.index not in exclude]
        ref = max(kept, key=lambda f: (round(f.magnification, 3), -f.index)).index
        why = f", dropped {exclude} (soft everywhere or misaligned)" if exclude else ""
        return FocusPlan(reference=ref, exclude=exclude, align=True,
                         reason=f"rule: most magnified frame as reference{why}")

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
                        max_side: int = 1024) -> FocusRequest:
    """Align and measure downscaled copies of a focus bracket and package it for a model."""
    from lumora.ai.frames import downscale, thumbnail_jpeg
    from lumora.multi.align import align_affine
    from lumora.multi.focus import focus_energy

    if not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"a focus stack needs 2..{MAX_FRAMES} frames")
    small = [downscale(f, max_side) for f in frames]
    aligned, info = align_affine(small, 0, max_side)
    energy = focus_energy(aligned)
    idx = np.argmax(energy, axis=0)
    peaks = np.array([float(np.percentile(e, 95)) for e in energy])
    peaks = peaks / max(float(peaks.max()), 1e-12)
    infos = [FocusFrame(index=i, coverage_pct=round(float((idx == i).mean() * 100), 2),
                        sharpness_rel=round(float(peaks[i]), 3),
                        magnification=round(info[i]["scale"], 4),
                        alignment=round(info[i]["correlation"], 3))
             for i in range(len(frames))]
    thumbs = [thumbnail_jpeg(f) for f in small] + [focus_map_jpeg(idx, len(frames))]
    return FocusRequest(frames=infos, prompt=prompt, thumbnails=thumbs)


def execute_focus(frames: Sequence[np.ndarray], plan: FocusPlan,
                  align: bool | None = None) -> np.ndarray:
    from lumora.multi.focus import stack_pyramid

    keep = [i for i in range(len(frames)) if i not in set(plan.exclude)]
    do_align = plan.align if align is None else (plan.align and align)
    return stack_pyramid([frames[i] for i in keep], align=do_align,
                         ref_index=keep.index(plan.reference))
