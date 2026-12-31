"""The HDR merge decision: how to merge a bracketed set.

The model sees one thumbnail per frame plus a motion map, and per-frame measurements
(exposure, clipping, crushed shadows, how much of the frame moved relative to the middle
exposure). It decides the merge mode, the reference frame (whose copy of anything that moved
is kept), whether to remove ghosts, and which frames to leave out (e.g. a frame with a car's
headlights). The rule fallback picks radiance when exposure times are known, the middle
exposure as reference (a darker one if it clips heavily), and deghosts when anything moved.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

MAX_FRAMES = 9
MAX_REF_CLIPPED_PCT = 10.0  # rule: a reference clipping more than this steps darker
GHOST_PCT_TRIGGER = 0.3  # percent of the frame that moved before deghosting by default


class BracketFrame(BaseModel):
    index: int
    exposure_s: float | None = None
    relative_exposure: float = Field(..., description="Exposure relative to the middle frame")
    mean_luma: float
    clipped_pct: float
    crushed_pct: float
    ghost_pct: float = Field(0.0, description="Percent of the frame that disagrees with the "
                                              "middle exposure (motion)")


class HDRRequest(BaseModel):
    frames: list[BracketFrame]
    exposures_known: bool
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class HDRPlan(BaseModel):
    mode: Literal["radiance", "fusion"] = Field(
        "radiance", description="radiance: linear HDR for grading afterwards (most control); "
                                "fusion: natural display-ready blend, no tone mapping")
    reference: int = Field(..., description="Frame whose content wins where things moved")
    deghost: bool = True
    exclude: list[int] = Field([], description="Frames to leave out")
    reason: str = ""


SYSTEM = """You decide how to merge a bracketed exposure set into one image.
You get one thumbnail per frame (in index order) followed by a motion map: the middle
exposure with areas that moved between frames tinted red. Measurements per frame: exposure
time, exposure relative to the middle frame, mean display luma, % clipped highlights,
% crushed shadows, % of the frame that moved.
Decide:
- mode: "radiance" (linear HDR merge, best for further grading; needs exposures, which are
  estimated if EXIF is missing) or "fusion" (exposure fusion: natural, display-ready, no
  tone mapping; more forgiving with misalignment and strong motion).
- reference: the frame whose content is kept where things moved (waves, clouds, people,
  birds). Prefer a well exposed frame where the moving subject looks best.
- deghost: true when anything visibly moved (red areas in the motion map), else false.
- exclude: frames to leave out (badly misaligned, a passing car's headlights, a flash).
  Never exclude the reference; at least 2 frames must remain.
Answer with one JSON object only:
{"mode": "radiance"|"fusion", "reference": int, "deghost": bool, "exclude": [int],
 "reason": str}"""


class HDRMergeTask(AITask[HDRRequest, HDRPlan]):
    name = "hdr"
    old_names = ("hdr_merge",)
    output = HDRPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: HDRRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.frames)} frames; exposure times "
                 f"{'from EXIF' if req.exposures_known else 'unknown (estimated)'}."]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        lines.append("Images 0..N-1 are the frames, the last image is the motion map.")
        lines += [json.dumps(f.model_dump()) for f in req.frames]
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: HDRRequest, out: HDRPlan) -> None:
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

    def fallback(self, req: HDRRequest) -> HDRPlan:
        # The metered (middle) exposure, stepping darker while it clips a lot.
        by_exposure = sorted(req.frames, key=lambda f: f.relative_exposure)
        k = (len(by_exposure) - 1) // 2 if len(by_exposure) % 2 == 0 else len(by_exposure) // 2
        while k > 0 and by_exposure[k].clipped_pct > MAX_REF_CLIPPED_PCT:
            k -= 1
        ref = by_exposure[k].index
        moved = max(f.ghost_pct for f in req.frames) > GHOST_PCT_TRIGGER
        mode = "radiance" if req.exposures_known else "fusion"
        return HDRPlan(mode=mode, reference=ref, deghost=moved,
                       reason=f"rule: {mode}, metered exposure as reference"
                              + (", motion detected" if moved else ""))

    def confidence(self, req: HDRRequest, out: HDRPlan) -> float:
        """High when the bracket's exposures are known (EXIF) and all different."""
        if not req.exposures_known:
            return 0.4
        ev = [round(f.relative_exposure, 3) for f in req.frames]
        return 0.9 if len(set(ev)) == len(ev) else 0.5

    def dump(self, req: HDRRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> HDRRequest:
        return HDRRequest.model_validate({**data, "thumbnails": images})


HDR_TASK = register_task(HDRMergeTask())


def build_hdr_request(frames: Sequence[np.ndarray], exposure_s: Sequence[float] | None,
                      prompt: str | None = None, max_side: int = 1024) -> HDRRequest:
    """Measure a bracket on downscaled copies and package it for a model."""
    from lumora.core.frames import downscale, exposure_measures, overlay_jpeg, thumbnail_jpeg
    from lumora.multi.hdr import default_reference, estimate_exposures, ghost_masks

    if not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"an HDR bracket needs 2..{MAX_FRAMES} frames")
    small = [downscale(f, max_side) for f in frames]
    if exposure_s is not None:
        mid = default_reference(exposure_s)
        rel = [float(t) / float(exposure_s[mid]) for t in exposure_s]
    else:
        rel = estimate_exposures(small)
        mid = default_reference(rel)
    masks = ghost_masks(small, rel, mid)
    infos = [BracketFrame(index=i, exposure_s=None if exposure_s is None else exposure_s[i],
                          relative_exposure=round(rel[i], 4),
                          ghost_pct=round(float((m > 0.5).mean() * 100), 2),
                          **exposure_measures(f))
             for i, (f, m) in enumerate(zip(small, masks, strict=True))]
    motion = np.maximum.reduce(masks)
    thumbs = [thumbnail_jpeg(f) for f in small] + [overlay_jpeg(small[mid], motion)]
    return HDRRequest(frames=infos, exposures_known=exposure_s is not None, prompt=prompt,
                      thumbnails=thumbs)


def execute_hdr(frames: Sequence[np.ndarray], exposure_s: Sequence[float] | None,
                plan: HDRPlan, align: bool = True) -> np.ndarray:
    """Merge `frames` as the plan says (deterministic)."""
    from lumora.multi.hdr import fuse, merge_radiance

    keep = [i for i in range(len(frames)) if i not in set(plan.exclude)]
    fs = [frames[i] for i in keep]
    ts = None if exposure_s is None else [exposure_s[i] for i in keep]
    ref = keep.index(plan.reference)
    if plan.mode == "radiance":
        return merge_radiance(fs, ts, align=align, ref_index=ref, deghost=plan.deghost)
    return fuse(fs, align=align, deghost=plan.deghost, ref_index=ref, exposures=ts)
