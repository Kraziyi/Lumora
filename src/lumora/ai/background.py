"""The background decision: how to remove light pollution, gradients and vignetting from a
stacked, stitched or composited night sky (issue #64).

The model sees the image auto-stretched with the sky tinted and the background surface
that would be subtracted (stretched the same way), plus the residual gradient (% of the
sky level), the estimated vignetting (corner light loss) and how much of the frame is sky
or empty (a panorama's border). It decides whether to remove the background, how strongly,
how much vignetting to divide out, how smooth the surface is, which areas never to sample
(the Milky Way core, a bright nebula) and, if the detected sky is wrong, the horizon.

Rule fallback: remove when the residual spread is above 10 % of the sky level, full
strength, default smoothness, no vignetting division (a band left in the samples can
look like vignetting, so dividing is left to a model or the user), no exclusions, the
detected sky. With no sky found nothing is corrected.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

RESIDUAL_PCT_TRIGGER = 10.0


class BackgroundRequest(BaseModel):
    width: int
    height: int
    residual_pct: float = Field(..., description="Spread of the smooth sky background, % of "
                                "its level (0 = flat)")
    vignette_estimate_pct: float = Field(..., description="Corner light loss of a fitted "
                                         "cos^4 falloff, % (0 = none found)")
    sky_pct: float
    sky_source: str = Field("auto", description="auto, all_sky, given (a mask) or none")
    empty_pct: float = Field(0.0, description="Share of the frame without data (borders)")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class BackgroundPlan(BaseModel):
    remove: bool = True
    strength: float = Field(1.0, ge=0.0, le=1.0, description="Share of the gradient removed")
    vignette_pct: float | None = Field(
        0.0, ge=0.0, le=90.0, description="Corner light loss to divide out, %; null = use "
                                          "the estimate; 0 = none")
    smoothness: float = Field(0.3, ge=0.0, le=3.0, description="Surface smoothing in grid "
                              "cells: higher follows less (keeps more large structure)")
    exclude: list[list[list[float]]] = Field(
        [], description="Areas never sampled (Milky Way core, bright nebulae): polygons "
                        "[[x, y], ...] in 0..1")
    horizon: list[list[float]] | None = Field(
        None, description="Horizon polyline [[x, y], ...] in 0..1 if the detected sky is "
                          "wrong; [[0, 1], [1, 1]] = all sky; null = keep the detected sky")
    reason: str = ""


SYSTEM = """You decide how to remove the background (light pollution, gradients, airglow,
vignetting) from a night-sky image: a stack, a panorama or a meteor composite.
Image 0 is the image, auto-stretched, with the sky used tinted red. Image 1 is the smooth
background that would be subtracted, stretched the same way. Measurements: residual_pct
(spread of the sky background, % of its level), vignette_estimate_pct (corner light loss
of a fitted falloff; a Milky Way band crossing the frame can fake it), sky_pct, sky_source,
empty_pct (frame without data). Only the sky changes; the foreground and empty borders
stay as they are.
Decide:
- remove: true when the sky is visibly uneven (a dome in a corner, a colour cast to one
  side, dark corners); strength 0..1 (below 1 keeps some natural glow).
- exclude: polygons [[x, y], ...] in 0..1 around the Milky Way core and bright nebulae if
  image 1 shows them (they must not be part of the background); else [].
- vignette_pct: corner light loss to divide out (dark corners in image 0 that are not
  light pollution), null to use the estimate, 0 when there is none or the estimate comes
  from the Milky Way.
- smoothness: 0.3 default; 1-2 if image 1 follows real sky structure.
- horizon: only if the red tint misses the horizon; [[0, 1], [1, 1]] when all is sky.
Answer with one JSON object only:
{"remove": bool, "strength": float, "vignette_pct": float|null, "smoothness": float,
 "exclude": [[[x, y], ...]], "horizon": [[x, y], ...] | null, "reason": str}"""


def _check_polyline(pts, what: str, n: int) -> None:
    if len(pts) < n or any(len(p) != 2 for p in pts):
        raise TaskError(f"{what} needs at least {n} [x, y] points")
    if any(not (0 <= v <= 1) for p in pts for v in p):
        raise TaskError(f"{what} coordinates must be within 0..1")


class BackgroundTask(AITask[BackgroundRequest, BackgroundPlan]):
    name = "background"
    old_names = ("background_plan",)
    output = BackgroundPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: BackgroundRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: BackgroundRequest, out: BackgroundPlan) -> None:
        if out.horizon is not None:
            _check_polyline(out.horizon, "horizon", 2)
        for p in out.exclude:
            _check_polyline(p, "each exclude polygon", 3)

    def fallback(self, req: BackgroundRequest) -> BackgroundPlan:
        if req.sky_source == "none":
            return BackgroundPlan(remove=False, reason="rule: no sky found, nothing "
                                  "corrected (give a horizon or a sky mask)")
        remove = req.residual_pct > RESIDUAL_PCT_TRIGGER
        return BackgroundPlan(remove=remove, reason=f"rule: residual {req.residual_pct:.0f}% "
                              f"{'>' if remove else '<='} {RESIDUAL_PCT_TRIGGER:.0f}%; "
                              "no vignetting division without a model's look")

    def confidence(self, req: BackgroundRequest, out: BackgroundPlan) -> float:
        """Low without a sky, or when the residual is too close to the trigger to call."""
        if req.sky_source == "none":
            return 0.4
        return 0.5 if 0.8 < req.residual_pct / RESIDUAL_PCT_TRIGGER < 1.25 else 0.9

    def dump(self, req: BackgroundRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> BackgroundRequest:
        return BackgroundRequest.model_validate({**data, "thumbnails": images})


BACKGROUND_TASK = register_task(BackgroundTask())


def polygons_mask(polys, h: int, w: int) -> np.ndarray:
    import cv2

    m = np.zeros((h, w), np.uint8)
    for poly in polys:
        pts = np.round(np.array([[x * w, y * h] for x, y in poly], np.float32))
        cv2.fillPoly(m, [pts.astype(np.int32)], 1)
    return m > 0


def sky_for(img: np.ndarray, horizon=None, mask: np.ndarray | None = None
            ) -> tuple[np.ndarray | None, str]:
    """(feathered sky mask or None, source): a given mask, the plan's horizon, or detected."""
    from lumora.ai.astro import horizon_to_mask
    from lumora.ai.milky_way import _sky_mask
    from lumora.multi.astro_stack import sky_mask_from_image

    h, w = img.shape[:2]
    if mask is not None:
        return _sky_mask(mask), "given"
    if horizon is not None:
        return _sky_mask(horizon_to_mask(horizon, h, w)), "plan"
    m, source = sky_mask_from_image(img)
    return (None if m is None else _sky_mask(m)), source


def build_background_request(img: np.ndarray, prompt: str | None = None,
                             mask: np.ndarray | None = None,
                             max_side: int = 1024) -> BackgroundRequest:
    import cv2

    from lumora.core.frames import downscale, overlay_jpeg, thumbnail_jpeg
    from lumora.single.background import (
        estimate_vignette,
        fit_surface,
        residual_pct,
        valid_pixels,
    )

    h, w = img.shape[:2]
    small = downscale(img, max_side)
    sh, sw = small.shape[:2]
    m_small = None if mask is None else cv2.resize(mask.astype(np.float32), (sw, sh),
                                                   interpolation=cv2.INTER_AREA)
    sky, source = sky_for(small, mask=m_small)
    valid = valid_pixels(small)
    use = valid & ((sky >= 1.0) if sky is not None else np.zeros((sh, sw), bool))
    if use.sum() >= 16:
        surf, _ = fit_surface(small, use)
        resid = residual_pct(small, use)
        vig = estimate_vignette(surf, use) * 100
    else:
        surf, resid, vig = np.zeros_like(small), 0.0, 0.0
    lo, hi = np.percentile(small.mean(axis=2)[valid] if valid.any() else small, [0.5, 99.5])

    def view(x):
        return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1) ** 0.5

    tint = (sky if sky is not None else np.zeros((sh, sw), np.float32)) * 0.5
    return BackgroundRequest(
        width=w, height=h, residual_pct=resid, vignette_estimate_pct=round(vig, 1),
        sky_pct=round(float(use.mean() * 100), 1), sky_source=source,
        empty_pct=round(float((~valid).mean() * 100), 1), prompt=prompt,
        thumbnails=[overlay_jpeg(view(small), tint, max_side=768),
                    thumbnail_jpeg(view(surf), 768)])


def execute_background(img: np.ndarray, plan: BackgroundPlan,
                       mask: np.ndarray | None = None) -> dict[str, Any]:
    """Returns {'result', 'background', 'mask', 'report'}: the report has the sky source,
    residual before/after, the vignetting divided out and warnings."""
    from lumora.single.background import remove_background

    h, w = img.shape[:2]
    sky, source = sky_for(img, plan.horizon, mask)
    zero = np.zeros_like(img)
    if sky is None or not plan.remove:
        warnings = [] if sky is not None else [
            "no sky found: nothing corrected; give a horizon in the plan or a sky mask"]
        return {"result": img, "background": zero,
                "mask": np.zeros((h, w), np.float32) if sky is None else sky,
                "report": {"sky": {"source": source}, "removed": False,
                           "warnings": warnings}}
    exclude = polygons_mask(plan.exclude, h, w) if plan.exclude else None
    vig = None if plan.vignette_pct is None else plan.vignette_pct / 100
    res = remove_background(img, sky, exclude, plan.strength, vig, smoothness=plan.smoothness)
    report = {"sky": {"source": source, "sky_pct": round(float((sky > 0.5).mean() * 100), 1)},
              "removed": True, "residual_gradient_pct": {"before": res["residual_before"],
                                                         "after": res["residual_after"]},
              "vignette_pct": round(res["vignette_loss"] * 100, 1), "warnings": []}
    return {"result": res["result"], "background": res["background"], "mask": sky,
            "report": report}
