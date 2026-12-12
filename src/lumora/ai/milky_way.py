"""The Milky Way decision: how to clean up a night-sky image before grading (issue #31).

The model sees the image auto-stretched and the fitted sky background (what gradient
removal would subtract), plus gradient strength, star count and size, and sky share. It
decides whether and how strongly to remove the gradient (polynomial degree, strength),
how much to reduce stars, optionally the horizon (so the foreground is left alone), and a
grading prompt for the next step (the look itself is decided by the `grading` task via
prepare_edit, never baked here). Rule fallback: remove the gradient when it spans more than
10 % of the sky level (degree 2), reduce stars by 0.3 in dense star fields, no prompt.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

GRADIENT_PCT_TRIGGER = 10.0
DENSE_STARS_PER_MP = 400.0


class MilkyWayRequest(BaseModel):
    width: int
    height: int
    gradient_pct: float = Field(..., description="Background spread as % of sky level")
    stars: int
    stars_per_mp: float
    fwhm_px: float
    sky_pct: float
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class MilkyWayPlan(BaseModel):
    remove_gradient: bool = True
    gradient_degree: int = Field(2, ge=1, le=3)
    gradient_strength: float = Field(1.0, ge=0.0, le=1.0)
    star_reduction: float = Field(0.0, ge=0.0, le=0.9)
    horizon: list[list[float]] | None = Field(
        None, description="Horizon polyline [[x, y], ...] in 0..1; foreground below it is "
                          "left untouched. null = treat the whole frame as sky")
    grading_prompt: str | None = Field(
        None, description="Prompt for the following grading step (prepare_edit)")
    reason: str = ""


SYSTEM = """You prepare a night-sky (Milky Way) photo for grading.
Image 0 is the photo, auto-stretched for viewing. Image 1 is the smooth sky background that
gradient removal would subtract (light pollution, airglow, vignetting), stretched the same
way. Measurements: gradient_pct (spread of that background as % of the sky level), stars,
stars_per_mp, fwhm_px (star size), sky_pct.
Decide:
- remove_gradient: true when the sky is visibly uneven (light-pollution dome, colour cast
  towards one edge); gradient_degree 1 (straight ramp) .. 3 (complex), use 1-2 unless the
  background image clearly curves; gradient_strength 0..1 (keep a little natural glow near
  the horizon with < 1). Check image 1 does not contain the Milky Way itself; if it does,
  use degree 1.
- star_reduction: 0..0.9; 0.2-0.5 when dense or bloated stars hide the Milky Way.
- horizon: polyline of [x, y] in 0..1 if there is a foreground to protect, else null.
- grading_prompt: what the grading step should do (e.g. "bring out the core, neutral sky,
  keep the foreground dark"), or null for a base grade.
Answer with one JSON object only:
{"remove_gradient": bool, "gradient_degree": 1|2|3, "gradient_strength": float,
 "star_reduction": float, "horizon": [[x, y], ...] | null, "grading_prompt": str | null,
 "reason": str}"""


class MilkyWayTask(AITask[MilkyWayRequest, MilkyWayPlan]):
    name = "milky_way_plan"
    output = MilkyWayPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: MilkyWayRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: MilkyWayRequest, out: MilkyWayPlan) -> None:
        if out.horizon is not None:
            pts = out.horizon
            if len(pts) < 2 or any(len(p) != 2 for p in pts):
                raise TaskError("horizon needs at least 2 [x, y] points")
            if any(not (0 <= v <= 1) for p in pts for v in p):
                raise TaskError("horizon coordinates must be within 0..1")

    def fallback(self, req: MilkyWayRequest) -> MilkyWayPlan:
        remove = req.gradient_pct > GRADIENT_PCT_TRIGGER
        stars = 0.3 if req.stars_per_mp > DENSE_STARS_PER_MP else 0.0
        return MilkyWayPlan(remove_gradient=remove, star_reduction=stars,
                            reason=f"rule: gradient {req.gradient_pct:.0f}% "
                                   f"{'>' if remove else '<='} {GRADIENT_PCT_TRIGGER:.0f}%, "
                                   f"{req.stars_per_mp:.0f} stars/MP")

    def dump(self, req: MilkyWayRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> MilkyWayRequest:
        return MilkyWayRequest.model_validate({**data, "thumbnails": images})


MILKY_WAY_TASK = register_task(MilkyWayTask())


def build_milky_way_request(img: np.ndarray, prompt: str | None = None,
                            max_side: int = 1024) -> MilkyWayRequest:
    from lumora.ai.frames import downscale, thumbnail_jpeg
    from lumora.multi.astro_stack import star_quality
    from lumora.single.gradient import fit_sky_background, gradient_strength

    h, w = img.shape[:2]
    small = downscale(img, max_side)
    q = star_quality(small)
    bg = fit_sky_background(small, degree=2)
    # one shared stretch so the background preview is comparable to the photo
    lo, hi = np.percentile(small.mean(axis=2), [0.5, 99.5])

    def view(x):
        return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1) ** 0.5

    sh, sw = small.shape[:2]
    return MilkyWayRequest(
        width=w, height=h, gradient_pct=round(gradient_strength(small), 1), stars=q["stars"],
        stars_per_mp=round(q["stars"] / (sh * sw / 1e6), 1), fwhm_px=q["fwhm_px"],
        sky_pct=100.0, prompt=prompt,
        thumbnails=[thumbnail_jpeg(view(small), 768), thumbnail_jpeg(view(bg), 768)])


def execute_milky_way(img: np.ndarray, plan: MilkyWayPlan) -> dict[str, np.ndarray]:
    """Returns {'result', 'background', 'stars'} (layers are what was subtracted)."""
    from lumora.ai.astro import horizon_to_mask
    from lumora.single.gradient import remove_sky_gradient
    from lumora.single.stars import reduce_stars

    h, w = img.shape[:2]
    mask = None if plan.horizon is None else horizon_to_mask(
        plan.horizon, h, w, feather_px=max(1.0, max(h, w) / 400))
    out, bg = img, np.zeros_like(img)
    if plan.remove_gradient and plan.gradient_strength > 0:
        out, bg = remove_sky_gradient(img, mask, plan.gradient_strength,
                                      degree=plan.gradient_degree)
    before = out
    if plan.star_reduction > 0:
        out = reduce_stars(out, plan.star_reduction)
        if mask is not None:
            out = out * mask[..., None] + before * (1 - mask[..., None])
    return {"result": out.astype(np.float32), "background": bg,
            "stars": np.clip(before - out, 0, None).astype(np.float32)}
