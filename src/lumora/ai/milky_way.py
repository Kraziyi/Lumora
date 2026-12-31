"""The Milky Way decision: how to clean up a night-sky image before grading (issue #31).

The model sees the image auto-stretched and the fitted sky background (what gradient
removal would subtract), plus gradient strength, star count and size, and sky share. It
decides whether and how strongly to remove the gradient (polynomial degree, strength),
how much to reduce stars, optionally the horizon (so the foreground is left alone), and a
grading prompt for the next step (the look itself is decided by the `grading` task via
prepare_edit, never baked here). Rule fallback: remove the gradient when it spans more than
10 % of the sky level (degree 2), remove 70 % of a light-pollution dome that rises more than
25 % above the natural sky near the horizon, reduce stars by 0.3 in dense star fields, no
prompt.

Every correction is sky-only (issue #77): the sky mask comes from the plan's horizon, or is
detected from the image (`sky_mask_from_image`). When neither gives a sky, nothing is
corrected and the result carries a warning; the whole frame is never corrected blindly.
Foreground pixels outside the feathered mask are returned bit-exact.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

GRADIENT_PCT_TRIGGER = 10.0
GLOW_PCT_TRIGGER = 25.0
GLOW_STRENGTH = 0.7  # share of the dome excess removed (owner's v7 setting)
DENSE_STARS_PER_MP = 400.0


class MilkyWayRequest(BaseModel):
    width: int
    height: int
    gradient_pct: float = Field(..., description="Background spread as % of sky level")
    stars: int
    stars_per_mp: float
    fwhm_px: float
    sky_pct: float
    sky_source: str = Field("auto", description="auto (detected horizon), all_sky (no "
                            "foreground) or none (no sky found: nothing is corrected)")
    glow_pct: float = Field(0.0, description="Peak light-pollution dome near the horizon, "
                            "% above the natural sky at the same height")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class StarDiffusion(BaseModel):
    glow_strength: float = Field(0., ge=0, le=1)
    small_star_fade: float = Field(0., ge=0, le=1)
    bright_fraction: float = Field(.004, gt=0, le=1)
    taper: float = Field(.05, ge=0, le=1)
    flux_preserving: bool = True


class MilkyWayPlan(BaseModel):
    soft_star_glow: StarDiffusion | None = None
    remove_gradient: bool = True
    gradient_degree: int = Field(2, ge=1, le=3)
    gradient_strength: float = Field(1.0, ge=0.0, le=1.0)
    glow_strength: float = Field(
        0.0, ge=0.0, le=1.0, description="Share of the light-pollution dome near the horizon "
                                         "to remove (0 = off; 0.7 typical)")
    star_reduction: float = Field(0.0, ge=0.0, le=0.9)
    keep_bright_stars: float = Field(
        0.0, ge=0.0, le=0.2, description="Share of the detected stars, brightest first, that "
                                         "star_reduction leaves as they are; it fades to full "
                                         "reduction over the next ones (0 = reduce every star "
                                         "alike; 0.01 typical)")
    horizon: list[list[float]] | None = Field(
        None, description="Horizon polyline [[x, y], ...] in 0..1; foreground below it is "
                          "left untouched. null = detect the sky automatically; "
                          "[[0, 1], [1, 1]] = the whole frame is sky")
    grading_prompt: str | None = Field(
        None, description="Prompt for the following grading step (prepare_edit)")
    reason: str = ""


SYSTEM = """You prepare a night-sky (Milky Way) photo for grading.
Image 0 is the photo, auto-stretched for viewing, with the detected sky tinted red. Image 1
is the smooth sky background that gradient removal would subtract (light pollution,
airglow, vignetting), stretched the same way. Measurements: gradient_pct (spread of that
background as % of the sky level), glow_pct (peak light-pollution dome near the horizon, %
above the natural sky at that height), stars, stars_per_mp, fwhm_px (star size), sky_pct,
sky_source (auto, all_sky, or none: no sky found, nothing will be corrected unless you give
a horizon). Every correction applies to the sky only.
Decide:
- remove_gradient: true when the sky is visibly uneven (light-pollution dome, colour cast
  towards one edge); gradient_degree 1 (straight ramp) .. 3 (complex), use 1-2 unless the
  background image clearly curves; gradient_strength 0..1 (keep a little natural glow near
  the horizon with < 1). Check image 1 does not contain the Milky Way itself; if it does,
  use degree 1.
- glow_strength: 0..1 share of a dome rising from part of the horizon to remove, in its own
  colour (0.7 typical, 0 when glow_pct is small or the glow is wanted).
- soft_star_glow: null unless requested. For diffusion set glow_strength and
  small_star_fade (0..1), bright_fraction and taper (fractions of stars), flux_preserving
  (return removed flux as smooth light). Avoid combining fading with star_reduction.
- star_reduction: 0..0.9; 0.2-0.5 when dense or bloated stars hide the Milky Way.
- keep_bright_stars: 0..0.2 share of the stars, brightest first, that star_reduction leaves
  as they are. 0 reduces all stars alike (bloated stars); about 0.01 fades only the faint
  ones, so constellations stay and the sky between stars is untouched. With it
  star_reduction can go higher (0.4-0.7).
- horizon: polyline of [x, y] in 0..1 if the red tint in image 0 misses the horizon, or
  sky_source is none and there is sky; [[0, 1], [1, 1]] when the whole frame is sky; else
  null to keep the detected sky.
- grading_prompt: what the grading step should do (e.g. "bring out the core, neutral sky,
  keep the foreground dark"), or null for a base grade.
Answer with one JSON object only:
{"remove_gradient": bool, "gradient_degree": 1|2|3, "gradient_strength": float,
 "soft_star_glow": object or null, "glow_strength": float, "star_reduction": float,
 "keep_bright_stars": float,
 "horizon": [[x, y], ...] | null, "grading_prompt": str | null, "reason": str}"""


class MilkyWayTask(AITask[MilkyWayRequest, MilkyWayPlan]):
    name = "milky_way"
    old_names = ("milky_way_plan",)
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
        if req.sky_source == "none":
            return MilkyWayPlan(remove_gradient=False, reason="rule: no sky found, nothing "
                                "corrected (give a horizon to correct the sky)")
        remove = req.gradient_pct > GRADIENT_PCT_TRIGGER
        glow = GLOW_STRENGTH if req.glow_pct > GLOW_PCT_TRIGGER else 0.0
        stars = 0.3 if req.stars_per_mp > DENSE_STARS_PER_MP else 0.0
        return MilkyWayPlan(remove_gradient=remove, glow_strength=glow, star_reduction=stars,
                            reason=f"rule: gradient {req.gradient_pct:.0f}% "
                                   f"{'>' if remove else '<='} {GRADIENT_PCT_TRIGGER:.0f}%, "
                                   f"dome {req.glow_pct:.0f}% "
                                   f"{'>' if glow else '<='} {GLOW_PCT_TRIGGER:.0f}%, "
                                   f"{req.stars_per_mp:.0f} stars/MP")

    def confidence(self, req: MilkyWayRequest, out: MilkyWayPlan) -> float:
        if req.sky_source == "none":
            return 0.4
        # near the trigger the gradient is weak: either choice looks nearly the same, so it is
        # less sure but not worth stopping for
        return 0.65 if 0.8 < req.gradient_pct / GRADIENT_PCT_TRIGGER < 1.25 else 0.9

    def dump(self, req: MilkyWayRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> MilkyWayRequest:
        return MilkyWayRequest.model_validate({**data, "thumbnails": images})


MILKY_WAY_TASK = register_task(MilkyWayTask())


def build_milky_way_request(img: np.ndarray, prompt: str | None = None,
                            max_side: int = 1024,
                            mask: np.ndarray | None = None) -> MilkyWayRequest:
    from lumora.core.frames import downscale, overlay_jpeg, thumbnail_jpeg
    from lumora.multi.astro_stack import sky_mask_from_image, star_quality
    from lumora.single.gradient import fit_sky_background, gradient_strength, horizon_glow_pct

    h, w = img.shape[:2]
    small = downscale(img, max_side)
    if mask is None:
        mask, source = sky_mask_from_image(small)
    else:
        mask, source = _given(mask, small.shape[:2]), "given"
    sky = mask if mask is not None else np.zeros(small.shape[:2], np.float32)
    has_sky = mask is not None
    q = star_quality(small, mask)
    bg = fit_sky_background(small, mask, degree=2)
    # one shared stretch so the background preview is comparable to the photo
    lo, hi = np.percentile(small.mean(axis=2), [0.5, 99.5])

    def view(x):
        return np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1) ** 0.5

    sh, sw = small.shape[:2]
    return MilkyWayRequest(
        width=w, height=h,
        gradient_pct=round(gradient_strength(small, mask), 1) if has_sky else 0.0,
        glow_pct=horizon_glow_pct(small, mask) if has_sky else 0.0,
        stars=q["stars"], stars_per_mp=round(q["stars"] / (sh * sw / 1e6), 1),
        fwhm_px=q["fwhm_px"], sky_pct=round(float((sky > 0.5).mean() * 100), 1),
        sky_source=source, prompt=prompt,
        thumbnails=[overlay_jpeg(view(small), sky * 0.5, max_side=768),
                    thumbnail_jpeg(view(bg), 768)])


def _given(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    import cv2

    m = np.asarray(mask, np.float32)
    return m if m.shape == shape else cv2.resize(m, shape[::-1], interpolation=cv2.INTER_AREA)


def _sky_mask(m: np.ndarray) -> np.ndarray:
    """The sky at full strength and a feather that reaches into the foreground only (a
    feather on the sky side would leave a rim of uncorrected glow), with exact 0 and 1
    outside it so the foreground stays bit-exact."""
    import cv2

    h, w = m.shape
    sky = (m > 0.5).astype(np.float32)
    out = np.clip(2 * cv2.GaussianBlur(sky, (0, 0), max(1.0, max(h, w) / 400)), 0, 1)
    out = np.maximum(out, sky)
    out[out < 0.01] = 0
    out[out > 0.99] = 1
    return out


def _foreground_stats(before: np.ndarray, after: np.ndarray, fg: np.ndarray
                      ) -> dict[str, float]:
    if not fg.any():
        return {"pixels_pct": 0.0, "mean_change_pct": 0.0, "chroma_shift": 0.0}
    mb = before[fg].mean(axis=0).astype(np.float64)
    ma = after[fg].mean(axis=0).astype(np.float64)
    cb, ca = mb / max(mb.sum(), 1e-12), ma / max(ma.sum(), 1e-12)
    return {"pixels_pct": round(float(fg.mean() * 100), 2),
            "mean_change_pct": round(float(abs(ma.sum() - mb.sum()) / max(mb.sum(), 1e-12)
                                           * 100), 3),
            "chroma_shift": round(float(np.abs(ca - cb).max()), 5)}


def execute_milky_way(img: np.ndarray, plan: MilkyWayPlan,
                      sky: np.ndarray | None = None) -> dict[str, Any]:
    """`sky`: sky mask (default: detected; a horizon in the plan wins).
    Returns {'result', 'background', 'stars'} (layers are what was subtracted) and
    'report': the sky mask used and its source, the share of the frame corrected, a
    before/after foreground statistic and warnings; with `keep_bright_stars` also
    `star_reduction`: the measured star size and how many stars were kept and faded. 'mask'
    is the feathered mask."""
    from lumora.ai.astro import horizon_to_mask
    from lumora.multi.astro_stack import sky_mask_from_image, star_quality
    from lumora.single.gradient import remove_horizon_glow, remove_sky_gradient
    from lumora.single.stars import faint_star_layer, reduce_stars

    h, w = img.shape[:2]
    warnings: list[str] = []
    if plan.horizon is not None:
        mask, source = horizon_to_mask(plan.horizon, h, w,
                                       feather_px=max(1.0, max(h, w) / 400)), "plan"
    elif sky is not None:
        mask, source = _given(sky, (h, w)), "given"
    else:
        mask, source = sky_mask_from_image(img)
    if mask is None:
        warnings.append("no sky found: light pollution, gradient and stars left as they "
                        "are; give a horizon in the plan to correct the sky")
        zero = np.zeros_like(img)
        return {"result": img, "background": zero, "stars": zero, "mask":
                np.zeros((h, w), np.float32), "report": {
                    "sky": {"source": source, "sky_pct": 0.0, "corrected_pct": 0.0},
                    "foreground": _foreground_stats(img, img, np.ones((h, w), bool)),
                    "warnings": warnings}}
    mask = _sky_mask(mask)
    m3 = mask[..., None]
    out = img
    if plan.glow_strength > 0:
        out, _ = remove_horizon_glow(out, mask, plan.glow_strength)
    if plan.remove_gradient and plan.gradient_strength > 0:
        out, _ = remove_sky_gradient(out, mask, plan.gradient_strength,
                                     degree=plan.gradient_degree)
    bg = np.clip(img - out, 0, None)
    before = out
    star_info: dict[str, Any] = {}
    if plan.star_reduction > 0 and plan.keep_bright_stars > 0:
        fwhm = float(np.clip(star_quality(out, mask)["fwhm_px"] or 3.0, 1.5, 12.0))
        layer, info = faint_star_layer(out, fwhm, plan.keep_bright_stars, mask)
        out = np.clip(out - plan.star_reduction * layer, 0, None)
        star_info = {"star_reduction": {
            "fwhm_px": round(fwhm, 2), "stars": info["stars"], "kept": info["kept"],
            "faded": info["faded"],
            "footprint_pct": round(float(info["footprint"][mask > 0.5].mean() * 100), 1)}}
    elif plan.star_reduction > 0:
        out = np.where(m3 > 0, reduce_stars(out, plan.star_reduction) * m3
                       + before * (1 - m3), before)
    diffusion = plan.soft_star_glow
    if diffusion and (diffusion.glow_strength or diffusion.small_star_fade):
        from lumora.single.glow import soft_star_glow

        fwhm = float(np.clip(star_quality(out, mask)["fwhm_px"] or 3., 1.5, 12.))
        out = soft_star_glow(out, mask=mask, fwhm=fwhm, **diffusion.model_dump())
        star_info["soft_star_glow"] = {**diffusion.model_dump(), "fwhm_px": fwhm}
    out = np.where(m3 > 0, out, img).astype(np.float32)  # foreground: bit-exact
    fg = mask < 0.5
    fstats = _foreground_stats(img, out, fg)
    if fstats["mean_change_pct"] > 2.0 or fstats["chroma_shift"] > 0.01:
        warnings.append(f"foreground changed by {fstats['mean_change_pct']:.1f} % (chroma "
                        f"{fstats['chroma_shift']:.3f}): check the horizon")
    report = {"sky": {"source": source,
                      "sky_pct": round(float((mask > 0.5).mean() * 100), 1),
                      "corrected_pct": round(float((np.abs(out - img).max(axis=2) > 0)
                                                   .mean() * 100), 1)},
              "foreground": fstats, **star_info, "warnings": warnings}
    return {"result": out, "background": bg.astype(np.float32),
            "stars": np.clip(before - out, 0, None).astype(np.float32), "mask": mask,
            "report": report}
