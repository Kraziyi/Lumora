"""The astro-stack decision: which sub-exposures to stack, how, and where the horizon is.

The model sees a contact sheet of auto-stretched frames (labelled by index) and the
reference frame with the detected sky tinted, plus per-frame star count, FWHM, elongation
(trailing), background and noise. It decides frames to reject (clouds, dew, wind shake,
light from cars or headlamps), the reference, the rejection method, whether to stack sky
and ground separately, and optionally the horizon as a polyline when the automatic sky mask
is wrong. The rule fallback rejects statistical outliers and keeps the automatic mask.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.multi.skymap import Lens
from lumora.multi.skywarp import RegistrationMeasure

MAX_FRAMES = 400


class AstroFrame(BaseModel):
    index: int
    stars: int
    fwhm_px: float
    elongation: float = Field(..., description="1 = round stars; > 1.5 = trailing or shake")
    background: float
    noise: float


class AstroRequest(BaseModel):
    frames: list[AstroFrame]
    sky_pct: float = Field(..., description="Share of the frame detected as sky")
    shown: list[int] = Field([], description="Frame indices on the contact sheet")
    reference_shown: int = 0
    registration: RegistrationMeasure | None = Field(
        None, description="Star offsets in full-size pixels on the frames that moved most: "
                          "`rigid` for the rigid warp, `final` for the wide-angle one")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class AstroPlan(BaseModel):
    reference: int = 0
    exclude: list[int] = []
    method: Literal["sigma_clip", "median", "mean"] = "sigma_clip"
    kappa: float = Field(2.5, ge=1.0, le=5.0)
    separate_ground: bool = Field(True, description="Register only the sky; stack the "
                                                    "foreground unregistered")
    horizon: list[list[float]] | None = Field(
        None, description="Horizon polyline [[x, y], ...] in 0..1 image coordinates "
                          "(x left->right, y top->bottom), at least 2 points; sky is above. "
                          "null = keep the automatic sky mask")
    registration: Literal["rigid", "wide"] = Field(
        "rigid", description="Sky registration: one rotation and shift, or through the lens "
                             "with a local correction field (wide-angle frames)")
    reason: str = ""


SYSTEM = """You decide how to stack a sequence of night-sky sub-exposures.
Image 0 is a contact sheet of the frames (auto-stretched for viewing, labelled with their
index). Image 1 is the reference frame with the automatically detected sky tinted red.
Measurements per frame: stars (detected count), fwhm_px (star size), elongation (1 = round;
higher means trailing, wind shake or a bumped tripod), background, noise.
Decide:
- exclude: frames to reject: clouds or haze (fewer stars, higher background), dew, trailing,
  passing car lights or headlamps, a different composition. Keep as many good frames as
  possible; the reference cannot be excluded; at least 2 frames must remain.
- reference: a sharp frame with many stars near the middle of the sequence.
- method: "sigma_clip" (default, rejects planes and satellites; needs about 5+ frames),
  "median" (few frames), "mean" (2-3 clean frames).
- kappa: sigma-clip threshold (2..3 typical).
- separate_ground: true for a landscape with foreground (untracked: the sky moves, the
  ground does not); false for sky-only frames or when the camera was on a tracker and you
  want the sky only.
- horizon: only if the red sky area in image 1 is wrong, give the horizon as a polyline of
  [x, y] points in 0..1 (sky above it); otherwise null.
- registration: "rigid" when the measured rigid offsets stay under 1 px in the corners
  (normal and long lenses, short sequences); "wide" when they do not and the final offsets
  are smaller (wide and fisheye lenses, where the corners drift).
Answer with one JSON object only:
{"reference": int, "exclude": [int], "method": "sigma_clip"|"median"|"mean",
 "kappa": float, "separate_ground": bool, "horizon": [[x, y], ...] | null,
 "registration": "rigid"|"wide", "reason": str}"""


class AstroStackTask(AITask[AstroRequest, AstroPlan]):
    name = "astro_stack"
    output = AstroPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: AstroRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.frames)} frames; sky detected on {req.sky_pct:.0f}% of the frame; "
                 f"contact sheet shows frames {req.shown}; image 1 is frame "
                 f"{req.reference_shown}."]
        if req.registration:
            lines.append("Sky registration: " + json.dumps(asdict(req.registration)))
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        lines += [json.dumps(f.model_dump()) for f in req.frames]
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: AstroRequest, out: AstroPlan) -> None:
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
        if out.horizon is not None:
            pts = out.horizon
            if len(pts) < 2 or any(len(p) != 2 for p in pts):
                raise TaskError("horizon needs at least 2 [x, y] points")
            if any(not (0 <= v <= 1) for p in pts for v in p):
                raise TaskError("horizon coordinates must be within 0..1")

    def fallback(self, req: AstroRequest) -> AstroPlan:
        fr = req.frames
        med = {k: float(np.median([getattr(f, k) for f in fr]))
               for k in ("stars", "fwhm_px", "elongation", "background")}
        mad_bg = float(np.median([abs(f.background - med["background"]) for f in fr]))
        exclude = [f.index for f in fr
                   if f.stars < 0.6 * med["stars"]
                   or (med["fwhm_px"] > 0 and f.fwhm_px > 1.4 * med["fwhm_px"])
                   or f.elongation > max(1.5, 1.3 * med["elongation"])
                   or f.background > med["background"] + max(5 * mad_bg,
                                                              0.5 * med["background"])]
        if len(fr) - len(exclude) < 2:
            exclude = []
        kept = [f for f in fr if f.index not in exclude]
        mid = (len(fr) - 1) / 2
        ref = max(kept, key=lambda f: (f.stars / max(f.fwhm_px, 0.5), -abs(f.index - mid)))
        n = len(kept)
        method = "sigma_clip" if n >= 5 else "median" if n >= 3 else "mean"
        sep = 5.0 < req.sky_pct < 97.0
        why = f", rejected {exclude} (outlier stars/FWHM/trailing/background)" if exclude else ""
        wide = req.registration is not None and req.registration.needs_wide
        if wide:
            why += "; wide-angle registration (the rigid warp misses the corners)"
        return AstroPlan(reference=ref.index, exclude=exclude, method=method,
                         separate_ground=sep, registration="wide" if wide else "rigid",
                         reason=f"rule: {method}, sharpest frame as reference{why}")

    def dump(self, req: AstroRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> AstroRequest:
        return AstroRequest.model_validate({**data, "thumbnails": images})


ASTRO_TASK = register_task(AstroStackTask())


def horizon_to_mask(points: Sequence[Sequence[float]], h: int, w: int,
                    feather_px: float = 0.0) -> np.ndarray:
    """Sky mask (1 above the polyline) from normalised [x, y] points."""
    import cv2

    pts = sorted((float(x), float(y)) for x, y in points)
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    yline = np.interp(xs, [p[0] for p in pts], [p[1] for p in pts])
    rows = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / h
    mask = (rows < yline[None, :]).astype(np.float32)
    return cv2.GaussianBlur(mask, (0, 0), feather_px) if feather_px > 0 else mask


def build_astro_request(frames: Sequence[np.ndarray], prompt: str | None = None,
                        max_side: int = 1024, lens: Lens | None = None,
                        px_scale: float = 1.0) -> AstroRequest:
    """Measure downscaled frames and package them for a model.

    lens: the frames' lens at their size, if known (for wide-angle registration).
    px_scale: full-size pixels per pixel of `frames` (2 for half-size RAW decodes)."""
    from lumora.ai.frames import contact_sheet, downscale, overlay_jpeg, stretch
    from lumora.multi.astro_stack import sky_mask_from_motion, star_quality
    from lumora.multi.skywarp import measure_registration

    if not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"an astro stack needs 2..{MAX_FRAMES} frames")
    small = [downscale(f, max_side) for f in frames]
    mask = sky_mask_from_motion(small)
    infos = [AstroFrame(index=i, **star_quality(f, mask)) for i, f in enumerate(small)]
    sheet, shown = contact_sheet([stretch(f) for f in small])
    ref = len(frames) // 2
    overlay = overlay_jpeg(stretch(small[ref]), mask, max_side=768)
    return AstroRequest(frames=infos, sky_pct=round(float(mask.mean() * 100), 1),
                        shown=shown, reference_shown=ref, prompt=prompt,
                        registration=measure_registration(frames, ref, mask, lens, px_scale),
                        thumbnails=[sheet, overlay])


def execute_astro(frames: Sequence[np.ndarray], plan: AstroPlan, lens: Lens | None = None,
                  report: list[dict[str, Any]] | None = None) -> dict[str, np.ndarray]:
    """Stack as planned. With registration "wide", `report` receives one row per registered
    frame (index into `frames`, offsets in the centre, edges and corners)."""
    from lumora.multi.astro_stack import sky_mask_from_motion, stack_sky_and_ground
    from lumora.multi.skywarp import stack_sky_wide

    keep = [i for i in range(len(frames)) if i not in set(plan.exclude)]
    fs = [frames[i] for i in keep]
    h, w = fs[0].shape[:2]
    if not plan.separate_ground:
        mask = None
    elif plan.horizon is not None:
        mask = horizon_to_mask(plan.horizon, h, w, feather_px=max(1.0, max(h, w) / 400))
    else:
        mask = sky_mask_from_motion(fs)
    if plan.registration == "wide":
        rows: list[dict[str, Any]] = []
        layers = stack_sky_wide(fs, mask, keep.index(plan.reference), plan.method, plan.kappa,
                                lens, rows)
        if report is not None:
            report.extend({**r, "frame": keep[r["frame"]]} for r in rows)
        return layers
    return stack_sky_and_ground(fs, mask, keep.index(plan.reference), plan.method, plan.kappa)
