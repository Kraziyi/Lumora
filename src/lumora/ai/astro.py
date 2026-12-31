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
    exposure_ev: float = Field(0.0, description="Sky level against the sequence median, in "
                               "stops")
    ground_shift_px: float | None = Field(None, description="Foreground movement against the "
                                          "median foreground (preview px); null = no foreground")
    ground_ev: float | None = Field(None, description="Foreground level after exposure "
                                    "normalisation against the sequence, in stops")
    glare_pct: float | None = Field(None, description="Share of the foreground lit well above "
                                    "its usual level (car lights, torches)")


class AstroRequest(BaseModel):
    frames: list[AstroFrame]
    sky_pct: float = Field(..., description="Share of the frame detected as sky")
    shown: list[int] = Field([], description="Frame indices on the contact sheet")
    reference_shown: int = 0
    masked: list[int] = Field([], description="Frames with a user mask (part of the frame is "
                              "left out); they cannot be the reference")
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
    exclude_reasons: dict[int, str] = Field(
        {}, description="Why each excluded frame was rejected, by frame index")
    registration: Literal["rigid", "wide"] = Field(
        "rigid", description="Sky registration: one rotation and shift, or through the lens "
                             "with a local correction field (wide-angle frames)")
    reason: str = ""


# Self-check thresholds of the rule fallback.
EXPOSURE_TOL_EV = 0.5
SHIFT_TOL_PX = 1.0
GLARE_TOL_PCT = 0.5
GROUND_TOL_EV = 0.5


SYSTEM = """You decide how to stack a sequence of night-sky sub-exposures.
Image 0 is a contact sheet of the frames (auto-stretched for viewing, labelled with their
index). Image 1 is the reference frame with the automatically detected sky tinted red.
Measurements per frame: stars (detected count), fwhm_px (star size), elongation (1 = round;
higher means trailing, wind shake or a bumped tripod), background, noise, and self-checks:
exposure_ev (sky level vs the sequence, in stops: a wrong exposure), ground_shift_px (the
foreground moved: the tripod was bumped; the ground must not move), ground_ev and glare_pct
(the foreground lit up: car headlights or torches). Frames listed as masked have a user
mask hiding part of them; keep them unless the rest is bad, and never use one as reference.
Decide:
- exclude: frames to reject: clouds or haze (fewer stars, higher background), dew, trailing,
  passing car lights or headlamps (high glare_pct / ground_ev), a moved tripod (ground_shift_px
  above about 1), a wrong exposure (|exposure_ev| well above the others), a different
  composition. Say why for each in exclude_reasons. Keep as many good frames as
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
{"reference": int, "exclude": [int], "exclude_reasons": {"<index>": str},
 "method": "sigma_clip"|"median"|"mean", "kappa": float, "separate_ground": bool,
 "horizon": [[x, y], ...] | null, "registration": "rigid"|"wide", "reason": str}"""


class AstroStackTask(AITask[AstroRequest, AstroPlan]):
    name = "astro_stack"
    output = AstroPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: AstroRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.frames)} frames; sky detected on {req.sky_pct:.0f}% of the frame; "
                 f"contact sheet shows frames {req.shown}; image 1 is frame "
                 f"{req.reference_shown}."]
        if req.masked:
            lines.append(f"Masked frames (user masks): {req.masked}")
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
        if out.reference in req.masked:
            raise TaskError(f"frame {out.reference} has a user mask and cannot be the "
                            "reference")
        stray = sorted(set(out.exclude_reasons) - set(out.exclude))
        if stray:
            raise TaskError(f"exclude_reasons names frames that are not excluded: {stray}")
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
               for k in ("stars", "fwhm_px", "elongation", "background", "exposure_ev")}
        mad_bg = float(np.median([abs(f.background - med["background"]) for f in fr]))
        reasons: dict[int, str] = {}
        for f in fr:
            ev = f.exposure_ev - med["exposure_ev"]
            if abs(ev) > EXPOSURE_TOL_EV:
                reasons[f.index] = f"exposure outlier ({ev:+.1f} EV)"
            elif f.ground_shift_px is not None and f.ground_shift_px > SHIFT_TOL_PX:
                reasons[f.index] = f"tripod moved ({f.ground_shift_px:.1f} px)"
            elif (f.glare_pct or 0) > GLARE_TOL_PCT or (f.ground_ev or 0) > GROUND_TOL_EV:
                reasons[f.index] = "light on the foreground (car lights or torch)"
            elif f.stars < 0.6 * med["stars"]:
                reasons[f.index] = "few stars (clouds or haze)"
            elif med["fwhm_px"] > 0 and f.fwhm_px > 1.4 * med["fwhm_px"]:
                reasons[f.index] = "soft stars (focus, dew or seeing)"
            elif f.elongation > max(1.5, 1.3 * med["elongation"]):
                reasons[f.index] = "trailed stars (wind or shake)"
            elif f.background > med["background"] + max(5 * mad_bg, 0.5 * med["background"]):
                reasons[f.index] = "bright background"
        if len(fr) - len(reasons) < 2:
            reasons = {}
        kept = [f for f in fr if f.index not in reasons]
        mid = (len(fr) - 1) / 2
        pool = [f for f in kept if f.index not in set(req.masked)] or kept
        ref = max(pool, key=lambda f: (f.stars / max(f.fwhm_px, 0.5), -abs(f.index - mid)))
        if ref.index in req.masked:  # every kept frame is masked: nothing valid to pick
            raise TaskError("every usable frame has a user mask; leave one frame unmasked "
                            "as the reference")
        exclude = sorted(reasons)
        n = len(kept)
        method = "sigma_clip" if n >= 5 else "median" if n >= 3 else "mean"
        sep = 5.0 < req.sky_pct < 97.0
        why = f", rejected {exclude}" if exclude else ""
        wide = req.registration is not None and req.registration.needs_wide
        if wide:
            why += "; wide-angle registration (the rigid warp misses the corners)"
        return AstroPlan(reference=ref.index, exclude=exclude, exclude_reasons=reasons,
                         method=method, separate_ground=sep,
                         registration="wide" if wide else "rigid",
                         reason=f"rule: {method}, sharpest frame as reference{why}")

    def confidence(self, req: AstroRequest, out: AstroPlan) -> float:
        """High when few frames are rejected and the kept frames agree on star size;
        clouds, shake or a varying focus make the rule's picks less sure."""
        n = max(len(req.frames), 1)
        kept = [f for f in req.frames if f.index not in set(out.exclude)]
        fw = [f.fwhm_px for f in kept if f.fwhm_px > 0]
        spread = max(fw) / float(np.median(fw)) if fw else 2.0
        if len(out.exclude) / n <= 0.25 and spread <= 1.3:
            return 0.9
        return 0.5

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
                        max_side: int = 1024, masked: Sequence[int] = (),
                        sky_only: bool = False, lens: Lens | None = None,
                        px_scale: float = 1.0) -> AstroRequest:
    """Measure downscaled frames and package them for a model.

    sky_only: the land does not matter (it moves through tracked frames) and is not checked.
    lens: the frames' lens at their size, if known (for wide-angle registration).
    px_scale: full-size pixels per pixel of `frames` (2 for half-size RAW decodes)."""
    from lumora.core.frames import contact_sheet, downscale, overlay_jpeg, stretch
    from lumora.multi.astro_stack import sky_mask_from_motion, star_quality
    from lumora.multi.frame_checks import frame_checks
    from lumora.multi.skywarp import measure_registration

    if not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"an astro stack needs 2..{MAX_FRAMES} frames")
    small = [downscale(f.astype(np.float32, copy=False), max_side) for f in frames]
    mask = sky_mask_from_motion(small)
    ref = len(frames) // 2
    if sky_only:
        found = _still_sky(small[ref])
        mask = np.ones(small[0].shape[:2], np.float32) if found is None else found
    checks = frame_checks(small, None if sky_only else mask)
    infos = [AstroFrame(index=i, **star_quality(f, mask), **c)
             for i, (f, c) in enumerate(zip(small, checks, strict=True))]
    # Preserve the numeric evidence for every frame. For long sequences show
    # likely rejects first and use the remaining tiles to sample the sequence.
    indices = list(range(len(small)))
    if len(indices) > 36:
        probe = AstroRequest(frames=infos, sky_pct=float(mask.mean() * 100),
                             shown=[], reference_shown=ref)
        suspect = ASTRO_TASK.fallback(probe).exclude
        sample = np.linspace(0, len(small) - 1, 36).round().astype(int).tolist()
        indices = sorted(list(dict.fromkeys([ref, *suspect, *sample]))[:36])
    sheet, _ = contact_sheet([stretch(small[i]) for i in indices],
                             [str(i) for i in indices], tile=160, max_tiles=36)
    shown = indices
    overlay = overlay_jpeg(stretch(small[ref]), mask, max_side=768)
    return AstroRequest(frames=infos, sky_pct=round(float(mask.mean() * 100), 1),
                        shown=shown, reference_shown=ref, prompt=prompt,
                        masked=sorted(set(masked)),
                        registration=measure_registration(frames, ref, mask, lens, px_scale),
                        thumbnails=[sheet, overlay])


def _still_sky(img: np.ndarray) -> np.ndarray | None:
    """The sky of one frame, well above its land: edges and lights there would pass for
    stars, and in tracked frames the land moves."""
    import cv2

    from lumora.ai.sky_join import find_sky
    from lumora.core.frames import downscale

    small = downscale(np.asarray(img, np.float32), 1024)
    mask, _ = find_sky(small)
    if mask is None:
        return None
    r = round(0.03 * max(small.shape[:2]))
    clear = cv2.erode((mask > 0.5).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8),
                      borderValue=1).astype(np.float32)
    if clear.mean() < 0.05:
        return None
    return cv2.resize(clear, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)


def execute_astro(frames: Sequence[np.ndarray], plan: AstroPlan,
                  frame_masks: dict[int, np.ndarray] | None = None,
                  device: str | None = None, sky_only: bool = False,
                  lens: Lens | None = None,
                  report: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Stack `frames` as `plan` says: {'sky', 'ground', 'composite'} layers, plus 'skyline'
    (a report) and 'matte' (share of the sky stack per pixel) when sky and ground are stacked
    separately: the composite follows the real skyline (lumora.multi.skyline), taking trees
    and poles standing against the sky from the as-shot stack. `frame_masks` ({frame index:
    H x W bool, True = leave out}) hide part of single frames
    (lumora.multi.frame_checks.stack_with_frame_masks). `device`: see
    `lumora.accel.device.compute_device`. `sky_only`: register on the sky of the reference
    frame only and do not separate the land. With `plan.registration` "wide" the frames are
    registered through `lens` (lumora.multi.skywarp), and `report` receives one row per
    registered frame (index into `frames`, star offsets in the centre, edges and corners)."""
    from lumora.multi.astro_stack import (
        register_frames,
        sky_mask_from_motion,
        stack_sky_and_ground,
    )
    from lumora.multi.frame_checks import stack_with_frame_masks
    from lumora.multi.skyline import blend_sky_and_ground

    keep = [i for i in range(len(frames)) if i not in set(plan.exclude)]
    fs = [frames[i] for i in keep]
    h, w = fs[0].shape[:2]
    if sky_only or not plan.separate_ground:
        mask = None
    elif plan.horizon is not None:
        mask = horizon_to_mask(plan.horizon, h, w, feather_px=max(1.0, max(h, w) / 400))
    else:
        mask = sky_mask_from_motion(fs)

    stars_in = _still_sky(frames[plan.reference]) if sky_only else None
    # measured once: every partial stack of the frame masks has the same reference
    rows: list[dict[str, Any]] = []
    warps = register_frames(fs, keep.index(plan.reference), mask if stars_in is None
                            else stars_in, plan.registration, lens, device, rows)
    warp_of = {id(f): w for f, w in zip(fs, warps, strict=True)}
    if report is not None:
        report.extend({**r, "frame": keep[r["frame"]]} for r in rows)
    split = mask is not None and bool((mask > 0.5).any()) and not bool((mask > 0.5).all())
    skylines: list[dict[str, Any]] = []
    mattes: list[np.ndarray] = []

    def stack(sub: list[np.ndarray], ref: int) -> dict[str, np.ndarray]:
        # each (partial) stack follows its own skyline, so a frame mask stays region-exact
        out = dict(stack_sky_and_ground(sub, mask, ref, plan.method, plan.kappa, device=device,
                                        warps=[warp_of[id(f)] for f in sub]))
        if split:
            out["composite"], line = blend_sky_and_ground(out["sky"], out["ground"], mask)
            mattes.append(line.pop("matte"))
            skylines.append(line)
        return out

    masks = {keep.index(i): m for i, m in (frame_masks or {}).items() if i in keep}
    layers: dict[str, Any] = dict(stack_with_frame_masks(stack, fs, keep.index(plan.reference),
                                                         masks))
    if skylines:
        layers["skyline"], layers["matte"] = skylines[0], mattes[0]  # the full stack's
    return layers
