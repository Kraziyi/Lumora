"""The star-trails decision: how to blend a night sequence into star trails (issue #12).

The model sees a contact sheet of the stretched frames (numbered) and a plain lighten blend
of the downscaled sequence with the detected sky tinted, plus per-frame sky background,
star count and streaks (planes, satellites, meteors), and the sky motion per frame against
the length of each star arc (dotted trails when the motion is longer). It decides which
frames to drop, how many gap-filling steps, whether to level the sky, the fade (comet
look), where the foreground comes from (median, lighten, or one light-painted frame) and
optionally the horizon. Rule fallback: drop frames whose sky is far brighter than the rest,
fill gaps when the arcs do not join, level, no fade, median foreground.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

MAX_FRAMES = 2000
MAX_GAP_STEPS = 8
ROUND_ELONGATION = 1.3


class TrailFrame(BaseModel):
    index: int
    background: float = Field(..., description="Median sky level (linear)")
    stars: int
    streaks: int = Field(0, description="Straight streaks found only in this frame")


class StarTrailsRequest(BaseModel):
    frames: list[TrailFrame]
    motion_px: float = Field(..., description="Median sky motion between frames, px at the "
                                              "analysed size")
    arc_px: float = Field(..., description="Length of one star arc within an exposure, "
                                           "incl. the star's own size")
    width: int
    height: int
    analysed_side: int
    sky_pct: float
    sky_by_stars: bool = Field(False, description="The stars are dense enough to outline the "
                                                  "sky, openings under arches included")
    turned: dict[str, float] | None = Field(
        None, description="From capture times: hours and the degrees the sky turned")
    shown: list[int] = []
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class StarTrailsPlan(BaseModel):
    exclude: list[int] = []
    gap_steps: int = Field(0, ge=0, le=MAX_GAP_STEPS,
                           description="Copies moved part of the way to the next frame")
    level: bool = Field(True, description="Remove per-frame sky brightness changes")
    fade: float = Field(0.0, ge=0.0, le=0.95, description="0 full trails; 0.8 comet look")
    ground: Literal["median", "lighten"] | int = Field(
        "median", description="Foreground: median of frames, lighten, or one frame index")
    separate_ground: bool = True
    sky: Literal["stars", "horizon"] = Field(
        "stars", description="Automatic sky: where stars pass (falls back to the horizon when "
                             "they are too few), or one horizon per column")
    horizon: list[list[float]] | None = Field(
        None, description="Horizon polyline [[x, y], ...] in 0..1; null = automatic")
    reason: str = ""


SYSTEM = """You plan a star-trails image from an untracked night sequence.
Image 0 is a contact sheet of the frames, auto-stretched, numbered. Image 1 is a plain
lighten blend of the whole sequence with the detected sky tinted red.
Measurements per frame: background (median sky level), stars, streaks (straight streaks
found only in that frame: planes, satellites or meteors). motion_px is how far the stars
move between frames; arc_px is how long one star arc is within an exposure. When
motion_px is clearly longer than arc_px the trails are dotted and need gap filling.
Decide:
- exclude: frames to drop (clouds, a lit frame, a plane you do not want, a bumped
  tripod). Keep meteors. At least 2 frames must remain.
- gap_steps: 0..8 copies of each frame moved part of the way to the next one; about
  ceil(motion_px / arc_px) - 1, 0 when the arcs already join.
- level: true removes per-frame sky brightness changes (recommended).
- fade: 0 for full trails, 0.5-0.9 for a comet look where trails fade towards the start.
- ground: "median" (static foreground, ignores car lights and torches), "lighten" (keep
  every light on the foreground) or one frame index (a light-painted frame).
- separate_ground: false only for sky-only sequences.
- sky: "stars" outlines the sky by where stars pass, also through arches and beside steep
  rock (the red tint when sky_by_stars is true); "horizon" is one horizon per column: choose
  it when clouds without stars lost their tint.
- horizon: polyline of [x, y] in 0..1 if the red tint in image 1 misses the horizon,
  else null.
Answer with one JSON object only:
{"exclude": [int], "gap_steps": int, "level": bool, "fade": float,
 "ground": "median" | "lighten" | int, "separate_ground": bool,
 "sky": "stars" | "horizon", "horizon": [[x, y], ...] | null, "reason": str}"""


class StarTrailsTask(AITask[StarTrailsRequest, StarTrailsPlan]):
    name = "star_trails"
    old_names = ("star_trails_plan",)
    output = StarTrailsPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: StarTrailsRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: StarTrailsRequest, out: StarTrailsPlan) -> None:
        n = len(req.frames)
        bad = [i for i in out.exclude if not 0 <= i < n]
        if bad:
            raise TaskError(f"exclude has frames out of range 0..{n - 1}: {bad}")
        if n - len(set(out.exclude)) < 2:
            raise TaskError("at least 2 frames must remain")
        if isinstance(out.ground, int) and not isinstance(out.ground, bool):
            if not 0 <= out.ground < n:
                raise TaskError(f"ground frame {out.ground} out of range 0..{n - 1}")
            if out.ground in out.exclude:
                raise TaskError(f"ground frame {out.ground} is excluded")
        if out.horizon is not None:
            pts = out.horizon
            if len(pts) < 2 or any(len(p) != 2 for p in pts):
                raise TaskError("horizon needs at least 2 [x, y] points")
            if any(not (0 <= v <= 1) for p in pts for v in p):
                raise TaskError("horizon coordinates must be within 0..1")

    def fallback(self, req: StarTrailsRequest) -> StarTrailsPlan:
        fr = req.frames
        bgs = np.array([f.background for f in fr])
        med = float(np.median(bgs))
        mad = float(np.median(np.abs(bgs - med)))
        exclude = [f.index for f in fr if f.background > med + max(5 * mad, 0.5 * med)]
        if len(fr) - len(exclude) < 2:
            exclude = []
        steps = gap_steps_for(req.motion_px, req.arc_px)
        sep = req.sky_pct < 97.0
        sky: Literal["stars", "horizon"] = "stars" if req.sky_by_stars else "horizon"
        why = [f"{steps} gap steps (motion {req.motion_px:.1f}px vs arc {req.arc_px:.1f}px)"]
        if exclude:
            why.append(f"dropped bright-sky frames {exclude}")
        return StarTrailsPlan(exclude=exclude, gap_steps=steps, separate_ground=sep,
                              sky=sky,
                              reason="rule: " + ", ".join(why))

    def dump(self, req: StarTrailsRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> StarTrailsRequest:
        return StarTrailsRequest.model_validate({**data, "thumbnails": images})


STAR_TRAILS_TASK = register_task(StarTrailsTask())


def gap_steps_for(motion: float, arc: float) -> int:
    """Copies needed so that consecutive arcs overlap (spacing at most 0.8 arc)."""
    if arc <= 0 or motion <= arc:
        return 0
    return int(min(MAX_GAP_STEPS, max(0, math.ceil(motion / (0.8 * arc)) - 1)))


def arc_length(fwhm: float, elongation: float) -> float:
    """Star arc length within one exposure from the second moments of its image: a line
    of length L blurred by sigma has variances sigma^2 + L^2/12 and sigma^2."""
    if fwhm <= 0:
        return 0.0
    if elongation < ROUND_ELONGATION:  # measurement noise on round stars
        return fwhm
    e2 = elongation ** 2
    sigma = fwhm / (2.355 * math.sqrt((1 + e2) / 2))
    return math.sqrt(12.0) * sigma * math.sqrt(e2 - 1) + 2.355 * sigma


def build_star_trails_request(frames: Sequence[np.ndarray], prompt: str | None = None,
                              max_side: int = 1024, full_size: tuple[int, int] | None = None,
                              exif: Sequence[Mapping[str, Any]] | None = None
                              ) -> StarTrailsRequest:
    """Measure (downscaled) frames and package them for a model. full_size: (h, w) of the
    originals when `frames` are already downscaled. exif: per frame, for the turned angle."""
    from lumora.core.frames import contact_sheet, downscale, overlay_jpeg, stretch
    from lumora.multi.astro_stack import sky_mask_from_motion, star_quality
    from lumora.multi.meteors import detect_streaks
    from lumora.multi.sky_openings import sky_mask_from_stars
    from lumora.multi.startrail import lighten, motion_px, sky_steps, turned_angle

    if not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"star trails need 2..{MAX_FRAMES} frames")
    small = [downscale(f, max_side) for f in frames]
    sh, sw = small[0].shape[:2]
    mask = sky_mask_from_motion(small)
    by_stars = sky_mask_from_stars(small, mask)
    mask = mask if by_stars is None else by_stars
    sky = mask > 0.5
    quals = [star_quality(f, mask) for f in small]
    streaks: dict[int, int] = {}
    if len(small) >= 3:
        for s in detect_streaks(small, mask):
            streaks[s.frame] = streaks.get(s.frame, 0) + 1
    infos = [TrailFrame(index=i, stars=q["stars"], streaks=streaks.get(i, 0),
                        background=round(float(np.median(f[sky].mean(axis=1)))
                                         if sky.any() else q["background"], 5))
             for i, (f, q) in enumerate(zip(small, quals, strict=True))]
    # sky motion from a few evenly spaced consecutive pairs
    pairs = sorted({round(i * (len(small) - 2) / 4) for i in range(5)}) if len(small) > 2 \
        else [0]
    warps = [sky_steps([small[i], small[i + 1]], mask)[0] for i in pairs]
    motion = float(np.median([motion_px(w, sh, sw) for w in warps]))
    fwhm = float(np.median([q["fwhm_px"] for q in quals]))
    elong = float(np.median([q["elongation"] for q in quals]))
    sheet, shown = contact_sheet([stretch(f) for f in small])
    blend = overlay_jpeg(stretch(lighten(small)), mask, max_side=768)
    h, w = full_size or frames[0].shape[:2]
    return StarTrailsRequest(
        frames=infos, motion_px=round(motion, 2), arc_px=round(arc_length(fwhm, elong), 2),
        width=w, height=h, analysed_side=max(sh, sw),
        sky_pct=round(float(mask.mean() * 100), 1), sky_by_stars=by_stars is not None,
        turned=turned_angle(exif or []), shown=shown, prompt=prompt,
        thumbnails=[sheet, blend])


def execute_star_trails(frames: Sequence[np.ndarray], plan: StarTrailsPlan,
                        small: Sequence[np.ndarray] | None = None,
                        on_frame=None, *, device: str | None = None) -> dict[str, np.ndarray]:
    """frames: full-resolution sequence (may load lazily, read once in order). small:
    downscaled frames for the automatic sky mask (default: `frames`)."""
    import cv2

    from lumora.ai.astro import horizon_to_mask
    from lumora.multi.astro_stack import sky_mask_from_motion
    from lumora.multi.sky_openings import sky_mask_from_stars
    from lumora.multi.startrail import star_trails

    keep = [i for i in range(len(frames)) if i not in set(plan.exclude)]

    class _Kept(Sequence):
        def __len__(self):
            return len(keep)

        def __getitem__(self, i):  # type: ignore[override]
            return frames[keep[i]]

    fs = _Kept()
    first = fs[0]
    h, w = first.shape[:2]
    if not plan.separate_ground:
        mask = None
    elif plan.horizon is not None:
        mask = horizon_to_mask(plan.horizon, h, w, feather_px=max(1.0, max(h, w) / 400))
    else:
        src = [(small if small is not None else frames)[i] for i in keep]
        mask = sky_mask_from_motion(src)
        by_stars = sky_mask_from_stars(src, mask) if plan.sky == "stars" else None
        mask = mask if by_stars is None else by_stars
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    ground = keep.index(plan.ground) if isinstance(plan.ground, int) else plan.ground
    layers = star_trails(fs, None, mask, gap_steps=plan.gap_steps, level=plan.level,
                         fade=plan.fade, ground=ground, on_frame=on_frame, device=device)
    return {**layers, "sky_mask": np.ones((h, w), np.float32) if mask is None else mask}
