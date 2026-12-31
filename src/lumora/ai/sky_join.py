"""The sky-join decision: how a star-registered sky goes behind a foreground shot on its own.

The model sees the sky stack, the foreground with its detected sky tinted, and a first join
made by the rules, plus the exposure difference and how well the two skylines matched. It
decides where the sky sits (the camera may have been pointed elsewhere), how bright the sky
is against the land, whether its colour follows the foreground's sky, the crop, and the
horizon when it was not found. The rule places the sky by the shared ridge and keeps the
light relation the foreground was shot with, except for a sky that would be lifted by more
than 3 stops (land from the blue hour): that one is held back half of the excess over 2.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

LIFT_MAX_EV = 3.0
MAX_SHIFT = 0.5


class SkyJoinRequest(BaseModel):
    width: int
    height: int
    sky_pct: float
    sky_source: str = Field(..., description="How the foreground's sky was found: mask (given), "
                            "model, stars, brightness, colour, or none (give a horizon)")
    placed: bool = Field(..., description="The ridge was found in the sky stack too")
    place_score: float = 0.0
    moved: list[float] = Field([0.0, 0.0], description="Sky moved [right, down], share of "
                               "width and height, measured from the ridge")
    match_ev: float = Field(0.0, description="Stops between the sky stack and the foreground's "
                            "own sky; the sky is brought to that level before sky_ev")
    colour_gains: list[float] = [1.0, 1.0, 1.0]
    reach_pct: float = Field(0.0, description="How far smeared land reached above the ridge, % "
                             "of the long side (it is removed)")
    uncovered_pct: float = 0.0
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class SkyJoinPlan(BaseModel):
    shift: list[float] | None = Field(
        None, description="Move the sky [right, down] by these shares of width and height; "
                          "null = by the ridge seen in both")
    sky_ev: float = Field(0.0, ge=-4, le=4, description="Sky brightness against the level of "
                          "the foreground's own sky, in stops")
    match_colour: bool = Field(False, description="Give the sky the colour of the "
                               "foreground's own sky")
    horizon: list[list[float]] | None = Field(
        None, description="Skyline of the foreground [[x, y], ...] in 0..1, roughly; it is "
                          "refined to the pixel. null = the detected sky")
    crop: bool = Field(True, description="Cut off where a moved sky does not reach")
    reason: str = ""


SYSTEM = """You join a night sky (stacked on the stars, land smeared) to a sharp foreground
that was shot on its own.
Image 0 is the sky stack, image 1 the foreground with its detected sky tinted red (both
stretched for viewing), image 2 a first join by the rules. Measured: placed / place_score (was
the ridge found in both), moved (where the sky went), match_ev (stops between the sky stack
and the foreground's own sky), colour_gains, reach_pct (smeared land above the ridge; it is
removed), uncovered_pct.
Decide:
- shift: null when image 2 has the sky where it belongs. Give [right, down] only when placed is
  false and you can see how far the camera moved. Do not move the Milky Way for composition:
  the picture must show the sky as it stood over this place.
- sky_ev: 0 keeps the sky as bright as the foreground's exposure recorded it. Go -0.5..-1.5
  when the land was exposed much longer or in the blue hour (match_ev above about 2), so the sky
  is not brighter than what lights the land. Fine tuning belongs to the grading step.
- match_colour: true only when both were shot under the same sky but came out in different
  colours (white balance); false when the foreground is from twilight or moonlight.
- horizon: null when the red area follows the skyline (some pixels off is fine). Otherwise the
  skyline from left to right.
- crop: true unless the photographer wants the full frame.
Answer with one JSON object only:
{"shift": [x, y] | null, "sky_ev": float, "match_colour": bool, "horizon": [[x, y], ...] | null,
 "crop": bool, "reason": str}"""


class SkyJoinTask(AITask[SkyJoinRequest, SkyJoinPlan]):
    name = "sky_join"
    output = SkyJoinPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: SkyJoinRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: SkyJoinRequest, out: SkyJoinPlan) -> None:
        if out.shift is not None and (len(out.shift) != 2
                                      or any(abs(v) > MAX_SHIFT for v in out.shift)):
            raise TaskError(f"shift is [right, down], each within +-{MAX_SHIFT}")
        if out.horizon is not None:
            if len(out.horizon) < 2 or any(len(p) != 2 for p in out.horizon):
                raise TaskError("horizon needs at least 2 [x, y] points")
            if any(not (0 <= v <= 1) for p in out.horizon for v in p):
                raise TaskError("horizon coordinates must be within 0..1")
        elif req.sky_source == "none":
            raise TaskError("no sky was found in the foreground: give its skyline as horizon")

    def fallback(self, req: SkyJoinRequest) -> SkyJoinPlan:
        ev = round(-0.5 * (req.match_ev - 2), 2) if req.match_ev > LIFT_MAX_EV else 0.0
        where = "placed by the ridge" if req.placed else "no common ridge: sky left in place"
        return SkyJoinPlan(sky_ev=ev, reason=f"rule: {where}; sky {req.match_ev:+.1f} EV to the "
                                             "foreground's level"
                                             + (f", held back {-ev:.1f} EV" if ev else ""))

    def confidence(self, req: SkyJoinRequest, out: SkyJoinPlan) -> float:
        if req.sky_source == "none" or not req.placed:
            return 0.3
        if req.sky_source == "colour":  # the least sure way to find a sky at night
            return 0.4
        return 0.5 if abs(req.match_ev) > LIFT_MAX_EV or req.uncovered_pct > 10 else 0.85

    def dump(self, req: SkyJoinRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> SkyJoinRequest:
        return SkyJoinRequest.model_validate({**data, "thumbnails": images})


SKY_JOIN_TASK = register_task(SkyJoinTask())


def _by_brightness(img: np.ndarray, times: float = 2.0) -> np.ndarray | None:
    """Sky clearly brighter than the land, as behind most foregrounds and all from twilight:
    everything bright that hangs together with the top edge. None unless it is at least
    `times` as bright as the rest and both sides are nearly pure."""
    import cv2

    from lumora.core.color import luminance

    h, w = img.shape[:2]
    s = min(1.0, 800 / max(h, w))
    y = cv2.resize(luminance(img).astype(np.float32), (round(w * s), round(h * s)),
                   interpolation=cv2.INTER_AREA)
    y = cv2.GaussianBlur(cv2.medianBlur(np.maximum(y, 0), 5), (0, 0), 1.5)
    level = np.log(y + 1e-3 * float(np.percentile(y, 99)) + 1e-9)
    lo, hi = np.percentile(level, [1, 99])
    x = (np.clip((level - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    cut, _ = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = x > cut
    n, lab = cv2.connectedComponents(bright.astype(np.uint8))
    top = np.unique(lab[0][bright[0]])
    if len(top) == 0:
        return None
    sky = np.isin(lab, top)
    # land in the sky or sky in the land (a lake, a second light): not decided by brightness
    if bright[0].mean() < 0.95 or (bright & ~sky).sum() > 0.05 * (~sky).sum():
        return None
    holes = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    if not (~sky).any() or np.median(y[sky]) < times * float(np.median(y[~sky])) or \
            (holes.astype(bool) & ~sky).mean() > 0.03:
        return None
    return cv2.resize(sky.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def find_sky(ground: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Rough sky mask (H x W, 0..1) of the foreground and how it was found: by the
    segmentation model when its weights are there, by its stars, by brightness (no stars show in
    twilight), or by colour."""
    from lumora.core.frames import downscale
    from lumora.masks import segment
    from lumora.masks.semantic import compute_masks
    from lumora.multi.astro_stack import sky_mask_from_image

    small = downscale(np.asarray(ground, np.float32), 2048)

    def usable(m: np.ndarray | None) -> bool:
        return m is not None and 0.02 < float((m > 0.5).mean()) < 0.98

    def named() -> np.ndarray | None:
        return compute_masks(small, ["sky"]).masks.get("sky")

    found, source = None, "none"
    if segment.ready() and usable(m := named()):
        found, source = m, "model"
    if found is None:
        m, how = sky_mask_from_image(small)
        if how == "auto" and usable(m):
            found, source = m, "stars"
    if found is None and usable(m := _by_brightness(small)):
        found, source = m, "brightness"
    if found is None and not segment.ready() and usable(m := named()):
        found, source = m, "colour"
    if found is None:
        return None, "none"
    import cv2

    h, w = ground.shape[:2]
    return cv2.resize(np.asarray(found, np.float32), (w, h),
                      interpolation=cv2.INTER_LINEAR), source


def build_sky_join_request(sky: np.ndarray, ground: np.ndarray, prompt: str | None = None,
                           mask: np.ndarray | None = None) -> SkyJoinRequest:
    """Measure small copies, make a first join and package both for a model."""
    from lumora.core.frames import downscale, overlay_jpeg, stretch, thumbnail_jpeg

    if sky.shape != ground.shape:
        raise ValueError(f"the sky stack and the foreground differ in size: {sky.shape[:2]} and "
                         f"{ground.shape[:2]}; both must come from the same camera and lens, "
                         "uncropped")
    h, w = ground.shape[:2]
    s, g = downscale(sky, 1024), downscale(ground, 1024)
    if mask is None:
        mask, source = find_sky(g)
    else:
        mask, source = downscale(mask, 1024), "mask"
    shown = [thumbnail_jpeg(stretch(s), 768)]
    if mask is None:
        return SkyJoinRequest(width=w, height=h, sky_pct=0, sky_source="none", placed=False,
                              prompt=prompt, thumbnails=[*shown, thumbnail_jpeg(stretch(g), 768)])
    from lumora.multi.sky_join import join

    first = join(s, g, mask, crop=False)
    r = first["report"]
    return SkyJoinRequest(
        width=w, height=h, sky_pct=round(100 * float((mask > 0.5).mean()), 1),
        sky_source=source, placed=bool(r["ok"]), place_score=r["score"],
        moved=[round(-r["shift_px"][0] / g.shape[1], 4), round(-r["shift_px"][1] / g.shape[0], 4)],
        match_ev=r["match_ev"], colour_gains=r["colour_gains"],
        reach_pct=round(100 * r["reach_px"] / max(g.shape[:2]), 1),
        uncovered_pct=r["uncovered_pct"], prompt=prompt,
        thumbnails=[*shown, overlay_jpeg(stretch(g), mask * 0.6, max_side=768),
                    thumbnail_jpeg(stretch(first["image"]), 768)])


def execute_sky_join(sky: np.ndarray, ground: np.ndarray, plan: SkyJoinPlan,
                     mask: np.ndarray | None = None) -> dict[str, Any]:
    """`lumora.multi.sky_join.join` as the plan says, with `warnings` in the report. A horizon
    in the plan wins over `mask`, which wins over the detected sky."""
    from lumora.ai.astro import horizon_to_mask
    from lumora.multi.sky_join import join, shift_warp

    h, w = ground.shape[:2]
    if plan.horizon is not None:
        mask = horizon_to_mask(plan.horizon, h, w)
    elif mask is None:
        mask, _ = find_sky(ground)
    if mask is None or not 0 < float((mask > 0.5).mean()) < 1:
        raise TaskError("no skyline in the foreground: give a horizon in the plan or a mask")
    warp = shift_warp(plan.shift[0] * w, plan.shift[1] * h) if plan.shift is not None else None
    out = join(sky, ground, mask, warp, plan.sky_ev, plan.match_colour, plan.crop)
    r = out["report"]
    warnings = []
    if not r.get("ok", 1):
        warnings.append("the ridge was not found in the sky stack, so the sky stays where it "
                        "was; give shift if the camera was pointed elsewhere")
    if r["match_ev"] + plan.sky_ev > LIFT_MAX_EV:
        warnings.append(f"the sky was lifted {r['match_ev'] + plan.sky_ev:.1f} EV to the "
                        "foreground's level: it may look like day; lower sky_ev")
    if r["filled_pct"] > 1:
        warnings.append(f"{r['filled_pct']:.1f} % of the sky was hidden by the smeared land and "
                        "is filled in without stars")
    if (r.get("background_error_pct") or 0) > 8:
        warnings.append("the sky next to the ridge is hard to predict (clouds, a glow): look at "
                        "it closely")
    if r["uncovered_pct"] > 15:
        warnings.append(f"the moved sky leaves {r['uncovered_pct']:.0f} % of the frame without "
                        "stacked sky")
    out["warnings"] = warnings
    return out
