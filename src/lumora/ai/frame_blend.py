"""The frame blend decision: which moment to take where (issue #129).

One tripod view, several frames: minutes apart (blue hour for the sky, golden hour for the
land), at several exposures, or a series of short exposures that together look like a long
one. The model sees the frames with their numbers and picks a base frame and, for areas of
it, another frame, a combination of all frames, or the light of chosen frames with the detail
of all of them (`lumora.multi.borrow_detail`). Skies come from the same view only: a frame
that does not match the base is refused.

Rule fallback: frames of about the same brightness are averaged (a longer exposure);
otherwise the sky comes from the brightest frame that does not clip it and the land from the
frame closest to middle grey.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lumora.ai.task import AITask, TaskError, register_task
from lumora.multi.borrow_detail import MIN_FRAMES

MAX_FRAMES = 60
MAX_AREAS = 8
NAMED = ("all", "sky", "foreground", "water", "subject")
SAME_LIGHT_EV = 0.35  # spread of the frames' brightness that still is one exposure
SKY_CLIP_PCT = 1.0


class BlendFrame(BaseModel):
    index: int
    seconds: float | None = Field(None, description="Capture time after the first frame")
    exposure_s: float | None = None
    mean_luma: float
    sky_luma: float | None = None
    sky_clipped_pct: float | None = None
    ground_luma: float | None = None


class FrameBlendRequest(BaseModel):
    frames: list[BlendFrame]
    areas: list[str] = Field([], description="Areas that can be named (cut out of the base)")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class LightOf(BaseModel):
    """The light of these frames, with the detail of every frame that is not excluded."""
    model_config = ConfigDict(extra="forbid")

    light: list[int] = Field(..., min_length=1)

    @field_validator("light", mode="before")
    @classmethod
    def _one(cls, v: Any) -> Any:
        return [v] if isinstance(v, int) else v


class BlendArea(BaseModel):
    area: str | list[tuple[float, float]] = Field(
        ..., description="A name from `areas`, or a polygon [[x, y], ...] in 0..1 of the base")
    source: int | Literal["mean", "max", "median"] | LightOf = Field(
        ..., description="Frame index, a combination of all frames that are not excluded, or "
                         "{\"light\": [frames]}: their light, the detail of all")

    @model_validator(mode="after")
    def _polygon(self) -> BlendArea:
        if isinstance(self.area, list):
            if len(self.area) < 3:
                raise ValueError("a polygon needs at least 3 points")
            if any(not (0 <= v <= 1) for p in self.area for v in p):
                raise ValueError("polygon points are 0..1 of the frame")
        return self


class FrameBlendPlan(BaseModel):
    base: int = Field(..., description="The frame every area not listed comes from")
    areas: list[BlendArea] = Field([], max_length=MAX_AREAS,
                                   description="Applied in order; later ones win")
    exclude: list[int] = Field([], description="Frames left out of mean / max / median / light")
    reason: str = ""


SYSTEM = """You blend frames of one tripod view into one picture.
You see the frames, numbered (a contact sheet when there are many). Per frame: seconds after
the first, exposure, brightness of the whole, sky and ground (0..1 as displayed) and how much of
the sky is clipped. `areas` are the areas that can be named; others are polygons.
Decide:
- base: the frame that everything not listed comes from. For a landscape usually the one with
  the best light on the land.
- areas, in order, later ones win: {"area": name or [[x, y], ...], "source": frame index |
  "mean" | "max" | "median" | {"light": [frame, ...]}}. "all" is the whole picture.
  mean = one long exposure: silky water, drawn-out clouds. max = light trails, fireworks.
  median = people and cars that keep moving disappear.
  {"light": [i]} = frame i with far less noise: its light and shadows, detail learned from all
  frames even when their light differs (somebody moving a lamp, passing clouds). For dark or
  noisy bursts of 8+ frames. Several frames = their average light, e.g. those without a lamp.
  Add the moving sky as an area from one frame; a person only if the scene behind shines
  through them, drawn tight (it keeps that frame's grain).
  Examples: blue-hour sky on golden-hour land: base 3, sky from 7. Flowing water, still land:
  "all" mean, then "foreground" from the base, then the water polygon mean.
- exclude: frames with a bump, a headlight or a person in the way (mean, max, median, light only).
Keep it believable: one direction of light, sky never brighter than what lights the land,
reflections in water from the same source as the sky above. When one frame is simply the
best, answer with that base and no areas.
Answer with one JSON object only:
{"base": int, "areas": [{"area": str | [[x, y], ...], "source": int | "mean" | "max" |
 "median" | {"light": [int]}}], "exclude": [int], "reason": str}"""


class FrameBlendTask(AITask[FrameBlendRequest, FrameBlendPlan]):
    name = "frame_blend"
    output = FrameBlendPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: FrameBlendRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.frames)} frames. areas: {json.dumps(req.areas)}"]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        lines += [json.dumps(f.model_dump(exclude_none=True)) for f in req.frames]
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: FrameBlendRequest, out: FrameBlendPlan) -> None:
        n = len(req.frames)
        lights = [i for a in out.areas if isinstance(a.source, LightOf) for i in a.source.light]
        used = [out.base, *out.exclude, *lights, *(a.source for a in out.areas
                                                   if isinstance(a.source, int))]
        bad = sorted({i for i in used if not 0 <= i < n})
        if bad:
            raise TaskError(f"unknown frame indices {bad}; frames are 0..{n - 1}")
        for a in out.areas:
            if isinstance(a.area, str) and a.area not in req.areas:
                raise TaskError(f"unknown area {a.area!r}; use {', '.join(req.areas)} or a polygon")
        if any(isinstance(a.source, str) for a in out.areas) and n - len(set(out.exclude)) < 2:
            raise TaskError("mean, max and median need at least 2 frames")
        if lights and n - len(set(out.exclude)) < MIN_FRAMES:
            raise TaskError(f"light needs at least {MIN_FRAMES} frames that are not excluded")
        if set(lights) & set(out.exclude):
            raise TaskError(f"light frames {sorted(set(lights) & set(out.exclude))} are excluded")

    def fallback(self, req: FrameBlendRequest) -> FrameBlendPlan:
        fs = req.frames
        middle = min(fs, key=lambda f: abs(
            (f.ground_luma if f.ground_luma is not None else f.mean_luma) - 0.46)).index
        if _same_light(fs):
            return FrameBlendPlan(base=middle, areas=[BlendArea(area="all", source="mean")],
                                  reason=f"rule: {len(fs)} frames of the same light averaged, "
                                         "like one longer exposure")
        if "sky" in req.areas:
            clean = [f for f in fs if (f.sky_clipped_pct or 0) <= SKY_CLIP_PCT] or \
                [min(fs, key=lambda f: f.sky_clipped_pct or 0)]
            sky = max(clean, key=lambda f: f.sky_luma or 0).index
            if sky != middle:
                return FrameBlendPlan(base=middle, areas=[BlendArea(area="sky", source=sky)],
                                      reason=f"rule: land from frame {middle} (closest to "
                                             f"middle grey), sky from frame {sky} (brightest "
                                             "without clipping)")
        return FrameBlendPlan(base=middle, reason=f"rule: frame {middle} is closest to middle "
                                                  "grey")

    def confidence(self, req: FrameBlendRequest, out: FrameBlendPlan) -> float:
        """Averaging one exposure is safe; choosing between moments is a matter of taste."""
        return 0.7 if _same_light(req.frames) else 0.4

    def dump(self, req: FrameBlendRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> FrameBlendRequest:
        return FrameBlendRequest.model_validate({**data, "thumbnails": images})


FRAME_BLEND_TASK = register_task(FrameBlendTask())


def _same_light(frames: Sequence[BlendFrame]) -> bool:
    y = np.array([max(f.mean_luma, 0.01) for f in frames]) ** 2.2  # display -> about linear
    return float(np.log2(y.max() / y.min())) <= SAME_LIGHT_EV


def build_frame_blend_request(frames: Sequence[np.ndarray], prompt: str | None = None,
                              seconds: Sequence[float | None] | None = None,
                              exposures: Sequence[float | None] | None = None
                              ) -> FrameBlendRequest:
    """Measure the frames on small copies and package them for a model."""
    import cv2

    from lumora.core.frames import contact_sheet, downscale, exposure_measures, thumbnail_jpeg
    from lumora.core.io import to_display
    from lumora.masks.semantic import compute_masks

    if not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"a frame blend needs 2..{MAX_FRAMES} frames")
    small = [downscale(np.asarray(f, np.float32), 768) for f in frames]
    if len({s.shape for s in small}) > 1:
        raise ValueError("the frames differ in size")
    mid = small[len(small) // 2]
    masks = compute_masks(mid, ["sky", "foreground", "water", "subject"]).masks
    named = [k for k in NAMED if k == "all" or (k in masks and (masks[k] > 0.5).mean() > 0.01)]
    sky = masks["sky"] > 0.5 if "sky" in named else None
    rows = []
    for i, s in enumerate(small):
        d = to_display(s)
        y = cv2.cvtColor(np.ascontiguousarray(d, np.float32), cv2.COLOR_RGB2GRAY)
        extra: dict[str, Any] = {}
        if sky is not None:
            extra["sky_luma"] = round(float(y[sky].mean()), 3)
            extra["sky_clipped_pct"] = round(100 * float((d.max(axis=2) >= 0.99)[sky].mean()), 2)
            if (~sky).any():
                extra["ground_luma"] = round(float(y[~sky].mean()), 3)
        rows.append(BlendFrame(index=i, mean_luma=exposure_measures(s)["mean_luma"],
                               seconds=seconds[i] if seconds else None,
                               exposure_s=exposures[i] if exposures else None, **extra))
    thumbs = [thumbnail_jpeg(s, 640) for s in small] if len(small) <= 6 else \
        [contact_sheet(small, tile=240, max_tiles=16)[0]]
    return FrameBlendRequest(frames=rows, areas=named, prompt=prompt, thumbnails=thumbs)


def execute_frame_blend(frames: Sequence[np.ndarray], plan: FrameBlendPlan,
                        masks: Mapping[str, np.ndarray] | None = None) -> dict[str, Any]:
    """{'image': linear float32, 'aligned': {frame: {moved_px, match}}, 'combined': int,
    'borrowed': one report per {"light": [...]} source}.

    masks: named areas of the base frame; computed when missing."""
    import cv2

    from lumora.core.frames import downscale
    from lumora.multi.borrow_detail import borrow_detail
    from lumora.multi.frame_blend import align_to, combine, paste_area

    base = np.asarray(frames[plan.base], np.float32)
    h, w = base.shape[:2]
    names = {a.area for a in plan.areas if isinstance(a.area, str)} - {"all"}
    have = dict(masks or {})
    if names - set(have):
        from lumora.masks.semantic import compute_masks

        have = {**compute_masks(downscale(base, 2048), names).masks, **have}
    lost = sorted(names - set(have))
    if lost:
        raise TaskError(f"the base frame has no {', '.join(lost)}; give a polygon instead")

    combos = {a.source for a in plan.areas if isinstance(a.source, str)}
    lights = {tuple(sorted(set(a.source.light))) for a in plan.areas
              if isinstance(a.source, LightOf)}
    pool = [i for i in range(len(frames)) if i not in set(plan.exclude)] \
        if combos or lights else []
    single = {a.source for a in plan.areas if isinstance(a.source, int)}
    aligned: dict[int, np.ndarray] = {plan.base: base}
    info: dict[int, dict[str, float]] = {}
    for i in sorted((set(pool) | single) - {plan.base}):
        moved, info[i] = align_to(base, frames[i], f"frame {i}")
        aligned[i] = moved.astype(np.float16) if len(pool) > 8 else moved
    made: dict[Any, np.ndarray] = {how: combine([aligned[i] for i in pool], how)
                                   for how in combos}
    borrowed = []
    for light in sorted(lights):
        made[light], rep = borrow_detail([aligned[i] for i in pool],
                                         [pool.index(i) for i in light])
        borrowed.append({"light": list(light), **rep})

    out = base
    for a in plan.areas:
        if isinstance(a.source, LightOf):
            src = made[tuple(sorted(set(a.source.light)))]
        else:
            src = made[a.source] if isinstance(a.source, str) else aligned[a.source]
        if a.area == "all":
            out = np.asarray(src, np.float32)
            continue
        if isinstance(a.area, str):
            m = have[a.area]
        else:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(np.array(a.area) * (w, h)).astype(np.int32)], 1)
            m = m.astype(np.float32)
        out = paste_area(out, src, m)
    return {"image": np.asarray(out, np.float32), "aligned": info, "combined": len(pool),
            "borrowed": borrowed}
