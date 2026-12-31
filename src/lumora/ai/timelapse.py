"""The timelapse decision: how to treat a whole sequence.

The model sees a contact sheet of sampled frames and a chart of the measured brightness,
the camera's exposure (EV) and the resulting scene brightness, plus counts of exposure
steps and camera jitter. It decides:
- keyframes to grade (each graded with the `grading` task via prepare_edit/submit_edit,
  frames in between are interpolated) and range prompts ("make the last third bluer")
  that become the grading prompts of the keyframes inside that range;
- how much of the real day-to-night (or night-to-day) brightness change to keep, and the
  deflicker smoothing window;
- how to keep the light even: ignore passing lights, a reference area to measure, limits on
  the corrections, and a gradual white balance where the camera's automatic one jumps;
- whether to stabilise.
The rule fallback spreads 3-9 keyframes evenly, keeps half of a holy-grail ramp (otherwise as
much as the camera kept, i.e. a pure deflicker), ignores passing lights, limits the corrections,
smooths a white balance that jumps and stabilises when the camera jitters.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

CURVE_POINTS = 64
HOLY_GRAIL_EV = 2.0  # rule: an exposure range above this many stops is a day-to-night ramp
JITTER_PX = 0.5


class Segment(BaseModel):
    start: int
    end: int
    prompt: str = Field(..., min_length=1)


class TimelapseRequest(BaseModel):
    n_frames: int
    ev_known: bool
    exposure_steps: int = Field(..., description="Jumps of >= 0.2 EV in the camera exposure")
    rounded_exposure_steps: int = Field(0, description="Jumps in the EXIF exposure that are "
                                                       "not in the pixels: rounding, ignored")
    white_balance_steps: int = Field(0, description="Changes of the camera's automatic white "
                                                    "balance between two frames")
    ev_range: float = 0.0
    camera_keep: float = Field(1.0, description="How much of the real change of light the "
                                                "camera's own frames show, as "
                                                "keep_brightness_change")
    jitter_px: float
    sample_indices: list[int]
    brightness_log2: list[float] = Field(..., description="Measured, at sample_indices")
    scene_log2: list[float] = Field(..., description="Brightness + EV: the real light")
    shown: list[int] = Field([], description="Frame indices on the contact sheet")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class TimelapsePlan(BaseModel):
    keyframes: list[int] = Field(..., description="Frame indices to grade")
    keep_brightness_change: float = Field(
        1.0, ge=0.0, le=1.0, description="0 = constant brightness, 1 = follow the real "
                                         "change of light (dusk gets dark)")
    deflicker_window: int = Field(15, ge=3, le=301)
    ignore_passing_lights: bool = Field(
        False, description="Follow the typical pixel instead of the median of the frame")
    reference_area: list[float] | None = Field(
        None, description="Measure brightness only here: left, top, right, bottom as "
                          "fractions of the frame, e.g. a piece of plain sky")
    limit_corrections: bool = Field(
        False, description="A correction may not burn out highlights or lift by over 2 stops")
    smooth_white_balance: bool = Field(
        False, description="Between keyframes move gradually from one white to the next "
                           "instead of following the camera's automatic jumps")
    stabilise: bool = False
    segments: list[Segment] = Field([], description="Range prompts for the keyframes inside")
    reason: str = ""


SYSTEM = """You plan the processing of a timelapse sequence.
Image 0 is a contact sheet of sampled frames (labelled with their frame index). Image 1 is a
chart over the whole sequence: white = measured brightness, yellow = real scene light
(brightness corrected by the camera's exposure changes), red ticks = camera exposure steps.
Decide:
- keyframes: frame indices that will be graded individually (the first and last frame plus
  frames where the light or mood changes, e.g. sunset, blue hour, first stars). 3-9 is
  typical; frames in between are interpolated.
- segments: optional range prompts from the photographer's wishes, e.g.
  {"start": 200, "end": 299, "prompt": "bluer, calmer"}; each must contain a keyframe and
  becomes the grading prompt for the keyframes inside it.
- keep_brightness_change: 0..1 of the real change of light (yellow). `camera_keep` is what
  the camera itself kept: use that value when the photographer wants the look of the frames
  as shot (only flicker and shake removed), since 1 makes a dusk darker at its end than the
  camera did. For day-to-night: about 0.3-0.7 so night still looks like night without going
  black; 1 for sequences with steady light (pure deflicker).
- deflicker_window: smoothing length in frames (odd, ~5-61; longer = smoother).
- ignore_passing_lights: true unless you have a reason; lamps, cars and clouds then do not
  darken the rest of the frame.
- reference_area: null, or [left, top, right, bottom] as fractions of the frame when only one
  part has steady light (a piece of plain sky away from the sun, moon and lamps).
- limit_corrections: true, so that brightening does not burn out highlights.
- smooth_white_balance: true when white_balance_steps > 0 (automatic white balance), so
  colours do not jump.
- stabilise: true if the camera shakes or creeps (jitter_px above ~0.5).
Answer with one JSON object only:
{"keyframes": [int], "keep_brightness_change": float, "deflicker_window": int,
 "ignore_passing_lights": bool, "reference_area": [float] | null, "limit_corrections": bool,
 "smooth_white_balance": bool, "stabilise": bool,
 "segments": [{"start": int, "end": int, "prompt": str}], "reason": str}"""


class TimelapsePlanTask(AITask[TimelapseRequest, TimelapsePlan]):
    name = "timelapse"
    old_names = ("timelapse_plan",)
    output = TimelapsePlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: TimelapseRequest) -> tuple[str, list[bytes]]:
        data = req.model_dump(exclude={"thumbnails", "prompt"})
        lines = [f"{req.n_frames} frames (indices 0..{req.n_frames - 1})."]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        lines.append(json.dumps(data))
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: TimelapseRequest, out: TimelapsePlan) -> None:
        n = req.n_frames
        if not out.keyframes:
            raise TaskError("keyframes needs at least one frame index")
        bad = [k for k in out.keyframes if not 0 <= k < n]
        if bad:
            raise TaskError(f"keyframes {bad} are outside 0..{n - 1}")
        a = out.reference_area
        if a is not None and not (len(a) == 4 and 0 <= a[0] < a[2] <= 1
                                  and 0 <= a[1] < a[3] <= 1):
            raise TaskError("reference_area must be [left, top, right, bottom] with "
                            "0 <= left < right <= 1 and 0 <= top < bottom <= 1")
        for s in out.segments:
            if not 0 <= s.start <= s.end < n:
                raise TaskError(f"segment {s.start}..{s.end} must satisfy "
                                f"0 <= start <= end <= {n - 1}")
            if not any(s.start <= k <= s.end for k in out.keyframes):
                raise TaskError(f"segment {s.start}..{s.end} contains no keyframe; add one")

    def parse(self, req: TimelapseRequest, text: str) -> TimelapsePlan:
        out = super().parse(req, text)
        out.keyframes = sorted(set(out.keyframes))
        if out.deflicker_window % 2 == 0:
            out.deflicker_window += 1
        return out

    def fallback(self, req: TimelapseRequest) -> TimelapsePlan:
        from lumora.timelapse.keyframes import pick_keyframes

        n = req.n_frames
        intervals = int(np.clip(n // 10, 2, 8))
        keys = pick_keyframes(n, every=max(1, int(np.ceil((n - 1) / intervals))))
        holy = req.ev_known and req.ev_range >= HOLY_GRAIL_EV
        window = int(np.clip(n // 8, 5, 31)) | 1
        return TimelapsePlan(
            keyframes=keys, keep_brightness_change=0.5 if holy else req.camera_keep,
            deflicker_window=window, stabilise=req.jitter_px > JITTER_PX,
            ignore_passing_lights=True, limit_corrections=True,
            smooth_white_balance=req.white_balance_steps > 0,
            reason="rule: even keyframes; " + ("keep half of the day-to-night change"
                                               if holy else "deflicker only"))

    def dump(self, req: TimelapseRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> TimelapseRequest:
        return TimelapseRequest.model_validate({**data, "thumbnails": images})


TIMELAPSE_TASK = register_task(TimelapsePlanTask())


def keyframe_prompts(plan: TimelapsePlan) -> dict[int, str | None]:
    """Grading prompt per keyframe (the last matching segment wins; None = base grade)."""
    out: dict[int, str | None] = {}
    for k in plan.keyframes:
        out[k] = None
        for s in plan.segments:
            if s.start <= k <= s.end:
                out[k] = s.prompt
    return out


def chart_jpeg(brightness: np.ndarray, scene: np.ndarray, steps: Sequence[int],
               w: int = 640, h: int = 240) -> bytes:
    import cv2

    from lumora.core.frames import encode_jpeg

    img = np.full((h, w, 3), 24, np.uint8)
    n = len(brightness)
    lo = float(min(brightness.min(), scene.min())) - 0.2
    hi = float(max(brightness.max(), scene.max())) + 0.2

    def pts(v):
        xs = np.linspace(8, w - 8, n)
        ys = h - 8 - (v - lo) / max(hi - lo, 1e-6) * (h - 16)
        return np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)

    for s in steps:
        x = int(8 + (w - 16) * s / max(n - 1, 1))
        cv2.line(img, (x, h - 14), (x, h - 2), (230, 60, 60), 1)
    cv2.polylines(img, [pts(scene)], False, (240, 220, 60), 1, cv2.LINE_AA)
    cv2.polylines(img, [pts(brightness)], False, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(img, f"0..{n - 1}  white: measured  yellow: scene light  red: EV steps",
                (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return encode_jpeg(img.astype(np.float32) / 255.0)


def camera_keep(measured: np.ndarray, scene: np.ndarray) -> float:
    """The `keep_brightness_change` that follows the camera's own frames: the slope of the
    measured brightness over the real light. 1 when the light hardly changes."""
    x = scene - np.mean(scene)
    if np.subtract(*np.percentile(scene, [95, 5])) < 0.5:
        return 1.0
    return round(float(np.clip(x @ (measured - np.mean(measured)) / (x @ x), 0, 1)), 2)


def build_timelapse_request(frames: Sequence[np.ndarray], ev: Sequence[float] | None,
                            prompt: str | None = None, *, device=None,
                            whites: Sequence[tuple[float, float] | None] | None = None,
                            ) -> TimelapseRequest:
    """Measure a sequence (ideally already downscaled) and package it for a model.
    whites: as-shot white (K, tint) per frame, from RAW files."""
    from lumora.core.frames import contact_sheet
    from lumora.timelapse.deflicker import frame_brightness
    from lumora.timelapse.exposure import checked_ev, white_steps
    from lumora.timelapse.holygrail import detect_steps
    from lumora.timelapse.stabilise import estimate_shifts, jitter

    n = len(frames)
    if n < 2:
        raise ValueError("a timelapse needs at least 2 frames")
    b = frame_brightness(list(frames), device=device)
    evs, rounded = (None, []) if ev is None else checked_ev(b, ev)
    scene = b if evs is None else b + (evs - evs[0])
    steps = [] if evs is None else detect_steps(evs)
    jit = jitter(estimate_shifts(frames, max_side=400))
    idx = sorted({round(i * (n - 1) / (CURVE_POINTS - 1)) for i in range(CURVE_POINTS)}) \
        if n > CURVE_POINTS else list(range(n))
    sheet, shown = contact_sheet(list(frames), max_tiles=16)
    return TimelapseRequest(
        n_frames=n, ev_known=evs is not None, exposure_steps=len(steps),
        rounded_exposure_steps=len(rounded),
        white_balance_steps=len(white_steps(whites or [])),
        ev_range=0.0 if evs is None else round(float(evs.max() - evs.min()), 2),
        camera_keep=camera_keep(b, scene), jitter_px=round(jit, 2), sample_indices=idx,
        brightness_log2=[round(float(b[i]), 3) for i in idx],
        scene_log2=[round(float(scene[i]), 3) for i in idx], shown=shown, prompt=prompt,
        thumbnails=[sheet, chart_jpeg(b, scene, steps)])


def check_chart_jpeg(before: np.ndarray, after: np.ndarray, w: int = 640, h: int = 240) -> bytes:
    """Brightness per frame before (grey) and after (green), each around its own mean."""
    import cv2

    from lumora.core.frames import encode_jpeg

    img = np.full((h, w, 3), 24, np.uint8)
    curves = [before - np.mean(before), after - np.mean(after)]
    lo, hi = min(c.min() for c in curves) - 0.1, max(c.max() for c in curves) + 0.1
    for c, colour in zip(curves, ((170, 170, 170), (90, 220, 120)), strict=True):
        xs = np.linspace(8, w - 8, len(c))
        ys = h - 8 - (c - lo) / (hi - lo) * (h - 36)
        line = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [line], False, colour, 1, cv2.LINE_AA)
    cv2.putText(img, f"brightness of frames 0..{len(before) - 1}, {hi - lo:.1f} stops high  "
                     "grey: files  green: result", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (200, 200, 200), 1, cv2.LINE_AA)
    return encode_jpeg(img.astype(np.float32) / 255.0)
