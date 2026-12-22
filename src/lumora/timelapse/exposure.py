"""Even light in a timelapse: what to trust, what to measure, how far to correct, and a
check of the rendered result.

- `checked_ev`: a camera in aperture priority changes its shutter without steps but writes
  it to EXIF rounded to thirds of a stop. Those steps are not in the pixels; undoing them
  would add brightness waves. Each noted step is compared with the measured brightness.
- `steady_brightness`: how the typical pixel changes from frame to frame, so a lamp, a car
  or a cloud that covers part of the frame does not pull the whole frame down.
- `limit_target`: a correction may not push highlights over white or lift a dark frame until
  only noise is left.
- `exposure_check`: brightness curve before and after, burnt-out and black areas, and the
  numbers of the frames to look at.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from lumora.core.color import luminance
from lumora.timelapse.deflicker import smooth_curve
from lumora.timelapse.holygrail import detect_steps

WHITE = 0.98  # linear channel value from where a source pixel counts as burnt out
HEADROOM_EV = 0.05  # kept free below white when a correction brightens
MAX_LIFT_EV = 2.0  # a deeper lift shows more noise than picture
WB_MIRED, WB_TINT = 1.0, 1.0  # smallest change of white between two frames that counts
BURNT_SHARE = 0.001  # of the frame, worth a warning
BLACK_SHARE = 0.05
DARK = 0.7  # display value; a sequence whose brightest detail stays below looks underexposed


# ---- capture exposure -------------------------------------------------------------------------

def checked_ev(brightness_log2: np.ndarray, ev: Sequence[float]) -> tuple[np.ndarray, list[int]]:
    """(EV per frame, indices of steps that are only rounding).

    A real step of the camera changes the picture by the same amount the other way. Where it
    does not, the noted value was rounded: the true exposure passed the middle between both
    values at that moment, so those points are joined by straight lines. Real steps stay
    exactly as noted. A step well above the flicker is judged by itself, the rest together."""
    b, ev = np.asarray(brightness_log2, np.float64), np.asarray(ev, np.float64)
    steps = detect_steps(ev)
    if not steps:
        return ev.copy(), []
    db, dev = np.diff(b), np.diff(ev)
    at = np.array(steps) - 1
    quiet = np.ones(len(db), bool)
    quiet[at] = False
    followed = []
    for i in at:
        near = [j for j in range(max(0, i - 3), min(len(db), i + 4)) if quiet[j]]
        trend = float(np.median(db[near])) if near else 0.0
        followed.append(-(db[i] - trend))
    followed, size = np.array(followed), dev[at]
    together = float(np.sum(followed * size) / np.sum(size**2))
    rest = db[quiet]
    noise = 1.4826 * float(np.median(np.abs(rest - np.median(rest)))) if len(rest) > 2 else np.inf
    share = np.where(np.abs(size) > 6 * noise, followed / size, together)
    rounded = at[share < 0.5]
    if not len(rounded):
        return ev.copy(), []
    jumps = np.zeros(len(dev))
    jumps[rounded] = dev[rounded]
    noted = np.concatenate([[0.0], np.cumsum(jumps)])
    return ev - noted + _joined(noted, rounded), [int(i) + 1 for i in rounded]


def _joined(noted: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Straight lines through the middles of the steps after the frames `at`; the ends go on
    at the same rate for at most half a step."""
    n = len(noted)
    x, y = at + 0.5, (noted[at] + noted[at + 1]) / 2
    frames = np.arange(n, dtype=np.float64)
    out = np.interp(frames, x, y)
    first, last = noted[at[0] + 1] - noted[at[0]], noted[at[-1] + 1] - noted[at[-1]]
    if len(x) > 1:
        rate0, rate1 = (y[1] - y[0]) / (x[1] - x[0]), (y[-1] - y[-2]) / (x[-1] - x[-2])
    else:
        rate0 = rate1 = first / max(n - 1, 1)
    head, tail = frames < x[0], frames > x[-1]
    out[head] = y[0] + np.clip((frames[head] - x[0]) * rate0, -abs(first) / 2, abs(first) / 2)
    out[tail] = y[-1] + np.clip((frames[tail] - x[-1]) * rate1, -abs(last) / 2, abs(last) / 2)
    return out


# ---- measuring --------------------------------------------------------------------------------

def reference_mask(shape: tuple[int, int], area: Sequence[float]) -> np.ndarray:
    """Mask of a rectangle (left, top, right, bottom as fractions of the frame)."""
    h, w = shape
    x0, y0, x1, y1 = area
    m = np.zeros((h, w), np.float32)
    m[round(y0 * h):max(round(y1 * h), round(y0 * h) + 1),
      round(x0 * w):max(round(x1 * w), round(x0 * w) + 1)] = 1
    return m


def steady_brightness(frames: Sequence[np.ndarray], mask: np.ndarray | None = None) -> np.ndarray:
    """log2 brightness per frame as the summed median change of the pixels from one frame to
    the next, on the level of the frames' own median brightness. Cheap on downscaled frames,
    so it needs no compute device."""
    path, level, prev = [0.0], [], None
    keep = None if mask is None else mask > 0.5
    for f in frames:
        y = luminance(f)
        cur = np.log2(np.maximum(y if keep is None else y[keep], 1e-6))
        level.append(float(np.median(cur)))
        if prev is not None:
            path.append(path[-1] + float(np.median(cur - prev)))
        prev = cur
    path = np.array(path)
    return path + float(np.mean(level) - np.mean(path))


def highlight_level(frames: Sequence[np.ndarray]) -> np.ndarray:
    """log2 of the brightest detail of each frame (99.9 % of what is not burnt out)."""
    out = []
    for f in frames:
        top = f.max(axis=2)
        top = top[top < WHITE]
        out.append(float(np.percentile(top, 99.9)) if top.size else WHITE)
    return np.log2(np.maximum(out, 1e-6))


def burnt_share(img: np.ndarray, white: float = WHITE) -> float:
    """Share of the pixels with a channel at white."""
    return float(np.mean(img.max(axis=2) >= white))


def black_share(img: np.ndarray, black: float = 0.004) -> float:
    return float(np.mean(img.max(axis=2) <= black))


# ---- limits -----------------------------------------------------------------------------------

def limit_target(target: np.ndarray, brightness: np.ndarray, highlights: np.ndarray,
                 window: int) -> np.ndarray:
    """`target` (log2 brightness wanted per frame), lowered where reaching it would push
    highlights over white or lift by more than MAX_LIFT_EV. It never goes below the captured
    level: this undoes a correction, it does not darken. The limits are smoothed like the
    target, and a short light (less than half the window) does not move them."""
    window = max(1, min(window, len(target)) | 1)
    captured = smooth_curve(brightness, window)
    above = highlights - brightness  # free of flicker: both move together
    pad = window // 2
    padded = np.pad(above, pad, mode="edge")
    above = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
    room = -HEADROOM_EV - smooth_curve(above, window)
    return np.minimum(target, np.minimum(np.maximum(room, captured), captured + MAX_LIFT_EV))


# ---- white balance ----------------------------------------------------------------------------

def white_steps(whites: Sequence[tuple[float, float] | None]) -> list[int]:
    """Frames whose as-shot white (K, tint) differs from the frame before; [] if unknown."""
    if any(w is None for w in whites):
        return []
    return [i for i, (a, b) in enumerate(zip(whites, whites[1:], strict=False), 1)
            if abs(1e6 / a[0] - 1e6 / b[0]) >= WB_MIRED or abs(a[1] - b[1]) >= WB_TINT]


def as_shot_whites(exifs: Sequence[dict[str, Any]]) -> list[tuple[float, float] | None]:
    return [(float(e["as_shot_temperature_k"]), float(e.get("as_shot_tint", 0.0)))
            if e.get("as_shot_temperature_k") else None for e in exifs]


def with_white(params, white: tuple[float, float] | None):
    """A keyframe's edit with its as-shot white written down, so that the frames up to the
    next keyframe move to that one gradually. An edit that sets a white is left alone."""
    wb = params.white_balance
    if white is None or wb.temperature_k is not None:
        return params
    return params.model_copy(update={"white_balance": wb.model_copy(update={
        "temperature_k": float(np.clip(white[0], 2000, 25000)),
        "tint": float(np.clip(white[1], -150, 150))})})


# ---- check ------------------------------------------------------------------------------------

def _ranges(idx: Sequence[int]) -> str:
    out: list[list[int]] = []
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    text = ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in out[:12])
    return text + (f" and {len(out) - 12} more places" if len(out) > 12 else "")


def flicker(path: np.ndarray) -> float:
    """RMS distance (stops) of a brightness curve from its own 5-frame average."""
    return float(np.sqrt(np.mean((path - smooth_curve(path, 5))[1:-1] ** 2))) \
        if len(path) > 2 else 0.0


def exposure_check(before: np.ndarray, after: np.ndarray, burnt_before: np.ndarray,
                   burnt_after: np.ndarray, black_after: np.ndarray,
                   brightest: np.ndarray | None = None) -> dict[str, Any]:
    """Compare a sequence with its render: brightness curves (log2, one value per frame) and
    shares of burnt-out and black pixels; brightest: display value (0..1) of the brightest
    detail of each rendered frame. Frame numbers in `warnings` start at 0."""
    def jump(p):
        return round(float(np.abs(np.diff(p)).max()), 4) if len(p) > 1 else 0.0

    src, out = np.asarray(burnt_before), np.asarray(burnt_after)
    lost = np.flatnonzero(src > BURNT_SHARE)
    new = np.flatnonzero(out > src + 5 * BURNT_SHARE)
    black = np.flatnonzero(np.asarray(black_after) > BLACK_SHARE)
    warnings = []
    if len(lost):
        warnings.append(f"frames {_ranges(lost)}: parts are already burnt out in the file "
                        f"(up to {src.max():.1%} of the frame); no edit can bring them back")
    if len(new):
        warnings.append(f"frames {_ranges(new)}: burnt out by the edit (up to {out.max():.1%} "
                        "of the frame); lower exposure or highlights at the nearest keyframes")
    if len(black):
        warnings.append(f"frames {_ranges(black)}: up to {np.max(black_after):.0%} of the "
                        "frame is black; raise exposure or shadows at the nearest keyframes")
    peak = None if brightest is None else round(float(np.max(brightest)), 3)
    if peak is not None and peak < DARK:
        warnings.append(f"the whole result looks underexposed: nothing is brighter than "
                        f"{peak:.0%} of white; grade a keyframe, or raise its exposure")
    return {"brightest": peak,
            "largest_jump_ev": {"before": jump(before), "after": jump(after)},
            "flicker_ev": {"before": round(flicker(before), 4), "after": round(flicker(after), 4)},
            "burnt_out_max": {"before": round(float(src.max()), 4),
                              "after": round(float(out.max()), 4)},
            "warnings": warnings}
