"""Holy-grail (day-to-night) ramps.

Cameras change shutter/ISO/aperture in steps during sunset; each step is a sudden jump.
We compute each frame's EV from EXIF, find the jumps, and produce a per-frame exposure
compensation that removes the steps while keeping the overall scene brightness trend.
"""

from __future__ import annotations

import numpy as np

from lumora.timelapse.deflicker import smooth_curve


def detect_steps(ev: np.ndarray, threshold: float = 0.2) -> list[int]:
    """Indices i where ev[i] - ev[i-1] jumps by >= threshold stops."""
    d = np.diff(ev)
    return [i + 1 for i in np.flatnonzero(np.abs(d) >= threshold)]


def ramp_compensation(ev: np.ndarray, scene_brightness_log2: np.ndarray,
                      window: int = 31) -> np.ndarray:
    """Exposure correction (stops) per frame.

    ev: capture EV100 per frame (higher = less light captured).
    scene_brightness_log2: measured log2 brightness of each frame.
    The smoothed brightness becomes the target; each frame is pushed onto it.
    """
    target = smooth_curve(scene_brightness_log2, window)
    return target - scene_brightness_log2


def exposure_gains(brightness_log2: np.ndarray, ev: np.ndarray | None = None,
                   window: int = 15, keep: float = 1.0,
                   highlights_log2: np.ndarray | None = None) -> np.ndarray:
    """Per-frame exposure correction (stops) for deflicker and day-to-night ramps.

    brightness_log2: measured log2 brightness of each frame (deflicker.frame_brightness).
    ev: capture EV per frame from EXIF (higher = less light captured), or None.
    The scene's own brightness is brightness + ev (camera steps cancel out); it is
    smoothed and `keep` (0..1) of its change is kept: 0 = constant brightness through the
    sequence, 1 = follow the real dusk/dawn. Without ev and keep=1 this is a deflicker.
    highlights_log2: brightest detail of each frame; given, the correction is limited
    (lumora.timelapse.exposure.limit_target).
    """
    b = np.asarray(brightness_log2, np.float64)
    scene = b if ev is None else b + (np.asarray(ev, np.float64) - float(ev[0]))
    smooth = smooth_curve(scene, window)
    target = float(np.mean(b)) + keep * (smooth - float(np.mean(smooth)))
    if highlights_log2 is not None:
        from lumora.timelapse.exposure import limit_target

        target = limit_target(target, b, highlights_log2, window)
    return target - b
