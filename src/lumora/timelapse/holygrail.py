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
