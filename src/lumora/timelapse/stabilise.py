"""Timelapse stabilisation: remove camera jitter (wind, tripod creep) while keeping slow,
intentional motion. Per-frame shifts come from phase correlation between consecutive
frames; the cumulative path is smoothed and each frame is moved onto the smooth path."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from lumora.accel.render_context import RenderContext, context
from lumora.core.color import luminance
from lumora.timelapse.deflicker import smooth_curve


def _gray(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    y = luminance(img).astype(np.float32)
    h, w = y.shape
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        y = cv2.resize(y, (max(1, round(w * s)), max(1, round(h * s))),
                       interpolation=cv2.INTER_AREA)
    y = np.log1p(np.clip(y, 0, None) / max(float(np.median(y)), 1e-6))  # exposure-invariant
    return y, s


def estimate_shifts(frames: Sequence[np.ndarray], max_side: int = 800) -> np.ndarray:
    """Position of each frame's content relative to frame 0, in pixels (N x 2: x, y)."""
    prev, s = _gray(frames[0], max_side)
    win = cv2.createHanningWindow((prev.shape[1], prev.shape[0]), cv2.CV_32F)
    path = [np.zeros(2)]
    for f in frames[1:]:
        cur, _ = _gray(f, max_side)
        (dx, dy), _ = cv2.phaseCorrelate(prev, cur, win)
        path.append(path[-1] + np.array([dx, dy]) / s)
        prev = cur
    return np.array(path)


def jitter(path: np.ndarray, window: int = 9) -> float:
    """RMS distance (px) between the camera path and its smoothed version."""
    if len(path) < 3:
        return 0.0
    smooth = np.stack([smooth_curve(path[:, k], window) for k in range(2)], 1)
    return float(np.sqrt(np.mean(np.sum((path - smooth) ** 2, axis=1))))


def corrections(path: np.ndarray, window: int = 31) -> np.ndarray:
    """Shift (x, y) to apply to each frame to put it on the smoothed path."""
    smooth = np.stack([smooth_curve(path[:, k], window) for k in range(2)], 1)
    return smooth - path


def shift_frame(img: np.ndarray, dxy, *,
                device: str | RenderContext | None = None) -> np.ndarray:
    ctx = context(device)
    # Upload plus download took longer than OpenCV at both preview and 24 MP.
    if ctx.backend and not ctx.auto and img.dtype == np.float32:
        from lumora.accel.timelapse import shift

        return shift(img, dxy, ctx.backend)
    return shift_cpu(img, dxy)


def shift_cpu(img, dxy):
    h, w = img.shape[:2]
    m = np.float32([[1, 0, dxy[0]], [0, 1, dxy[1]]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def stabilise(frames: Sequence[np.ndarray], window: int = 31, *,
              device: str | RenderContext | None = None) -> list[np.ndarray]:
    ctx = context(device)
    corr = corrections(estimate_shifts(frames), window)
    return [shift_frame(f, c, device=ctx) for f, c in zip(frames, corr, strict=True)]
