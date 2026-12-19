"""Deflicker: smooth per-frame brightness so only intentional changes remain."""

from __future__ import annotations

import numpy as np

from lumora.accel.render_context import RenderContext, context


def frame_brightness(frames: list[np.ndarray], mask: np.ndarray | None = None, *,
                     device: str | RenderContext | None = None) -> np.ndarray:
    backend = context(device).backend
    if backend and len(frames) and all(f.dtype == np.float32 for f in frames):
        from lumora.accel.timelapse import brightness

        return np.log2(np.maximum(brightness(frames, mask, backend), 1e-6))
    vals = []
    for f in frames:
        y = f.mean(axis=2)
        vals.append(float(np.median(y[mask > 0.5] if mask is not None else y)))
    return np.log2(np.maximum(np.asarray(vals), 1e-6))


def smooth_curve(values: np.ndarray, window: int = 15) -> np.ndarray:
    """Centered moving average with edge padding (robust enough for phase 2)."""
    window = max(1, min(window, len(values)) | 1)
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def deflicker_gains(frames: list[np.ndarray], window: int = 15,
                    mask: np.ndarray | None = None, *,
                    device: str | RenderContext | None = None) -> np.ndarray:
    """Per-frame exposure correction in stops."""
    b = frame_brightness(frames, mask, device=device)
    return smooth_curve(b, window) - b


def apply_gains(frames: list[np.ndarray], gains_ev: np.ndarray) -> list[np.ndarray]:
    return [(f * 2.0 ** g).astype(np.float32) for f, g in zip(frames, gains_ev, strict=True)]
