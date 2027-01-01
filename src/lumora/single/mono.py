"""The black-and-white mixer (issue #155): grey = working-space luminance times
2**(per-hue weight x saturation)."""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb
from lumora.core.params import HSL_BANDS, MonoParams


def apply_mono(img: np.ndarray, p: MonoParams) -> np.ndarray:
    if not p.enabled:
        return img
    from lumora.single.color import _band_weights

    y = luminance(img)
    weights = {b: getattr(p, b) for b in HSL_BANDS if getattr(p, b)}
    if weights:
        peak = np.maximum(img.max(axis=2, keepdims=True), 1.0)
        disp = linear_to_srgb(np.clip(img / peak, 0, 1)).astype(np.float32)
        hsv = cv2.cvtColor(disp, cv2.COLOR_RGB2HSV)
        bw = _band_weights(hsv[..., 0], set(weights))
        ev = sum(bw[b] * np.float32(v) for b, v in weights.items()) * hsv[..., 1]
        y = y * np.exp2(ev)
    return np.repeat(y[..., None], 3, axis=2).astype(np.float32, copy=False)
