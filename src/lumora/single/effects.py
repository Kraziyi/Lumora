"""Finishing effects applied after cropping: post-crop vignette and grain."""

from __future__ import annotations

import numpy as np

from lumora.core.color import luminance
from lumora.core.params import EffectsParams
from lumora.single.filters import gaussian, smoothstep


def vignette_falloff(h: int, w: int, p: EffectsParams) -> np.ndarray:
    """0 in the untouched centre, rising towards 1 at the corners."""
    v, u = np.mgrid[0:h, 0:w].astype(np.float32, copy=False)
    u = (u / max(w - 1, 1)) * 2 - 1
    v = (v / max(h - 1, 1)) * 2 - 1
    if p.vignette_roundness > 0:  # towards a circle
        v = v * (1 + p.vignette_roundness * (h / w - 1))
        power = 2.0
    else:  # towards a rounded rectangle
        power = 2.0 + 4.0 * -p.vignette_roundness
    dist = (np.abs(u) ** power + np.abs(v) ** power) ** (1.0 / power)
    start = 0.2 + 0.9 * p.vignette_midpoint
    end = start + 0.15 + 0.85 * p.vignette_feather
    return smoothstep(dist, start, end).astype(np.float32, copy=False)


def apply_effects(img: np.ndarray, p: EffectsParams, seed: int = 0) -> np.ndarray:
    out = img
    if p.vignette:
        f = vignette_falloff(*img.shape[:2], p)[..., None] * abs(p.vignette)
        out = out * (1 - f) if p.vignette < 0 else out * (1 - f) + f
    if p.grain:
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(out.shape[:2]).astype(np.float32, copy=False)
        noise = gaussian(noise, 0.5 * (p.grain_size - 0.5)) if p.grain_size > 0.5 else noise
        noise /= max(float(noise.std()), 1e-6)
        y = np.clip(luminance(out), 0, 1)
        amp = p.grain * 0.05 * np.sqrt(y) * (1.2 - y)  # strongest in the midtones
        out = out * (1 + amp / np.maximum(y, 1e-3) * noise)[..., None]
    return np.maximum(out, 0).astype(np.float32, copy=False)
