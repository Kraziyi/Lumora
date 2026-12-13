"""Finishing effects applied after cropping: post-crop vignette and grain."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from lumora.core.color import luminance
from lumora.core.params import EffectsParams
from lumora.single.filters import (
    coord_noise,
    current_region,
    gaussian,
    pixel_grid,
    region,
    smoothstep,
)


def grain_halo(p: EffectsParams) -> int:
    """Pixels of context the grain blur needs around a tile."""
    sigma = 0.5 * (p.grain_size - 0.5) if p.grain and p.grain_size > 0.5 else 0.0
    return int(np.ceil(3 * sigma + 2 * (sigma // 4))) + 2 if sigma else 0


@lru_cache(maxsize=32)
def _grain_std(sigma: float) -> float:
    """Standard deviation of blurred coordinate noise (a constant, so tiles agree)."""
    with region(None):
        n = coord_noise(512, 512, seed=12345)
    return max(float(gaussian(n, sigma).std()), 1e-6) if sigma else float(n.std())


def grain_noise(h: int, w: int, p: EffectsParams, seed: int) -> np.ndarray:
    """Unit-variance grain for this h x w part of the image (blurred by grain_size)."""
    sigma = 0.5 * (p.grain_size - 0.5) if p.grain_size > 0.5 else 0.0
    pad = grain_halo(p)
    reg = current_region(h, w)
    y0, x0 = max(0, reg.y0 - pad), max(0, reg.x0 - pad)
    y1, x1 = min(reg.full_h, reg.y0 + h + pad), min(reg.full_w, reg.x0 + w + pad)
    from lumora.single.filters import Region

    with region(Region(reg.full_h, reg.full_w, y0, x0)):
        n = coord_noise(y1 - y0, x1 - x0, seed, salt=1)
        if sigma:
            n = gaussian(n, sigma)
    n = n[reg.y0 - y0:reg.y0 - y0 + h, reg.x0 - x0:reg.x0 - x0 + w]
    return n / np.float32(_grain_std(sigma))


def vignette_falloff(h: int, w: int, p: EffectsParams) -> np.ndarray:
    """0 in the untouched centre, rising towards 1 at the corners."""
    u, v = pixel_grid(h, w)
    reg = current_region(h, w)
    h, w = reg.full_h, reg.full_w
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
        noise = grain_noise(*out.shape[:2], p, seed)
        y = np.clip(luminance(out), 0, 1)
        amp = p.grain * 0.05 * np.sqrt(y) * (1.2 - y)  # strongest in the midtones
        out = out * (1 + amp / np.maximum(y, 1e-3) * noise)[..., None]
    return np.maximum(out, 0).astype(np.float32, copy=False)
