"""Layer-style compositing for local adjustments and the gradient map (issue #157).

`blend(base, src, mode)` returns what a Photoshop-style layer `src` in `mode` over `base`
looks like at full opacity; the caller mixes it in by mask and opacity. luminosity and
color work in linear light (they swap luminance and chromaticity, so a luminosity curve
never shifts hue or saturation); the contrast modes use the standard (W3C compositing)
formulas on display-encoded values, as retouchers know them.
"""

from __future__ import annotations

import numpy as np

from lumora.core.color import luminance, srgb_to_work
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.core.params import GradientMapParams
from lumora.single.filters import box, coord_noise, gaussian, image_scale

_EPS = 1e-6


def blend(base: np.ndarray, src: np.ndarray, mode: str) -> np.ndarray:
    if mode == "normal":
        return src
    if mode in ("luminosity", "color"):
        yb = luminance(base)[..., None]
        ys = luminance(src)[..., None]
        if mode == "luminosity":
            out = np.where(yb > _EPS, base * (ys / np.maximum(yb, _EPS)), src)
        else:
            out = np.where(ys > _EPS, src * (yb / np.maximum(ys, _EPS)), base)
        return out.astype(np.float32, copy=False)
    b = linear_to_srgb(np.clip(base, 0, 1))
    s = linear_to_srgb(np.clip(src, 0, 1))
    if mode == "multiply":
        r = b * s
    elif mode == "screen":
        r = b + s - b * s
    elif mode == "overlay":
        r = np.where(b <= 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s))
    elif mode == "soft_light":
        d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
        r = np.where(s <= 0.5, b - (1 - 2 * s) * b * (1 - b), b + (2 * s - 1) * (d - b))
    else:
        raise ValueError(f"unknown blend mode {mode!r}")
    excess = np.maximum(base - 1.0, 0)  # keep HDR headroom of the base
    return (srgb_to_linear(np.clip(r, 0, 1)) + excess).astype(np.float32, copy=False)


def band_sigma(radius: float, img: np.ndarray) -> float:
    return max(0.7, radius * image_scale(img))


def band_halo(radius: float, diag: float) -> float:
    s = max(0.7, radius * diag)
    return 3 * s + 2 * (s // 4) + 2


def band_limit(base: np.ndarray, adjusted: np.ndarray, band: str, radius: float) -> np.ndarray:
    """Keep only the low- or high-frequency part of the change `adjusted - base`."""
    if band == "all":
        return adjusted
    d = adjusted - base
    low = gaussian(d, band_sigma(radius, base))
    return base + (low if band == "low" else d - low)


REGRAIN_HALO = 14
_GRAIN_SIGMA = 1.0
_GRAIN_BOX = 4


def regrain(base: np.ndarray, adjusted: np.ndarray, amount: float, salt: int) -> np.ndarray:
    """Add back, as luminance grain, the fine detail energy the adjustment removed."""
    if amount <= 0:
        return adjusted
    yb, ya = luminance(base), luminance(adjusted)
    hb = yb - gaussian(yb, _GRAIN_SIGMA)
    ha = ya - gaussian(ya, _GRAIN_SIGMA)
    lost = np.sqrt(np.maximum(box(hb * hb, _GRAIN_BOX) - box(ha * ha, _GRAIN_BOX), 0))
    n = coord_noise(*ya.shape, seed=7919, salt=salt)
    gain = 1.0 + amount * 1.15 * lost * n / np.maximum(ya, 1e-4)
    return (adjusted * np.maximum(gain, 0)[..., None]).astype(np.float32, copy=False)


def apply_gradient_map(img: np.ndarray, p: GradientMapParams) -> np.ndarray:
    if p.is_identity():
        return img
    stops = sorted(p.stops)
    pos = np.array([s[0] for s in stops], np.float32)
    cols = srgb_to_work(srgb_to_linear(np.array([s[1] for s in stops], np.float32)[None]))[0]
    t = linear_to_srgb(np.clip(luminance(img), 0, 1))
    src = np.stack([np.interp(t, pos, cols[:, c]) for c in range(3)], axis=-1)
    out = blend(img, src.astype(np.float32), p.blend)
    return (img + (out - img) * np.float32(p.opacity)).astype(np.float32, copy=False)
