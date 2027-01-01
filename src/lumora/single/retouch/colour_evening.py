"""Even the skin's colour (issue #156).

Inside the "skin" mask, the low-frequency chromaticity (log R/G, log B/G) is pulled toward
the surrounding skin colour (a whole-image field, so tiles agree); luminance, and with it
texture, is kept.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.single.filters import (
    _REGION,
    AnalysisDone,
    gaussian,
    image_scale,
    sample_resized,
)
from lumora.single.retouch.step import RetouchStep

FIELD_SIDE = 256
LOW_FRACTION = 0.003  # of the diagonal: blotches are larger, pores smaller
WIDE_FRACTION = 0.05
ROBUST_TAU = 0.08  # log-ratio units (~8 % channel ratio)
LEVEL_LOG2 = 0.7  # light levels this far apart (log2) keep their own skin colour
LEVEL_SPAN = 20.0


def _chroma(img: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(img, np.float32), 1e-5)
    return np.stack([np.log(x[..., 0] / x[..., 1]), np.log(x[..., 2] / x[..., 1])], axis=-1)


def _nblur(c: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    num = gaussian(c * m[..., None], sigma)
    den = gaussian(m, sigma)[..., None]
    return num / np.maximum(den, 1e-4)


def even_halo(diag: float) -> float:
    s = max(1.0, LOW_FRACTION * diag)
    return 3 * s + 2 * (s // 4) + 2


def _wide_field(c: np.ndarray, skin: np.ndarray, level: np.ndarray) -> dict[int, np.ndarray]:
    """The skin's own colour around each place, one low-resolution field per light level
    (`level`: log2 luminance / LEVEL_LOG2, hat weights), so sunlit and shaded skin each
    keep their own colour (sunlight is warmer than the sky's light)."""

    h, w = skin.shape
    s = min(1.0, FIELD_SIDE / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    cs = cv2.resize(np.ascontiguousarray(c), size, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(np.ascontiguousarray(skin), size, interpolation=cv2.INTER_AREA)
    ts = cv2.resize(np.ascontiguousarray(level), size, interpolation=cv2.INTER_AREA)
    sigma = WIDE_FRACTION * float(np.hypot(*size))

    def mean(wt):
        num = cv2.GaussianBlur(cs * wt[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(wt, (0, 0), sigma)[..., None]
        return num / np.maximum(den, 1e-4), den

    def robust(wt):
        mu, den = mean(wt)
        for _ in range(3):  # robust: blotches should not pull the target toward themselves
            d2 = ((cs - mu) ** 2).sum(axis=-1)
            mu, den = mean(wt * np.exp(-d2 / (2 * ROBUST_TAU ** 2)))
        return mu, den

    every, _ = robust(ms)
    fields = {}
    on = ms > 0
    if not on.any():
        return {k: every.astype(np.float32) for k in range(-1, 1)}
    for k in range(int(np.floor(ts[on].min())) - 1, int(np.ceil(ts[on].max())) + 2):
        wk = np.maximum(0, 1 - np.abs(ts - k)).astype(np.float32)
        mu, den = robust(ms * wk)
        trust = np.clip(den / 0.02, 0, 1)  # little skin at this level nearby: all levels
        fields[k] = (mu * trust + every * (1 - trust)).astype(np.float32)
    return fields


def _light_level(img: np.ndarray, sigma: float) -> np.ndarray:
    y = np.log2(np.maximum(luminance(img), 1e-6)).astype(np.float32)
    return np.clip(gaussian(y, sigma), -LEVEL_SPAN, LEVEL_SPAN) / LEVEL_LOG2


def even_skin_colour(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                     amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    if not masks or "skin" not in masks:
        warnings.warn("skin_color_evening skipped: no 'skin' mask", stacklevel=3)
        return img
    h, w = img.shape[:2]
    skin = np.clip(sample_resized(np.asarray(masks["skin"], np.float32), h, w), 0, 1)
    c = _chroma(img)
    low_sigma = max(1.0, LOW_FRACTION * image_scale(img))
    level = _light_level(img, low_sigma)
    reg = _REGION.get()
    fields = reg.fields.get("skin_even") if reg is not None else None
    if fields is None:
        fields = _wide_field(c, skin, level)
        if reg is not None and reg.analysis:
            reg.fields["skin_even"] = fields
            if reg.wanted <= reg.fields.keys():
                raise AnalysisDone
    ks = sorted(fields)
    t = np.clip(level, ks[0], ks[-1])
    wide = np.zeros((h, w, 2), np.float32)
    for k in ks:
        wk = np.maximum(0, 1 - np.abs(t - k))
        if not wk.any():
            continue
        f = fields[k]
        wide += wk[..., None] * np.stack([sample_resized(f[..., j], h, w) for j in range(2)],
                                         axis=-1)
    low = _nblur(c, skin, low_sigma)
    d = -amount * (low - wide) * skin[..., None]
    out = np.asarray(img, np.float32).copy()
    out[..., 0] *= np.exp(d[..., 0])
    out[..., 2] *= np.exp(d[..., 1])
    y0, y1 = luminance(img), luminance(out)
    out *= (y0 / np.maximum(y1, 1e-6))[..., None]
    return out.astype(np.float32, copy=False)


STEP = RetouchStep(
    strengths=("skin_color_evening",), needs=("skin",),
    apply=lambda img, masks, r: even_skin_colour(img, masks, r.skin_color_evening),
    halo=lambda r, masks, h, w: even_halo(float(np.hypot(h, w))),
    field="skin_even")
