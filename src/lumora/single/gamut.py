"""Soft gamut compression for saturation (issue #63).

Saturation scales a pixel's chroma around its luminance. Pushed hard, channels leave the
displayable range: at export the low side is desaturated (keeps hue) but the high side
clips, and when R and B clip at different points a deep red turns magenta. Here the chroma
scale rolls off smoothly as the colour approaches the sRGB boundary (the export gamut)
instead, so hue stays put and nothing clips. Below the knee nothing changes.
"""

from __future__ import annotations

import numpy as np

from lumora.core.color import WORK_TO_SRGB

KNEE = 0.8  # share of the way to the gamut boundary where the roll-off starts
CEILING = 0.97  # the roll-off approaches this share and never reaches the boundary itself


def soft_knee(r: np.ndarray, knee: np.ndarray | float, ceiling: float = 1.0) -> np.ndarray:
    """Identity up to `knee`, then a tanh roll-off that approaches `ceiling` and never
    reaches it. Monotonic, continuous with slope 1 at the knee (knee < ceiling)."""
    knee = np.asarray(knee, np.float32)
    span = np.maximum(ceiling - knee, 1e-6)
    return np.where(r <= knee, r, knee + span * np.tanh((r - knee) / span)).astype(
        np.float32, copy=False)


def chroma_position(y: np.ndarray, chroma: np.ndarray) -> np.ndarray:
    """How far each pixel's chroma reaches towards the sRGB boundary (1 = on it, > 1 out
    of gamut) at constant luminance, with the upper bound at max(1, the pixel's own peak),
    so existing HDR headroom is kept. y: H x W x 1; chroma: H x W x 3 (working space)."""
    m = np.asarray(WORK_TO_SRGB, np.float32)
    d = chroma @ m.T
    ys = y[..., 0]
    peak = np.maximum(1.0, (ys[..., None] + d).max(axis=-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where(d < 0, -d / np.maximum(ys, 1e-12)[..., None], 0.0)
        hi = np.where(d > 0, d / np.maximum(peak - ys, 1e-12)[..., None], 0.0)
    return np.maximum(lo, hi).max(axis=-1).astype(np.float32)


def scale_chroma(y: np.ndarray, chroma: np.ndarray, k: np.ndarray | float,
                 knee: float = KNEE) -> np.ndarray:
    """y + chroma * k with soft gamut compression of the part that increases chroma.

    A pixel already past the knee keeps its own position as the knee, so a small saturation
    step never desaturates it; a pixel already out of gamut gets no more chroma."""
    k = np.broadcast_to(np.asarray(k, np.float32), y.shape)[..., 0]
    r0 = chroma_position(y, chroma)
    r = k * r0
    top = np.maximum(np.float32(CEILING), r0)  # never pull a colour in that is already out
    kp = np.minimum(np.maximum(np.float32(knee), r0), top - 1e-3)
    with np.errstate(divide="ignore", invalid="ignore"):
        soft = np.where(r0 > 0, np.maximum(soft_knee(r, kp, top), r0)
                        / np.maximum(r0, 1e-12), k)
    scale = np.where(k <= 1.0, k, np.where(r0 >= CEILING, 1.0, soft))
    return (y + chroma * scale[..., None]).astype(np.float32, copy=False)


def color_metrics(display: np.ndarray) -> dict[str, object]:
    """Colour clipping on an sRGB display image in [0, 1] (`to_display` output).

    clip_pct: per channel, % of pixels at full scale while the pixel is clearly coloured
    (its lowest channel below 0.9), i.e. a clipped colour rather than a white highlight.
    oversat_pct: % of visible pixels (value > 0.1) at the edge of the gamut (HSV saturation
    >= 0.98)."""
    d = np.asarray(display, np.float32)
    lo = d.min(axis=-1)
    hi = d.max(axis=-1)
    coloured = lo < 0.9
    clip = [round(100.0 * float(np.mean((d[..., c] >= 0.999) & coloured)), 3)
            for c in range(3)]
    sat = (hi - lo) / np.maximum(hi, 1e-6)
    oversat = round(100.0 * float(np.mean((sat >= 0.98) & (hi > 0.1))), 3)
    return {"clip_pct": clip, "oversat_pct": oversat}
