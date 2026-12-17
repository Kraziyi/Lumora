"""Cleanup outside the skin (issue #159): backdrop evening and sclera redness.

- backdrop: a quadratic surface per channel is fitted (weighted least squares) to the
  backdrop mask on the whole image (the render's analysis pass, so tiles agree); inside the
  mask the image's low-pass (Gaussian at `detail_radius` of the diagonal) is replaced by
  that surface, so wrinkles, scuffs and uneven light go and the grain stays.
- sclera: bright, not too colourful pixels inside the "eyes" mask move toward a neutral of
  the same luminance; the iris (dark) is left alone, catchlights are already neutral.
"""

from __future__ import annotations

import warnings

import numpy as np

from lumora.core.color import luminance, rgb_to_lab
from lumora.core.params import BackdropParams
from lumora.masks.render import rasterize
from lumora.single.filters import (
    _REGION,
    AnalysisDone,
    current_region,
    gaussian,
    image_scale,
    pixel_grid,
    sample_resized,
    smoothstep,
)

SCLERA_MAX = 0.85


def _basis(h: int, w: int) -> np.ndarray:
    xx, yy = pixel_grid(h, w)
    r = current_region(h, w)
    x, y = (xx + 0.5) / r.full_w, (yy + 0.5) / r.full_h
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)


def backdrop_halo(p: BackdropParams, diag: float) -> float:
    return 0.0 if p.amount <= 0 else 4 * max(0.7, p.detail_radius * diag) + 2


def even_backdrop(img: np.ndarray, p: BackdropParams,
                  masks: dict[str, np.ndarray] | None) -> np.ndarray:
    if p.amount <= 0 or p.mask is None:
        return img
    h, w = img.shape[:2]
    try:
        m = rasterize(p.mask, img, masks)
    except KeyError as e:
        warnings.warn(f"backdrop skipped: {e}", stacklevel=3)
        return img
    basis = _basis(h, w)
    reg = _REGION.get()
    coef = reg.fields.get("backdrop") if reg is not None else None
    if coef is None:
        sel = m > 0.5
        if sel.sum() < 12:
            return img
        a = basis[sel] * m[sel][:, None]
        b = img[sel] * m[sel][:, None]
        coef = np.linalg.lstsq(a.astype(np.float64), b.astype(np.float64), rcond=None)[0]
        if reg is not None and reg.analysis:
            reg.fields["backdrop"] = coef
            if reg.wanted <= reg.fields.keys():
                raise AnalysisDone
    fit = (basis @ coef.astype(np.float32)).astype(np.float32)
    low = gaussian(img, max(0.7, p.detail_radius * image_scale(img)))
    return (img + (p.amount * m)[..., None] * (fit - low)).astype(np.float32, copy=False)


def whiten_sclera(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                  amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    if not masks or "eyes" not in masks:
        warnings.warn("sclera_whitening skipped: no 'eyes' mask", stacklevel=3)
        return img
    h, w = img.shape[:2]
    eyes = np.clip(sample_resized(np.asarray(masks["eyes"], np.float32), h, w), 0, 1)
    lab = rgb_to_lab(img)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    wgt = eyes * smoothstep(lab[..., 0], 50.0, 65.0) * (1.0 - smoothstep(chroma, 30.0, 45.0))
    y = luminance(img)[..., None]
    k = (SCLERA_MAX * amount * wgt)[..., None]
    return (img + k * (y - img)).astype(np.float32, copy=False)
