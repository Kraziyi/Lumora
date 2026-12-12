"""Light-pollution / gradient removal for sky regions.

Uses a smooth polynomial background fit on a coarse grid of sky samples (no AI model, so no
licence issues). GraXpert's AI models are CC BY-NC-SA: personal use only, not for shipping.
"""

from __future__ import annotations

import numpy as np


def fit_background(img: np.ndarray, mask: np.ndarray | None = None, degree: int = 2,
                   grid: int = 24) -> np.ndarray:
    h, w, _ = img.shape
    ys = np.linspace(0, h - 1, grid).astype(int)
    xs = np.linspace(0, w - 1, grid).astype(int)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    yy, xx = yy.ravel(), xx.ravel()
    if mask is not None:
        keep = mask[yy, xx] > 0.5
        yy, xx = yy[keep], xx[keep]
    u, v = xx / w, yy / h
    terms = [u**i * v**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    A = np.stack(terms, axis=1)
    U, V = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    full = np.stack([U**i * V**j for i in range(degree + 1) for j in range(degree + 1 - i)], -1)
    bg = np.empty_like(img)
    for c in range(3):
        samples = img[yy, xx, c]
        lo = np.percentile(samples, 50)
        sel = samples <= lo * 1.5 + 1e-6  # reject stars / bright objects
        coef, *_ = np.linalg.lstsq(A[sel], samples[sel], rcond=None)
        bg[..., c] = full @ coef
    return bg.astype(np.float32)


def remove_gradient(img: np.ndarray, mask: np.ndarray | None = None, **kw) -> np.ndarray:
    bg = fit_background(img, mask, **kw)
    pedestal = np.median(bg, axis=(0, 1), keepdims=True)
    return np.maximum(img - bg + pedestal, 0).astype(np.float32)
