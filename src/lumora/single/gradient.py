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


def _poly_terms(u: np.ndarray, v: np.ndarray, degree: int) -> np.ndarray:
    return np.stack([u**i * v**j for i in range(degree + 1) for j in range(degree + 1 - i)],
                    axis=-1)


def fit_sky_background(img: np.ndarray, mask: np.ndarray | None = None, degree: int = 2,
                       grid: int = 16, iters: int = 10, kappa: float = 1.0) -> np.ndarray:
    """Smooth background (light pollution, airglow, vignetting) under a night sky.

    Robust to stars and to large faint structure such as the Milky Way: the image is split
    into grid x grid cells, each cell's median is a sample, and cells brighter than the fit
    by more than kappa x MAD are rejected iteratively before the final per-channel fit.
    Large structure covering much of the frame can still lift a high-degree fit; degree 1-2
    is the safe range (the AI picks it per image).
    """
    import cv2

    from lumora.core.color import luminance

    h, w, _ = img.shape
    small = cv2.resize(img, (grid, grid), interpolation=cv2.INTER_AREA)  # cell means
    # medians are more robust to stars than means: compute them per cell
    med = np.empty((grid, grid, 3), np.float32)
    frac = np.ones((grid, grid), np.float32)
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    for i in range(grid):
        for j in range(grid):
            cell = img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(-1, 3)
            if mask is not None:
                m = mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(-1) > 0.5
                frac[i, j] = m.mean()
                cell = cell[m] if m.any() else cell
            med[i, j] = np.median(cell, axis=0) if cell.size else small[i, j]
    cy = (ys[:-1] + ys[1:]) / 2 / h
    cx = (xs[:-1] + xs[1:]) / 2 / w
    V, U = np.meshgrid(cy, cx, indexing="ij")
    A = _poly_terms(U.ravel(), V.ravel(), degree)
    lum = luminance(med).ravel()
    usable = frac.ravel() > 0.5
    keep = usable.copy()
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[keep], lum[keep], rcond=None)
        r = lum - A @ coef
        mad = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        new = usable & (r < kappa * mad) & (r > -4 * kappa * mad)
        if new.sum() < A.shape[1] + 2 or (new == keep).all():
            break
        keep = new
    Vf, Uf = np.meshgrid(np.arange(h) / h, np.arange(w) / w, indexing="ij")
    full = _poly_terms(Uf, Vf, degree)
    bg = np.empty_like(img, dtype=np.float32)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], med[..., c].ravel()[keep], rcond=None)
        bg[..., c] = full @ coef
    return bg


def remove_sky_gradient(img: np.ndarray, mask: np.ndarray | None = None, strength: float = 1.0,
                        **kw) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the fitted sky background, keeping its median level as a neutral pedestal.
    Returns (result, background). With a sky mask only the sky is corrected."""
    bg = fit_sky_background(img, mask, **kw)
    sel = (mask > 0.5) if mask is not None else np.ones(img.shape[:2], bool)
    pedestal = np.median(bg[sel], axis=0)
    corr = (bg - pedestal) * strength
    if mask is not None:
        corr = corr * mask[..., None]
    return np.maximum(img - corr, 0).astype(np.float32), bg


def gradient_strength(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Spread of the fitted background luminance, as % of its median (0 = flat sky)."""
    from lumora.core.color import luminance

    y = luminance(fit_sky_background(img, mask, degree=1))  # robust to large structure
    sel = (mask > 0.5) if mask is not None else np.ones(y.shape, bool)
    lo, hi, mid = np.percentile(y[sel], [2, 98, 50])
    return float((hi - lo) / max(mid, 1e-9) * 100)
