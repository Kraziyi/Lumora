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
                       grid: int = 16, iters: int = 10, kappa: float = 1.0, *,
                       device: str | None = None) -> np.ndarray:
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
    from lumora.accel.sky import attempt, polynomial

    coefficients = np.stack([np.linalg.lstsq(A[keep], med[..., c].ravel()[keep], rcond=None)[0]
                             for c in range(3)], axis=1)
    result = attempt(device, polynomial, h, w, degree, coefficients)
    if result is not None:
        return result
    Vf, Uf = np.meshgrid(np.arange(h) / h, np.arange(w) / w, indexing="ij")
    full = _poly_terms(Uf, Vf, degree)
    bg = np.empty_like(img, dtype=np.float32)
    for c in range(3):
        bg[..., c] = full @ coefficients[:, c].copy()
    return bg


def _feather_weight(img: np.ndarray, sky_bg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """H x W x 1 weight of a sky correction: 1 in the sky, 0 outside the mask, and in the
    feather the mask times the share of sky in the pixel, (pixel - foreground level) /
    (sky background - foreground level). Glow seen through leaf edges is corrected; solid
    foreground keeps its level, so there is no dark outline or bright rim."""
    from lumora.core.color import luminance

    y = luminance(img)
    fg = mask <= 0
    g = float(np.median(y[fg])) if fg.any() else 0.0
    share = np.clip((y - g) / np.maximum(luminance(sky_bg) - g, 1e-7), 0, 1)
    return np.where(mask >= 1, 1.0, mask * share).astype(np.float32)[..., None]


def remove_sky_gradient(img: np.ndarray, mask: np.ndarray | None = None, strength: float = 1.0,
                        **kw) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the fitted sky background, keeping its median level as a neutral pedestal.
    Returns (result, background).

    With a sky mask only the sky is corrected: pixels where the mask is 0 come back
    bit-exact, and in the feather (0 < mask < 1) the correction is scaled by how bright the
    pixel is against the sky background, so dark foreground at the horizon gets no dark
    outline or bright rim."""
    bg = fit_sky_background(img, mask, **kw)
    sel = (mask > 0.5) if mask is not None else np.ones(img.shape[:2], bool)
    pedestal = np.median(bg[sel], axis=0)
    corr = (bg - pedestal) * strength
    if mask is None:
        return np.maximum(img - corr, 0).astype(np.float32), bg
    weight = _feather_weight(img, bg, mask)
    out = np.where(mask[..., None] > 0, np.maximum(img - corr * weight, 0), img)
    return out.astype(np.float32), bg


def gradient_strength(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Spread of the fitted background luminance, as % of its median (0 = flat sky)."""
    from lumora.core.color import luminance

    y = luminance(fit_sky_background(img, mask, degree=1))  # robust to large structure
    sel = (mask > 0.5) if mask is not None else np.ones(y.shape, bool)
    lo, hi, mid = np.percentile(y[sel], [2, 98, 50])
    return float((hi - lo) / max(mid, 1e-9) * 100)


# ---- local light-pollution dome near the horizon (issue #77) ---------------------------------
# Method from the owner's Geminids 2026-12-13 processing (v7). A global polynomial cannot
# follow a dome that rises from one part of the horizon; this models the glow locally and
# removes a share of its excess over the natural sky at the same height above the tree line.
# Sizes are fractions of the image so the result does not depend on resolution.

_PROXY_SIDE = 750  # starless proxy size (v7: 1/8 of a ~6000 px frame)


def _sky_binary(mask: np.ndarray) -> np.ndarray:
    return mask > 0.5


def _tree_line(sky: np.ndarray) -> np.ndarray:
    """Per column, the row where the sky ends (first non-sky row from the top), smoothed:
    a running median ignores poles and obelisks, a Gaussian removes steps (taller trees)."""
    import cv2

    h, w = sky.shape
    ground = ~sky
    first = np.where(ground.any(axis=0), ground.argmax(axis=0), h).astype(np.float32)
    win = max(3, int(round(w * 41 / _PROXY_SIDE)) | 1)
    pad = np.pad(first, win // 2, mode="edge")
    med = np.lib.stride_tricks.sliding_window_view(pad, win).astype(np.float32)
    med = np.median(med, axis=1).astype(np.float32)
    sigma = max(1.0, w * 15 / _PROXY_SIDE)
    return cv2.GaussianBlur(med[None, :], (0, 0), sigmaX=sigma, sigmaY=0,
                            borderType=cv2.BORDER_REPLICATE)[0]


def _glow_model(img: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Starless proxy, dome model, natural sky T(d) and the excess, at proxy scale."""
    import cv2

    h, w = img.shape[:2]
    sc = min(1.0, _PROXY_SIDE / max(h, w))
    size = (max(8, round(w * sc)), max(8, round(h * sc)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    msk = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    k = np.ones((5, 5), np.uint8)
    proxy = np.dstack([cv2.medianBlur(cv2.morphologyEx(small[..., c], cv2.MORPH_OPEN, k), 5)
                       for c in range(3)])
    sw, sh = size
    strict = (msk > 0.99).astype(np.float32)
    sx, sy = max(1.0, sw * 20 / _PROXY_SIDE), max(0.5, sw * 3 / _PROXY_SIDE)

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), sigmaX=sx, sigmaY=sy,
                                borderType=cv2.BORDER_REPLICATE)

    norm = blur(strict)
    model = blur(proxy * strict[..., None]) / np.maximum(norm, 1e-6)[..., None]
    valid = norm > 1e-3
    tl = _tree_line(msk > 0.5)
    rows = np.arange(sh, dtype=np.float32)[:, None]
    d = np.clip(tl[None, :] - rows, 0, None)  # height above the tree line, proxy px
    # natural sky per height: 15th percentile over columns, then a cubic in d for log T,
    # smooth enough that a lit cloud band cannot leak into it
    di = np.floor(d).astype(int)
    sel = (strict > 0) & valid
    dmax = int(di[sel].max()) if sel.any() else 0
    hs, ts = [], []
    if sel.any():
        order = np.argsort(di[sel], kind="stable")
        dv, mv = di[sel][order], model[sel][order]
        bounds = np.searchsorted(dv, np.arange(dmax + 2))
        min_n = max(3, sw // 20)
        for j in range(dmax + 1):
            a, b = bounds[j], bounds[j + 1]
            if b - a >= min_n:
                hs.append(j + 0.5)
                ts.append(np.percentile(mv[a:b], 15, axis=0))
    t = np.empty_like(model)
    if len(hs) >= 4:
        x = np.asarray(hs, np.float64) / max(dmax, 1)
        lt = np.log(np.maximum(np.asarray(ts, np.float64), 1e-7))
        xd = np.clip(d, 0, dmax) / max(dmax, 1)
        for c in range(3):
            coef = np.polyfit(x, lt[:, c], 3)
            t[..., c] = np.exp(np.polyval(coef, xd))
    else:  # not enough sky to model: no excess
        t[:] = model
    ex = np.clip(model - t, 0, None)
    ex[~valid] = 0
    return {"proxy": proxy, "model": model, "natural": t, "excess": ex, "d": d,
            "height": float(sh), "mask": msk}


def _height_weight(d: np.ndarray, height: float, full: float, fade: float) -> np.ndarray:
    a, b = full * height, fade * height
    x = np.clip((d - a) / max(b - a, 1e-6), 0, 1)
    return 1 - x * x * (3 - 2 * x)


def horizon_glow_pct(img: np.ndarray, mask: np.ndarray, full: float = 0.2) -> float:
    """Peak light-pollution glow near the horizon, as % of the natural sky at the same
    height (95th percentile over the sky up to `full` x image height above the tree line).
    0 = no dome."""
    from lumora.core.color import luminance

    g = _glow_model(img, mask)
    near = (g["mask"] > 0.99) & (g["d"] <= full * g["height"])
    if not near.any():
        return 0.0
    ratio = luminance(g["excess"]) / np.maximum(luminance(g["natural"]), 1e-7)
    return round(float(np.percentile(ratio[near], 95) * 100), 1)


def remove_horizon_glow(img: np.ndarray, mask: np.ndarray, strength: float = 0.7,
                        full: float = 0.2, fade: float = 0.6
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Remove `strength` (0..1) of the light-pollution dome over the natural sky, in the
    glow's own colour (no recolouring). Returns (result, removed layer).

    Full strength up to `full` x image height above the (smoothed) tree line, fading to
    nothing by `fade`: the overall gradient, vignetting and the Milky Way higher up are left
    to `remove_sky_gradient`. The share removed is applied to the local star-free sky
    background, so stars are untouched and dark canopy that the mask calls sky does not go
    black. `mask` is the feathered sky mask: pixels where it is 0 are returned bit-exact.
    """
    import cv2

    if strength <= 0:
        return img, np.zeros_like(img)
    h, w = img.shape[:2]
    g = _glow_model(img, mask)
    rem = strength * g["excess"] * _height_weight(g["d"], g["height"], full, fade)[..., None]
    frac = np.clip(rem / np.maximum(g["model"], 1e-7), 0, 0.9).astype(np.float32)
    frac = np.clip(cv2.resize(frac, (w, h), interpolation=cv2.INTER_CUBIC), 0, 0.9)
    # mask-aware star-free background: foreground pixels take no part in the opening
    sky = _sky_binary(mask)
    r = max(1, round(max(h, w) / 3000))  # 5 x 5 at 6000 px
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    big = np.float32(1e6)
    bg = np.empty_like(img)
    for c in range(3):
        e = cv2.erode(np.where(sky, img[..., c], big), k)
        bg[..., c] = cv2.dilate(np.where(sky, e, -big), k)
    # foreground pixels in the feather take the nearby sky background
    s = max(1.0, max(h, w) / 400)
    wsum = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), s)
    near = cv2.GaussianBlur(np.where(sky[..., None], bg, 0), (0, 0), s) \
        / np.maximum(wsum, 1e-6)[..., None]
    base = np.where(sky[..., None], bg, near)
    removed = frac * np.clip(np.minimum(img, base), 0, None) * _feather_weight(img, base, mask)
    out = np.where(mask[..., None] > 0, img - removed, img)
    return out.astype(np.float32), removed.astype(np.float32)
