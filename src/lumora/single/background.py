"""Background extraction for night-sky results: light-pollution domes, gradients and
vignetting on stacked, stitched or composited images (issue #64).

Unlike the global polynomial in `gradient.py`, the background here is a smooth surface
through robust samples, so it can follow a dome that rises steeply into one corner:

1. The sky (from a mask) is cut into a grid of cells; each cell's sample is the median of
   its pixels after clipping stars (MAD rejection). Empty pixels (a panorama's borders),
   the foreground and exclusion polygons (the Milky Way core, bright nebulae: a model or
   the user draws them) are left out.
2. Cells that stand clearly above their neighbours (small nebulae, a lit cloud) are
   rejected iteratively; a smooth dome curves by only a few % per cell and stays. Every
   rejected or empty cell is filled from its neighbours, the grid is lightly smoothed,
   extended by one cell (linear extrapolation into the corners) and upscaled (bicubic).
3. Vignetting is a separate, multiplicative term: a cos^4-style radial falloff fitted
   robustly to the lower envelope of the surface per radius (so a dome in one corner does
   not count as vignetting). It is divided out before the additive surface is fitted and
   subtracted. A Milky Way band left in the samples can fake it: exclude the band first.

Everything is sky-only, like process_milky_way (#77): outside the sky mask pixels come
back bit-exact. What to remove and how strongly is decided by the `background_plan` task.
"""

from __future__ import annotations

import numpy as np

from lumora.core.color import luminance

VIGNETTE_MIN_PCT = 3.0  # below this a fitted falloff is treated as none


def valid_pixels(img: np.ndarray) -> np.ndarray:
    """Pixels with data (a panorama's or warped stack's empty border is exactly 0)."""
    return np.any(img > 0, axis=2)


def _cells(h: int, w: int, grid: int) -> tuple[int, int, np.ndarray, np.ndarray]:
    gy = max(4, round(grid * h / max(h, w)))
    gx = max(4, round(grid * w / max(h, w)))
    return gy, gx, np.linspace(0, h, gy + 1).astype(int), np.linspace(0, w, gx + 1).astype(int)


def sample_grid(img: np.ndarray, use: np.ndarray, grid: int = 32, pct: float = 50.0,
                min_frac: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """(samples gy x gx x 3, ok gy x gx): per cell where at least `min_frac` is usable, the
    `pct` percentile (default median) of its pixels after clipping stars (pixels more than
    2.5 MAD above the cell's median, repeated)."""
    h, w = img.shape[:2]
    gy, gx, ys, xs = _cells(h, w, grid)
    out = np.zeros((gy, gx, 3), np.float32)
    ok = np.zeros((gy, gx), bool)
    for i in range(gy):
        for j in range(gx):
            u = use[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if u.size == 0 or u.mean() < min_frac:
                continue
            px = img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][u]
            lum = luminance(px)
            for _ in range(3):  # clip stars: drop pixels well above the cell's level
                med = np.median(lum)
                mad = 1.4826 * np.median(np.abs(lum - med)) + 1e-12
                sel = lum <= med + 2.5 * mad
                if sel.all():
                    break
                px, lum = px[sel], lum[sel]
            out[i, j] = np.percentile(px, pct, axis=0) if pct != 50 else np.median(px, axis=0)
            ok[i, j] = True
    return out, ok


def _fill(grid: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Fill cells that are not ok from their neighbours (normalised Gaussian spreading,
    repeated until every cell has a value)."""
    import cv2

    out = grid.copy()
    known = ok.astype(np.float32)
    if known.all():
        return out
    if not known.any():
        return np.zeros_like(grid)
    sigma = 1.0
    filled = ok.copy()
    while not filled.all():
        wsum = cv2.GaussianBlur(known, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        for c in range(3):
            v = cv2.GaussianBlur(grid[..., c] * known, (0, 0), sigma,
                                 borderType=cv2.BORDER_REPLICATE)
            est = v / np.maximum(wsum, 1e-9)
            out[..., c] = np.where(ok, grid[..., c], est)
        filled = wsum > 1e-6
        sigma *= 2
    return out


def _smooth(grid: np.ndarray, sigma: float) -> np.ndarray:
    import cv2

    if sigma <= 0:
        return grid
    return np.dstack([cv2.GaussianBlur(grid[..., c], (0, 0), sigma,
                                       borderType=cv2.BORDER_REPLICATE) for c in range(3)])


def fit_surface(img: np.ndarray, use: np.ndarray, grid: int = 32, smoothness: float = 0.3,
                kappa: float = 3.0, bump: float = 0.15,
                iters: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Smooth background surface (H x W x 3) under the usable pixels, and the cell grid of
    accepted samples (gy x gx bool) for reporting."""
    import cv2

    h, w = img.shape[:2]
    samples, ok = sample_grid(img, use, grid)
    keep = ok.copy()
    gy, gx = samples.shape[:2]
    local = 1.5  # cells: rejects bumps against their neighbours (stars, small nebulae)
    for _ in range(iters):
        ref = _smooth(_fill(samples, keep), local)
        lref = luminance(ref)
        r = luminance(samples) - lref
        mad = 1.4826 * float(np.median(np.abs(r[keep] - np.median(r[keep])))) \
            if keep.any() else 0.0
        # a smooth dome curves by a few % per cell: only clear bumps are rejected
        tol = np.maximum(kappa * mad, bump * np.abs(lref))
        new = ok & (r < tol) & (r > -4 * tol)
        if new.sum() < 4 or (new == keep).all():
            break
        keep = new
    surf = _smooth(_fill(samples, keep), smoothness)
    # extend the grid by one cell on every side (linear extrapolation), so the corners
    # follow a dome rising into them instead of repeating the last cell centre
    surf = np.pad(surf, ((1, 1), (1, 1), (0, 0)), mode="reflect", reflect_type="odd")
    cy, cx = h / gy, w / gx
    big = cv2.resize(surf, (round(w + 2 * cx), round(h + 2 * cy)),
                     interpolation=cv2.INTER_CUBIC)
    oy, ox = round(cy), round(cx)
    full = big[oy:oy + h, ox:ox + w]
    return np.maximum(full, 0).astype(np.float32), keep


def _radius(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2) / (0.5 * np.hypot(w, h))


def vignette_field(h: int, w: int, corner_loss: float) -> np.ndarray:
    """cos^4-style falloff V(r) = 1 / (1 + (r / f)^2)^2 with f chosen so the corner keeps
    1 - corner_loss of the centre's light. corner_loss 0 = flat."""
    if corner_loss <= 0:
        return np.ones((h, w), np.float32)
    corner_loss = min(corner_loss, 0.9)
    f2 = 1.0 / ((1 - corner_loss) ** -0.5 - 1)  # from V(1) = 1 - corner_loss
    return (1.0 / (1 + _radius(h, w) ** 2 / f2) ** 2).astype(np.float32)


def estimate_vignette(surface: np.ndarray, use: np.ndarray, bins: int = 12) -> float:
    """Corner light loss (0..0.9) of a cos^4 falloff fitted (robustly, L1) to the lower
    envelope (20th percentile per radius bin) of the background surface. 0 when there is
    none or it is below VIGNETTE_MIN_PCT."""
    h, w = surface.shape[:2]
    r = _radius(h, w)
    y = luminance(surface)
    edges = np.linspace(0, 1, bins + 1)
    rs, vs = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        sel = use & (r >= a) & (r < b)
        if sel.sum() > 20:
            rs.append((a + b) / 2)
            vs.append(np.percentile(y[sel], 20))
    if len(rs) < 4 or min(vs) <= 0:
        return 0.0
    rs_a, vs_a = np.asarray(rs), np.asarray(vs)
    best, err = 0.0, np.inf
    for loss in np.linspace(0, 0.9, 91):
        if loss == 0:
            model = np.ones_like(rs_a)
        else:
            f2 = 1.0 / ((1 - loss) ** -0.5 - 1)
            model = 1 / (1 + rs_a ** 2 / f2) ** 2
        c = float(np.median(vs_a / model))  # robust scale, then a robust (L1) error:
        e = float(np.sum(np.abs(c * model - vs_a)))  # one bin lit by a dome cannot pull
        if e < err - 1e-12:
            best, err = float(loss), e
    return round(best, 3) if best * 100 >= VIGNETTE_MIN_PCT else 0.0


def residual_pct(img: np.ndarray, use: np.ndarray, grid: int = 16) -> float:
    """Spread of the smooth sky background (2nd..98th percentile of the lightly smoothed
    cell samples, luminance) as % of its median: 0 = perfectly flat. Stars and fine
    texture do not count."""
    samples, ok = sample_grid(img, use, grid)
    if ok.sum() < 4:
        return 0.0
    y = luminance(_smooth(_fill(samples, ok), 0.7))[ok]
    lo, hi, mid = np.percentile(y, [2, 98, 50])
    return round(float((hi - lo) / max(mid, 1e-9) * 100), 2)


def remove_background(img: np.ndarray, sky: np.ndarray | None = None,
                      exclude: np.ndarray | None = None, strength: float = 1.0,
                      vignette: float | None = 0.0, grid: int = 32,
                      smoothness: float = 0.3, *, device: str | None = None) -> dict:
    """Remove the smooth background from the sky.

    sky: H x W in 0..1 (feathered sky mask; None = all of the image's valid pixels).
    exclude: H x W bool, areas never sampled (e.g. the Milky Way core).
    vignette: corner light loss to divide out (0 = none, None = estimate it).
    Returns {'result', 'background' (what was subtracted, after de-vignetting),
    'vignette' (H x W field divided out), 'vignette_loss', 'residual_before',
    'residual_after', 'samples_used'}. Pixels outside the sky (and empty pixels) come back
    bit-exact."""
    h, w = img.shape[:2]
    valid = valid_pixels(img)
    m = np.ones((h, w), np.float32) if sky is None else sky.astype(np.float32)
    use = valid & (m >= 1.0 - 1e-6)
    if exclude is not None:
        use &= ~exclude
    before = residual_pct(img, use)
    surf, _ = fit_surface(img, use, grid, smoothness)
    loss = estimate_vignette(surf, use) if vignette is None else float(vignette)
    v = vignette_field(h, w, loss)
    flat = img / v[..., None] if loss > 0 else None
    if flat is not None:
        surf, keep = fit_surface(flat, use, grid, smoothness)
    else:
        keep = None
    pedestal = np.median(surf[use], axis=0) if use.any() else np.zeros(3, np.float32)
    from lumora.accel.sky import attempt, correct

    wgt = (m * valid)[..., None]
    result = attempt(device, correct, img, surf, pedestal, strength, v, loss, wgt)
    if result is not None:
        out, background = result
    else:
        if flat is None:
            flat = img / v[..., None]
        corr = (surf - pedestal) * strength
        corrected = np.maximum(flat - corr, 0)
        if loss > 0 and strength < 1:
            corrected = corrected * (v ** (1 - strength))[..., None]
        out = np.where(wgt > 0, corrected * wgt + img * (1 - wgt), img).astype(np.float32)
        background = np.where(wgt > 0, corr, 0).astype(np.float32)
    after = residual_pct(out, use)
    return {"result": out, "background": background,
            "vignette": v, "vignette_loss": round(loss, 3), "residual_before": before,
            "residual_after": after,
            "samples_used": None if keep is None else int(keep.sum())}
