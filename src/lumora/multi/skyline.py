"""Sky/ground blending along the skyline of an untracked night stack (issue #66).

`stack_sky_and_ground` gives two stacks: the sky registered on the stars and the frames
stacked as shot (the ground is static). Blending them with a thin feather around a mask
that does not follow the real skyline leaves seams: wind-blurred treetops or a pole that
the mask calls sky come from the star-registered stack, so they rotate with the sky and
leave dark smears and holes, and edge pixels get a bright rim.

Here the composite takes the as-shot stack wherever something static stands against the
sky near the skyline (trees, poles, buildings: darker than the sky background there) and
in a narrow band just above it, and only then ramps to the star-registered sky. In that
band the sky is the same frames over the same time, so its level and colour match; only
its stars are slightly trailed, over a few pixels. The mask itself (detected, or the
plan's horizon, which still wins) is not changed below the skyline: the ground is the
as-shot stack, bit for bit.
"""

from __future__ import annotations

import numpy as np

from lumora.core.color import luminance


def skyline_rows(mask: np.ndarray) -> np.ndarray:
    """Per column, the first row that is not sky (h when the column is all sky)."""
    ground = mask <= 0.5
    h = mask.shape[0]
    return np.where(ground.any(axis=0), ground.argmax(axis=0), h).astype(np.float32)


def horizon_step_px(mask: np.ndarray) -> float:
    """Largest jump of the skyline between adjacent columns (0 for a smooth skyline)."""
    rows = skyline_rows(mask)
    h = mask.shape[0]
    both = (rows[:-1] < h) & (rows[1:] < h)
    if not both.any():
        return 0.0
    return float(np.abs(np.diff(rows))[both].max())


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def occluders(as_shot: np.ndarray, sky_stack: np.ndarray, mask: np.ndarray,
              search_px: int, min_frac: float = 0.3) -> np.ndarray:
    """Static things standing on the ground against the sky within `search_px` above the
    skyline: pixels of the as-shot stack darker than the local sky background by at least
    `min_frac` of the sky-to-ground contrast, connected to the ground. Bool H x W."""
    import cv2

    h, w = mask.shape
    sky = mask > 0.5
    if sky.all() or not sky.any():
        return np.zeros((h, w), bool)
    k = 5
    y_shot = cv2.medianBlur(luminance(as_shot).astype(np.float32), k)
    big = max(5, (round(max(h, w) / 40) | 1))
    sky_y = y_shot if sky_stack is as_shot else cv2.medianBlur(
        luminance(sky_stack).astype(np.float32), k)
    # the sky's own background near each pixel, from sky pixels only (normalised blur); that
    # wide a blur is measured on a small copy
    s = min(1.0, 1024 / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))

    def wide(a: np.ndarray) -> np.ndarray:
        if s < 1:
            a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(a, (0, 0), big * s)

    bg = wide(sky_y * sky) / np.maximum(wide(sky.astype(np.float32)), 1e-6)
    if s < 1:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    g_level = float(np.median(y_shot[~sky]))
    frac = (bg - y_shot) / np.maximum(bg - g_level, 1e-7)
    dist = cv2.distanceTransform(sky.astype(np.uint8), cv2.DIST_L2, 3)
    cand = sky & (dist <= search_px) & (frac >= min_frac)
    if not cand.any():
        return cand
    # only what stands on the ground (trees, poles) counts, not dark specks in the sky
    n, lab = cv2.connectedComponents((cand | ~sky).astype(np.uint8), connectivity=8)
    grounded = np.unique(lab[~sky])
    return cand & np.isin(lab, grounded[grounded > 0])


def blend_weight(mask: np.ndarray, band_px: float, occ: np.ndarray | None = None) -> np.ndarray:
    """Weight of the star-registered sky (H x W, 0..1): 0 on the ground, on occluders and
    within `band_px` above them, then a smooth ramp to 1 over the next `band_px`."""
    import cv2

    hold = (mask <= 0.5) if occ is None else (mask <= 0.5) | occ
    if not hold.any():
        return np.ones(mask.shape, np.float32)
    dist = cv2.distanceTransform((~hold).astype(np.uint8), cv2.DIST_L2, 3)
    return _smoothstep((dist - band_px) / max(band_px, 1e-6)).astype(np.float32)


def blend_sky_and_ground(sky_stack: np.ndarray, as_shot: np.ndarray, mask: np.ndarray,
                         band_px: float | None = None, search: float = 0.15
                         ) -> tuple[np.ndarray, dict]:
    """Composite (H x W x 3) and a report: horizon_step_px, band_px, occluder_pct (share of
    the sky taken from the as-shot stack because something stands there) and
    seam_contrast_pct (median background difference between the two stacks where the
    blend ramps: near 0 means no visible seam); `matte` is the share of the sky stack in
    every pixel (H x W, 0..1), for steps that must only touch the sky."""
    import cv2

    h, w = mask.shape
    band = float(band_px if band_px is not None else max(3.0, round(0.01 * max(h, w))))
    occ = occluders(as_shot, sky_stack, mask, round(search * h))
    if occ.any():  # cover the soft edge of the occluder too
        occ = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    wgt = blend_weight(mask, band, occ)
    out = (sky_stack * wgt[..., None] + as_shot * (1 - wgt[..., None])).astype(np.float32)
    ramp = (wgt > 0.05) & (wgt < 0.95)
    seam = 0.0
    if ramp.any():
        ys = cv2.medianBlur(luminance(sky_stack).astype(np.float32), 5)
        yg = cv2.medianBlur(luminance(as_shot).astype(np.float32), 5)
        lvl = max(float(np.median(ys[mask > 0.5])), 1e-7)
        seam = float(np.median(np.abs(ys[ramp] - yg[ramp])) / lvl * 100)
    report = {"horizon_step_px": horizon_step_px(mask), "band_px": band,
              "occluder_pct": round(float(occ.mean() * 100), 3),
              "seam_contrast_pct": round(seam, 2), "matte": wgt}
    return out, report
