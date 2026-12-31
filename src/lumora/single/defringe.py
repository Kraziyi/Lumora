"""Purple and green fringes along high-contrast edges (axial chromatic aberration, #127).

A fringe is a thin band of purple or green next to a much brighter or darker area: branches
against the sky, white feathers, night lights. Two things tell it from a purple flower or a
green leaf: it lies within a few pixels of a strong edge, and it is thin. So the colour that
is left after a morphological opening (which keeps everything wider than a fringe) is not
touched, and neither is anything away from an edge.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance, rgb_to_lab
from lumora.core.params import LensParams

_REACH = 0.0007  # fringe width as a share of the diagonal: 5 px at 24 MP
_HUE_SOFTNESS = 12.0  # degrees over which the hue range fades out
_EDGE = (12.0, 30.0)  # lightness step (L*) across the reach: ignored .. treated in full
_VISIBLE = 6.0  # chroma from which a fringe is seen


def reach(h: int, w: int) -> int:
    return int(np.clip(round(_REACH * float(np.hypot(h, w))), 2, 12))


def defringe_halo(p: LensParams, h: int, w: int) -> int:
    """Context in pixels a tile needs."""
    return 2 * (reach(h, w) + 1) + 2 if p.defringe_purple or p.defringe_green else 0


def _square(r: int) -> np.ndarray:
    return np.ones((2 * r + 1, 2 * r + 1), np.uint8)


def _edges(light: np.ndarray, r: int) -> np.ndarray:
    """0..1: how strong a lightness step lies within `r` pixels."""
    k = _square(r)
    step = cv2.dilate(light, k) - cv2.erode(light, k)
    t = np.clip((step - _EDGE[0]) / (_EDGE[1] - _EDGE[0]), 0, 1)
    return t * t * (3 - 2 * t)


def _fringe(chroma: np.ndarray, hue: np.ndarray, edge: np.ndarray, band: tuple[float, float],
            r: int) -> np.ndarray:
    """Chroma of thin structures in the hue band near an edge."""
    lo, hi = band
    width = (hi - lo) % 360
    off = np.abs((hue - lo - width / 2 + 180) % 360 - 180) - width / 2
    c = chroma * np.clip(1 - off / _HUE_SOFTNESS, 0, 1)
    wide = cv2.morphologyEx(c, cv2.MORPH_OPEN, _square(r + 1))
    return (c - wide) * edge


def _analyse(img: np.ndarray, r: int):
    lab = rgb_to_lab(img).astype(np.float32, copy=False)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360
    return chroma, hue, _edges(np.minimum(lab[..., 0], 100), r)


def defringe(img: np.ndarray, p: LensParams, masks: dict[str, np.ndarray] | None = None
             ) -> np.ndarray:
    """Take the colour out of fringes; lightness is kept. Runs on a tile of a render."""
    if not (p.defringe_purple or p.defringe_green):
        return img
    from lumora.masks.render import rasterize
    from lumora.single.filters import current_region

    h, w = img.shape[:2]
    full = current_region(h, w)
    r = reach(full.full_h, full.full_w)
    chroma, hue, edge = _analyse(img, r)
    drop = np.zeros((h, w), np.float32)
    for amount, band in ((p.defringe_purple, p.purple_hue_deg),
                         (p.defringe_green, p.green_hue_deg)):
        if amount:
            drop += amount * _fringe(chroma, hue, edge, band, r)
    drop = np.clip(drop / np.maximum(chroma, 1e-3), 0, 1)
    if p.defringe_mask:
        drop = drop * rasterize(p.defringe_mask, img, masks)
    y = luminance(img)[..., None]
    return (img + (y - img) * drop[..., None]).astype(np.float32, copy=False)


def measure_fringing(img: np.ndarray, p: LensParams | None = None) -> dict:
    """How much purple and green fringe a photo has.

    For each colour: `edge_pct`, the share of strong-edge pixels with a visible fringe,
    `chroma`, the typical (90th percentile) CIELAB chroma of those fringes, and `worst`, the
    centres (x, y in 0..1) of up to three areas with the most of it."""
    p = p or LensParams()
    h, w = img.shape[:2]
    r = reach(h, w)
    chroma, hue, edge = _analyse(np.asarray(img, np.float32), r)
    near = edge > 0.5
    n = int(near.sum())
    out: dict = {"edge_px": n}
    for name, band in (("purple", p.purple_hue_deg), ("green", p.green_hue_deg)):
        f = _fringe(chroma, hue, edge, band, r)
        seen = near & (f > _VISIBLE)
        cell = max(16, max(h, w) // 12)
        amount = cv2.resize(np.where(seen, f, 0).astype(np.float32),
                            (max(1, w // cell), max(1, h // cell)), interpolation=cv2.INTER_AREA)
        worst = []
        for i in np.argsort(amount, axis=None)[::-1][:3]:
            y, x = np.unravel_index(i, amount.shape)
            if amount[y, x] > 0:
                worst.append([round(float(x + 0.5) / amount.shape[1], 3),
                              round(float(y + 0.5) / amount.shape[0], 3)])
        out[name] = {"edge_pct": round(100 * float(seen.sum()) / max(n, 1), 2),
                     "chroma": round(float(np.percentile(f[seen], 90)), 1) if seen.any() else 0.0,
                     "worst": worst}
    return out
