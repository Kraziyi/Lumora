"""What the retouch steps share: the face's size, and averages of the skin that stop at an
edge of light and at the outline of something lying over the face.

Scales come from the whole-image "face" mask, so a preview and the full image, and every
tile, agree."""

from __future__ import annotations

import cv2
import numpy as np

RANGE_LOG2 = 0.7  # light levels this far apart (log2) are not mixed: an edge of light
RANGE_SPAN = 20.0  # log2 luminance the levels cover
OUTLINE_STEP = 0.6  # log2 across 5 px: a hard outline (a finger over the face), not light
SHARP_REACH = 2.0  # of the guide's blur: how far round an outline pixels keep their level
OUTLINE_LONG = 0.03  # of the face size: least extent of an outline (not a bump rim)
SURFACE_MIN = 0.02  # of the face size: side of the least skin area kept apart by one


def face_size_px(masks: dict[str, np.ndarray] | None, full_w: int) -> float | None:
    """sqrt(area) of the faces in pixels of an image `full_w` wide."""
    if not masks or "face" not in masks:
        return None
    f = np.asarray(masks["face"])
    n = int((f > 0.5).sum())
    if n == 0:
        return None
    return float(np.sqrt(n)) * full_w / f.shape[1]


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def _surfaces(ly: np.ndarray, m: np.ndarray, fs: float) -> np.ndarray | None:
    """The skin split into the surfaces a hard outline separates (Mac round 6, 9362: a
    finger resting on the shaded face got a grey rim and dark blotches; the face's
    correction was carried across its outline). Labels 1.. per surface at least
    SURFACE_MIN of the face across, the outline itself and small pieces given to the
    surface beside them they match in light; None when the skin is one surface (no hard
    outline: nothing changes)."""
    k = np.ones((5, 5), np.uint8)
    hard = (cv2.dilate(ly, k) - cv2.erode(ly, k)) > OUTLINE_STEP
    skin = m > 0.3
    n, lab, st, _ = cv2.connectedComponentsWithStats((skin & ~hard).astype(np.uint8), 4)
    least = (SURFACE_MIN * fs) ** 2
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= least]
    if len(big) < 2:
        return None
    parts = np.zeros(ly.shape, np.int32)
    for j, i in enumerate(big, 1):
        parts[lab == i] = j
    # the rest (the outline, small pieces): the surface nearby whose light it matches
    sig = max(1.0, 0.01 * fs)
    best = np.full(ly.shape, np.inf, np.float32)
    pick = np.zeros(ly.shape, np.int32)
    for j in range(1, len(big) + 1):
        wj = (parts == j).astype(np.float32)
        den = cv2.GaussianBlur(wj, (0, 0), 3 * sig)
        mean = cv2.GaussianBlur(ly * wj, (0, 0), 3 * sig) / np.maximum(den, 1e-6)
        d = np.where(den > 0.02, np.abs(ly - mean), np.inf)
        better = d < best
        best, pick = np.where(better, d, best), np.where(better, j, pick)
    rest = (parts == 0) & np.isfinite(best)
    parts[rest] = pick[rest]
    return parts


def sharp_guide(ly: np.ndarray, guide: np.ndarray, sigma: float, fs: float) -> np.ndarray:
    """`guide` (a blurred light level) with each pixel's own level on a hard outline:
    blurred, the bright rim of a nail tip over shaded skin read a level between the two
    and was evened toward grey (Mac round 7, 9362), even where the thumb and the face
    are one stretch of skin further on. Only long outlines count: a bump's own rim is
    the roughness the steps even. Pixels keep their own level out to twice the guide's
    blur from the outline; a narrower band drew a pale line beside a nostril crease."""
    k = np.ones((5, 5), np.uint8)
    step = (cv2.dilate(ly, k) - cv2.erode(ly, k)) > OUTLINE_STEP
    n, lab, st, _ = cv2.connectedComponentsWithStats(step.astype(np.uint8), 8)
    long = np.maximum(st[:, 2], st[:, 3]) >= OUTLINE_LONG * fs
    long[0] = False
    hard = long[lab].astype(np.float32)
    w = np.clip(cv2.GaussianBlur(hard, (0, 0), max(1.0, SHARP_REACH * sigma)) * 2, 0, 1)
    return guide * (1 - w) + ly * w


def outline_of(parts: np.ndarray | None, fs: float) -> np.ndarray | float:
    """0..1 on the outline between two surfaces: it is left as it is (moved toward
    either side it would sharpen or soften the outline); 0 without surfaces."""
    if parts is None:
        return 0.0
    k = np.ones((5, 5), np.uint8)
    touch = sum((cv2.dilate((parts == j).astype(np.uint8), k) > 0).astype(np.uint8)
                for j in range(1, int(parts.max()) + 1))
    edge = (touch >= 2).astype(np.float32)
    return np.clip(cv2.GaussianBlur(edge, (0, 0), 1.0) * 2, 0, 1)


def _range_blur(x: np.ndarray, m: np.ndarray, sigma: float, guide: np.ndarray,
                sr: float = RANGE_LOG2, parts: np.ndarray | None = None) -> np.ndarray:
    """`_nblur` that does not mix across a step of light (Durand & Dorsey 2002, piecewise
    linear bilateral): the skin is split into levels of `guide` `sr` apart (hat weights),
    each level blurred on its own, and every pixel reads the levels next to its own guide
    value. Blotches smaller than `sr` stay in one level and are averaged; the lit and the
    shaded side of an edge of light are kept apart. With `parts` (`_surfaces`), each
    surface is blurred on its own too, and every pixel reads its own surface's."""
    if parts is not None:
        out = np.zeros_like(x)
        pad = 3 * _box3_radius(sigma) + 1
        for j, cut in _part_cuts(parts, pad):
            on = parts[cut] == j
            out[cut] += on * _range_blur(x[cut], m[cut] * on, sigma, guide[cut], sr)
        return out
    t = np.clip(guide, -RANGE_SPAN, RANGE_SPAN) / sr  # fixed levels: every tile agrees
    out = np.zeros_like(x)
    on = m > 0
    if not on.any():
        return out
    for k in range(int(np.floor(t[on].min())), int(np.ceil(t[on].max())) + 1):
        wk = np.maximum(0, 1 - np.abs(t - k)).astype(np.float32)
        if not (wk * m).any():
            continue
        mw = m * wk
        # only where this level is (its lit or its shaded side) and 3 box radii past it:
        # beyond, the weights are zero, so the cut's reflected border adds nothing
        ys, xs = np.nonzero(mw > 0)
        pad = 3 * _box3_radius(sigma) + 1
        h, w = x.shape
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
        cut = (slice(y0, y1), slice(x0, x1))
        mc = mw[cut]
        out[cut] += wk[cut] * _box3(x[cut] * mc, sigma) / np.maximum(_box3(mc, sigma), 1e-4)
    return out


def _part_cuts(parts: np.ndarray, pad: int):
    """(surface, the window round it `pad` px wide) for each surface of `parts`: a blur
    within one surface needs nothing further out (its weights are zero there), and the
    small surfaces cost no full-size pass each."""
    h, w = parts.shape
    n = int(parts.max()) + 1
    for j in range(n):
        ys, xs = np.nonzero(parts == j)
        if ys.size:
            yield j, (slice(max(0, ys.min() - pad), min(h, ys.max() + pad + 1)),
                      slice(max(0, xs.min() - pad), min(w, xs.max() + pad + 1)))


def _box3_radius(sigma: float) -> int:
    return max(1, round((np.sqrt(4 * sigma * sigma + 1) - 1) / 2))


def _box3(x: np.ndarray, sigma: float) -> np.ndarray:
    """Three box passes, close to a Gaussian of `sigma` and as fast for any size."""
    r = _box3_radius(sigma)
    for _ in range(3):
        x = _box(x, r)
    return x


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _nblur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    return _blur(x * m, sigma) / np.maximum(_blur(m, sigma), 1e-4)
