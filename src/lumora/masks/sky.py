"""Where is the sky? (#124, #10)

`likeness` says per pixel how much a small copy looks like sky: blue, or bright against the
rest of the photo; not green; without fine texture. Two ways to turn that into a mask:

- with the weights of lumora.masks.segment cached, points along the top edge are cut out
  one by one and the pieces that look like sky are joined; the skyline then follows roofs,
  towers and tree tops;
- otherwise GrabCut, seeded by the likeness, keeps what is connected to the top edge.

Either way the result must be believable (`_plausible`): reach the top edge, not be green or
dull, and hold most of the sky-like pixels. A bird before leaves or a wall has no sky.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.io import to_display

SIDE = 256
MIN_SHARE = 0.02
TOP_POINTS = (0.06, 0.2, 0.35, 0.5, 0.65, 0.8, 0.94)


def _step(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _display(img: np.ndarray, side: int = SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))),
                         interpolation=cv2.INTER_AREA)
    return np.clip(to_display(np.asarray(img, np.float32)), 0, 1).astype(np.float32)


def likeness(d: np.ndarray) -> np.ndarray:
    """0..1 per pixel of the small sRGB copy `d`."""
    r, g, b = (cv2.GaussianBlur(d[..., i], (0, 0), 1.0) for i in range(3))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    scale = max(float(np.percentile(y, 97)), 1e-3)
    blue = _step((b - r) / np.maximum(b, 0.05), 0.05, 0.25) * _step(y / scale, 0.08, 0.25)
    bright = _step(y / scale, 0.5, 0.8)
    green = _step((g - np.maximum(r, b)) / np.maximum(g, 0.05), 0.03, 0.12)
    mean = cv2.blur(y, (5, 5))
    std = np.sqrt(np.maximum(cv2.blur(y * y, (5, 5)) - mean * mean, 0))
    rough = _step(std / np.maximum(mean, 0.02), 0.08, 0.25)
    score = np.maximum(blue, bright) * (1 - green) * (1 - rough)
    return cv2.GaussianBlur(score.astype(np.float32), (0, 0), 1.0)


def _gain(mask: np.ndarray, like: np.ndarray) -> float:
    """Sky-like pixels taken in minus others."""
    return float((like - 0.4)[mask].sum()) / like.size


def _plausible(mask: np.ndarray, d: np.ndarray, like: np.ndarray) -> bool:
    if mask.mean() < MIN_SHARE or mask[:3].any(axis=0).mean() < 0.2:
        return False
    if like[mask].mean() < 0.45:
        return False
    if (~mask).mean() < 0.02:  # nothing but sky-like pixels: fog, a wall, a plain backdrop
        return bool(np.median(d[..., 2] - d[..., 0]) > 0.02)
    y = d @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    inside = np.median(d[mask], axis=0)
    blue = inside[2] - inside[0] > 0.03
    # not blue: only when it is the bright part of the photo
    return bool(blue or np.median(y[mask]) > 1.2 * np.median(y[~mask]))


def _from_top(mask: np.ndarray) -> np.ndarray:
    """The parts of `mask` that touch the top edge."""
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    ids = np.unique(lab[:3][mask[:3]])
    return np.isin(lab, ids[ids > 0])


def sky_rule(img: np.ndarray, side: int = SIDE) -> np.ndarray:
    """Sky mask without a model, at most `side` px (0..1; all 0 when there is none)."""
    d = _display(np.asarray(img, np.float32), side)
    like = likeness(d)
    h, w = like.shape
    none = np.zeros((h, w), np.float32)
    seed = _from_top(like > 0.5)
    if seed.mean() < MIN_SHARE:
        return none
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc[like > 0.35] = cv2.GC_PR_FGD
    gc[(like < 0.05)] = cv2.GC_BGD
    sure = cv2.erode(seed.astype(np.uint8), np.ones((5, 5), np.uint8),
                     borderType=cv2.BORDER_REPLICATE) > 0
    gc[sure & (like > 0.7)] = cv2.GC_FGD
    low = np.zeros((h, w), bool)
    low[round(0.6 * h):] = True
    gc[low & ~seed] = cv2.GC_BGD  # water that mirrors the sky is not the sky
    mask = seed
    if (gc == cv2.GC_BGD).sum() > 50 and (gc == cv2.GC_FGD).sum() > 50:
        cv2.setRNGSeed(0)
        cv2.grabCut((d[..., ::-1] * 255 + 0.5).astype(np.uint8).copy(), gc, None,
                    np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        cut = _from_top((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD))
        if _plausible(cut, d, like):
            mask = cut
    if not _plausible(mask, d, like):
        return none
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7)


def _solid(logits: np.ndarray) -> np.ndarray:
    """One guess as a clean mask. Where the model hesitates (clouds, calm water) its output
    flips from cell to cell of its 4 px grid; averaged over a few cells it is one or the
    other."""
    raw = logits > 0
    soft = cv2.GaussianBlur(np.clip(logits, -8, 8).astype(np.float32), (0, 0), 5.0) > 0
    # firm pixels keep the sharp outline, hesitant areas take the average
    hesitant = cv2.blur((np.abs(cv2.blur(raw.astype(np.float32), (13, 13)) - 0.5) < 0.4)
                        .astype(np.float32), (13, 13)) > 0.8
    return np.where(hesitant, soft, raw)


def _join(taken: np.ndarray, like: np.ndarray) -> np.ndarray:
    """The part of the pieces that hangs together from the top edge down, with the sky-like
    holes in it (clouds) filled.

    Water is as blue and as smooth as the sky; a piece that runs from one into the other does
    so through a few weak pixels, which are cut here."""
    h, w = taken.shape
    r = max(2, round(0.006 * max(h, w)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.copyMakeBorder(taken.astype(np.uint8), r, r, r, r, cv2.BORDER_REPLICATE)
    core = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)[r:-r, r:-r] > 0
    main = _from_top(core)
    if not main.any():
        return _from_top(taken)
    near = cv2.dilate(main.astype(np.uint8), k) > 0
    out = taken & near
    # gaps between branches: small separate pieces no lower than the sky itself
    lowest = np.where(main.any(axis=1))[0].max()
    n, lab, stats, _ = cv2.connectedComponentsWithStats((taken & ~out).astype(np.uint8))
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.01 * h * w and y + bh <= lowest:
            out |= lab == i
    big = cv2.resize(like, (w, h), interpolation=cv2.INTER_LINEAR)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((~out).astype(np.uint8), connectivity=4)
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        if y + bh < h and x > 0 and x + bw < w and big[lab == i].mean() > 0.35:
            out |= lab == i
    return out


def sky_model(img: np.ndarray) -> np.ndarray | None:
    """Sky mask at the size of `img` from lumora.masks.segment, None when no piece at the top
    edge looks like sky."""
    from lumora.masks import segment

    img = np.asarray(img, np.float32)
    d = _display(img)
    like = likeness(d)
    h, w = like.shape
    small = segment._shrink(img)
    sh, sw = small.shape[:2]
    taken = np.zeros((sh, sw), bool)
    for x in TOP_POINTS:
        # the most sky-like height near the top edge in this column
        col = like[:max(3, h // 8), int(x * w)]
        if col.max() < 0.3:
            continue
        py = (int(col.argmax()) + 0.5) / h
        if taken[int(py * sh), int(x * sw)]:
            continue
        logits, _ = segment._candidates(small, np.array([[x * sw, py * sh]]), np.array([1]))
        best, top = None, 0.0
        for m in (_solid(x) for x in logits):
            low = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
            gain = _gain(low, like)
            if gain > top and _plausible(low, d, like):
                best, top = m, gain
        if best is not None:
            taken |= best
    if not taken.any():
        return None
    taken = _join(taken, like)
    low = cv2.resize(taken.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
    if not _plausible(low, d, like):
        return None
    out = segment._tidy(taken.astype(np.uint8), [])
    return segment.full_size(out.astype(np.float32), img)
