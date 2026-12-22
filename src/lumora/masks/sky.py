"""Where is the sky? (#124, #10)

`likeness` says per pixel how much a small copy looks like sky: blue, or bright against the
rest of the photo; not green; without fine texture. Two ways to turn that into a mask:

- with the weights of lumora.masks.segment cached, points along the top edge are cut out
  one by one and the pieces that look like sky are joined; the skyline then follows roofs,
  towers and tree tops;
- otherwise GrabCut, seeded by the likeness, keeps what is connected to the top edge, and
  `skyline` (where does the land begin?) adds the clouds and night skies that are neither
  blue nor bright.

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


def _range(y: np.ndarray, side: int) -> np.ndarray:
    k = np.ones((side, side), np.uint8)
    return cv2.dilate(y, k) - cv2.erode(y, k)


def _hardness(y: np.ndarray) -> np.ndarray:
    """1 where the light changes within a pixel or two, small where it changes gradually."""
    return cv2.dilate(_range(y, 3), np.ones((7, 7), np.uint8)) / np.maximum(_range(y, 13), 0.02)


def _dark_clouds(mask: np.ndarray, d: np.ndarray) -> np.ndarray:
    """`mask` with the big dark clouds it left out; they are neither blue nor bright.

    What tells one from a ridge, a roof or a balloon: sky shows below it, it is smooth,
    neither green nor warm, and it fades into the sky instead of ending at an edge."""
    y = cv2.GaussianBlur(d @ np.array([0.2126, 0.7152, 0.0722], np.float32), (0, 0), 0.7)
    r, g, b = d[..., 0], d[..., 1], d[..., 2]
    h, w = mask.shape
    below = np.cumsum(mask[::-1], axis=0)[::-1] > 0.02 * h
    green = (g - np.maximum(r, b)) / np.maximum(g, 0.05) > 0.06
    warm = (r - b) / np.maximum(r, 0.05) > 0.2  # blurred fur, hair, wood
    rough = _range(y, 3) / np.maximum(y, 0.05) > 0.45
    open_ = cv2.morphologyEx((~mask & below & ~green & ~warm & ~rough).astype(np.uint8),
                             cv2.MORPH_OPEN, np.ones((5, 5), np.uint8),
                             borderType=cv2.BORDER_REPLICATE)
    hard = _hardness(y)
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = mask.copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats(open_, connectivity=4)
    for i in range(1, n):
        part = lab == i
        rim = part & near
        if stats[i, cv2.CC_STAT_AREA] < 0.003 * h * w or rim.sum() < 8:
            continue
        if np.median(hard[rim]) < 0.6:
            out |= part
    if out.sum() == mask.sum():
        return mask
    grown = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return out | ((grown > 0) & below & ~green & ~warm)


def _features(d: np.ndarray) -> np.ndarray:
    """Brightness, two colour ratios and fine texture per pixel, on comparable scales."""
    y = d @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    r, g, b = (cv2.GaussianBlur(d[..., i], (0, 0), 1.0) for i in range(3))
    mean = cv2.blur(y, (5, 5))
    std = np.sqrt(np.maximum(cv2.blur(y * y, (5, 5)) - mean * mean, 0))
    texture = cv2.GaussianBlur(std / np.maximum(mean, 0.04), (0, 0), 1.5)
    light = np.log(np.maximum(cv2.GaussianBlur(y, (0, 0), 1.0), 0.02))
    c = np.maximum(g, 0.03)
    return np.stack([light, (r - b) / c, 2 * (g - (r + b) / 2) / c,
                     0.8 * np.log(texture + 0.02)], -1).astype(np.float32)


def _mixture(x: np.ndarray, k: int) -> list[tuple[float, np.ndarray, np.ndarray]]:
    if len(x) > 4000:
        x = x[np.random.default_rng(0).choice(len(x), 4000, replace=False)]
    cv2.setRNGSeed(0)
    _, lab, _ = cv2.kmeans(x, k, None, (3, 20, 0.01), 2, cv2.KMEANS_PP_CENTERS)
    parts = [x[lab[:, 0] == i] for i in range(k)]
    return [(len(q) / len(x), q.mean(0), q.var(0) + 0.01) for q in parts if len(q) > 10]


def _loglik(f: np.ndarray, mix: list) -> np.ndarray:
    each = [np.log(w) - 0.5 * ((f - m) ** 2 / v + np.log(v)).sum(-1) for w, m, v in mix]
    return np.logaddexp.reduce(np.stack(each), axis=0)


def _fit_skyline(f: np.ndarray, light: np.ndarray, start: float) -> np.ndarray:
    """First land row per column: what is above looks like the rest above, what is below like
    the rest below, neighbouring columns agree except at towers. Models and line in turns."""
    h, w = light.shape
    yy = np.arange(h)[:, None]
    step = np.zeros((h + 1, w), np.float32)
    step[1:h] = np.abs(np.diff(cv2.blur(light, (1, 5)), axis=0))
    edge = 6 * np.minimum(step / 0.3, 1)
    at = np.arange(h + 1)
    jump = np.minimum(0.6 * np.abs(at[:, None] - at[None]), 25)
    row = np.full(w, round(start * h))
    for _ in range(6):
        above, below = yy < (row - 3)[None], yy > (row + 3)[None]
        if above.sum() < 100 or below.sum() < 100:
            break
        land = np.clip(_loglik(f, _mixture(f[below], 4)) - _loglik(f, _mixture(f[above], 5)),
                       -4, 4)
        cost = np.vstack([np.zeros((1, w)), np.cumsum(land, axis=0)]) - edge
        best, back = cost[:, 0], np.zeros((h + 1, w), int)
        for x in range(1, w):
            t = best[None] + jump
            back[:, x] = t.argmin(1)
            best = cost[:, x] + t.min(1)
        new = np.zeros(w, int)
        new[-1] = best.argmin()
        for x in range(w - 1, 0, -1):
            new[x - 1] = back[new[x], x]
        done = np.abs(new - row).mean() < 0.3
        row = new
        if done:
            break
    return row


def skyline(d: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(first land row per column, how strongly the light changes across that line as a
    natural log, how many times rougher the land is). `d` is the small sRGB copy."""
    f = _features(d)
    light, texture = f[..., 0], np.exp(f[..., 3] / 0.8)
    h, w = light.shape
    found = []
    for start in (0.7, 0.5):
        row = _snap(_fit_skyline(f, light, start), light)
        cols = np.where((row > 4) & (row < h - 4))[0]
        if len(cols) < 0.7 * w:
            continue
        up = np.stack([light[row[cols] - k, cols] for k in (2, 3, 4)]).mean(0)
        down = np.stack([light[row[cols] + k, cols] for k in (1, 2, 3)]).mean(0)
        change = float(np.median(np.abs(up - down)))
        above = np.arange(h)[:, None] < row[None]
        # clouds against clouds look alike in texture, land is rougher than any sky
        rougher = np.median(texture[~above]) / np.median(texture[above])
        found.append((change * float(np.clip(rougher, 1, 2)), row, change, float(rougher)))
    if not found:
        return np.zeros(w, int), 0.0, 0.0
    top = max(c[0] for c in found)
    # as good as equal: the higher line, which keeps a pale peak out of the sky
    return min((c for c in found if c[0] > 0.8 * top), key=lambda c: c[1].mean())[1:]


def _snap(row: np.ndarray, light: np.ndarray, reach: int = 5) -> np.ndarray:
    """Each column's line moved to the strongest change of light close to it."""
    h, w = light.shape
    step = np.zeros((h + 1, w), np.float32)
    step[1:h] = np.abs(np.diff(light, axis=0))
    offs = np.arange(-reach, reach + 1)
    at = np.clip(row[None] + offs[:, None], 0, h)
    pull = step[at, np.arange(w)[None]] - 0.01 * np.abs(offs)[:, None]
    new = at[pull.argmax(0), np.arange(w)]
    return cv2.medianBlur(new.astype(np.float32)[None], 3)[0].astype(int)


def _fill_to_skyline(mask: np.ndarray, d: np.ndarray) -> np.ndarray:
    """`mask` with the large parts above the skyline it left out, except dark things with a
    hard edge that hang into the picture or float in the sky (a roof, a balloon)."""
    row, change, rougher = skyline(d)
    h, w = mask.shape
    above = np.arange(h)[:, None] < row[None]
    # around a person or an animal the line zigzags, or parts two equally smooth areas
    if rougher < 1.5 or np.abs(np.diff(row)).sum() > 2 * h:
        return mask
    if change < 0.15 or (mask & ~above).sum() > 0.1 * mask.sum():
        return mask
    y = d @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    hard = _hardness(y)
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    k = np.ones((5, 5), np.uint8)
    rest = (above & ~mask).astype(np.uint8)
    big = cv2.morphologyEx(rest, cv2.MORPH_OPEN, k, borderType=cv2.BORDER_REPLICATE)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(big, connectivity=4)
    out = mask.copy()
    for i in range(1, n):
        part = lab == i
        if stats[i, cv2.CC_STAT_AREA] < 0.003 * h * w:
            continue
        cols = np.where(part.any(axis=0))[0]
        lowest = h - 1 - part[::-1, cols].argmax(axis=0)
        on_land = (lowest >= row[cols] - 4).mean() > 0.5
        rim = part & near
        dark = np.median(y[part]) < 0.6 * np.median(y[mask])
        if not on_land and dark and rim.any() and np.median(hard[rim]) >= 0.6:
            continue
        out |= cv2.dilate(part.astype(np.uint8), k) * rest > 0
    return out


def _night_sky(d: np.ndarray) -> np.ndarray | None:
    """The sky of a dark photo: brighter than the land under it, even apart from the stars."""
    y = d @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    if np.median(y) > 0.3:
        return None
    row, change, _ = skyline(d)
    above = np.arange(y.shape[0])[:, None] < row[None]
    if change < 0.4 or not 0.1 < above.mean() < 0.95:
        return None
    # without the stars nothing in it has an edge; a room or a street does
    calm = cv2.medianBlur((np.clip(y, 0, 1) * 255).astype(np.uint8), 7).astype(np.float32) / 255
    inner = cv2.erode(above.astype(np.uint8), np.ones((9, 9), np.uint8),
                      borderType=cv2.BORDER_REPLICATE) > 0
    if not inner.any() or np.median(calm[inner]) < 1.5 * np.median(calm[~above]):
        return None
    edges = _range(calm, 5)[inner] / np.maximum(calm[inner], 0.05)
    return above if np.percentile(edges, 97) < 0.35 else None


def sky_rule(img: np.ndarray, side: int = SIDE) -> np.ndarray:
    """Sky mask without a model, at most `side` px (0..1; all 0 when there is none)."""
    d = _display(np.asarray(img, np.float32), side)
    like = likeness(d)
    h, w = like.shape
    mask = _by_likeness(d, like)
    if mask is not None:
        mask = _fill_to_skyline(_dark_clouds(mask, d), d)
    else:
        mask = _night_sky(d)
    if mask is None:
        return np.zeros((h, w), np.float32)
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7)


def _by_likeness(d: np.ndarray, like: np.ndarray) -> np.ndarray | None:
    h, w = like.shape
    seed = _from_top(like > 0.5)
    if seed.mean() < MIN_SHARE:
        return None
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
    return mask if _plausible(mask, d, like) else None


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
    clouds = _dark_clouds(low, d) & ~low
    if clouds.any():
        taken |= cv2.resize(clouds.astype(np.float32), (sw, sh),
                            interpolation=cv2.INTER_LINEAR) > 0.5
        taken = cv2.morphologyEx(taken.astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((5, 5), np.uint8)) > 0
    out = segment._tidy(taken.astype(np.uint8), [])
    return segment.full_size(out.astype(np.float32), img)
