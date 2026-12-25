"""Where is the sky? (#124, #10)

`likeness` says per pixel how much a small copy looks like sky: blue, or bright against the
rest of the photo; not green; without fine texture. Two ways to turn that into a mask:

- with the weights of lumora.masks.segment cached, points along the top edge and deeper in
  the photo are cut out one by one. The pieces that look like sky are joined; if several
  guesses agree on one shape that spans the top and is smoother than the rest, that is the
  sky whatever its colour (storm clouds, sunset, stars). Hills in the haze look like sky and
  are cut off again where sure guesses stop at their ridge (`_above_ridge`);
- otherwise GrabCut, seeded by the likeness, keeps what is connected to the top edge. Dark
  clouds and night skies are neither blue nor bright and are not found this way.

A mask found by its colour must be believable (`_plausible`): reach the top edge, not be green or
dull, and hold most of the sky-like pixels. A bird before leaves or a wall has no sky.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.io import to_display

SIDE = 256
MIN_SHARE = 0.02
TOP_POINTS = (0.06, 0.2, 0.35, 0.5, 0.65, 0.8, 0.94)
DEEP_POINTS = [(x, y) for y in (0.2, 0.35, 0.5) for x in (0.2, 0.5, 0.8)]
AGREE = 3  # guesses that must show the same shape
# A guess that stops higher up shows hills in the sky. Chosen on 276 labelled photos (COCO
# val2017): clouds are cut off by few, unsure guesses, along a soft or torn edge.
RIDGE_RATING = 0.8
RIDGE_SUPPORT = 0.8  # against the guesses for the larger shape
RIDGE_SURER = 0.03  # by so much the model must prefer the shape without the hills
CLOUD_RELIEF = 25.0  # Lab lightness from the shade to the light of a cloud; haze is even
RIDGE_STEP = 2.0  # Lab difference that four fifths of the ridge line show
RIDGE_FAR_SURER, RIDGE_FAINT = 0.15, 1.0  # so much surer guesses need only this difference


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
    mask = _by_likeness(d, like)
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


def _by_points(small: np.ndarray, d: np.ndarray, like: np.ndarray) -> tuple[np.ndarray | None,
                                                                           list]:
    """(union of the pieces under points along the top edge that look like sky, every guess
    of the model as (mask, its own rating))."""
    from lumora.masks import segment

    h, w = like.shape
    sh, sw = small.shape[:2]
    taken, guesses = np.zeros((sh, sw), bool), []

    def ask(x: float, y: float) -> list[np.ndarray]:
        logits, rating = segment._candidates(small, np.array([[x * sw, y * sh]]), np.array([1]))
        masks = [_solid(m) for m in logits]
        guesses.extend(zip(masks, map(float, rating), strict=False))
        return masks

    for x in TOP_POINTS:
        # the most sky-like height near the top edge in this column
        col = like[:max(3, h // 8), int(x * w)]
        found = col.max() >= 0.3
        py = (int(col.argmax()) + 0.5) / h if found else 0.05
        if found and taken[int(py * sh), int(x * sw)]:
            continue
        best, top = None, 0.0
        for m in ask(x, py):
            low = _small(m, w, h)
            gain = _gain(low, like)
            if found and gain > top and _plausible(low, d, like):
                best, top = m, gain
        if best is not None:
            taken |= best
    for x, y in DEEP_POINTS:
        ask(x, y)
    return (_join(taken, like) if taken.any() else None), guesses


def _small(mask: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5


def _texture(y: np.ndarray) -> np.ndarray:
    """Fine contrast relative to the brightness around it."""
    mean = cv2.blur(y, (5, 5))
    std = np.sqrt(np.maximum(cv2.blur(y * y, (5, 5)) - mean * mean, 0))
    return cv2.GaussianBlur(std / np.maximum(mean, 0.04), (0, 0), 1.5)


def _by_shape(guesses: list, d: np.ndarray) -> np.ndarray | None:
    """The sky as the shape most guesses agree on, whatever its colour: storm clouds, sunset,
    stars. It spans the top edge, reaches down without gaps, stops above the lower edge and
    is smoother than the rest, or far brighter (stars)."""
    h, w = d.shape[:2]
    y = d @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    texture = _texture(y)
    fit = []
    for m, rating in guesses:
        low = _small(m, w, h)
        if not 0.08 < low.mean() < 0.95 or low[:3].any(axis=0).mean() < 0.8 or \
                low[-3:].mean() > 0.05 or rating < 0.3:
            continue
        hangs = np.cumsum(low[::-1], axis=0)[::-1] > 0  # everything with sky below it
        smoother = np.median(texture[~low]) > 1.4 * np.median(texture[low])
        # stars are rough against black land, which they outshine by far
        night = np.median(y[~low]) < 0.3 * np.median(y[low])
        if low.sum() < 0.85 * hangs.sum() or not (smoother or night):
            continue
        fit.append((m, low, rating))
    if len(fit) < AGREE:
        return None
    best, friends = 0.0, []
    for _, a, _ in fit:
        group = [c for c in fit if (a & c[1]).sum() > 0.85 * (a | c[1]).sum()]
        worth = sum(c[2] for c in group) * a.mean()
        if worth > best:
            best, friends = worth, group
    if len(friends) < AGREE:
        return None
    total = sum(c[2] for c in friends)
    vote = sum(c[0].astype(np.float32) * c[2] for c in friends) / total
    shape = _from_top(_without_specks(_fill_gaps(_without_specks(vote > 0.5), d)))
    # it ends at a horizon; the wall behind a person runs down past them
    cols = shape.any(axis=0)
    ends = 1 - shape[::-1, cols].argmax(axis=0) / shape.shape[0]
    first, last = np.percentile(ends, [5, 95])
    return shape if last < 0.93 and last - first < 0.5 else None


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def _ends_at_a_line(sky: np.ndarray, rest: np.ndarray, lab: np.ndarray,
                    step: float = RIDGE_STEP) -> bool:
    """Whether the colour changes by `step` along the lower edge of `sky`, where `rest`
    follows."""
    h, w = sky.shape
    steps = []
    for x in np.where(sky.any(axis=0))[0]:
        low = h - 1 - int(sky[::-1, x].argmax())
        if low + 4 < h and low >= 2 and rest[low + 1:low + 4, x].sum() >= 2:
            steps.append(np.linalg.norm(lab[low - 2:low + 1, x].mean(axis=0)
                                        - lab[low + 2:low + 5, x].mean(axis=0)))
    return len(steps) >= 0.1 * w and float(np.percentile(steps, 20)) > step


def _above_ridge(taken: np.ndarray, guesses: list, d: np.ndarray) -> np.ndarray:
    """`taken` without the hills under it: hazy or snowy, they look like sky, but guesses the
    model is sure of stop at their ridge. A dark cloud lying on the hills has a line above it
    too, but there the guesses that keep it in the sky are not worse."""
    h, w = d.shape[:2]
    whole = _small(taken, w, h)
    lows = [(m, _small(m, w, h), rating) for m, rating in guesses]

    def support(shape: np.ndarray) -> float:
        return sum(r for _, low, r in lows if _overlap(low, shape) > 0.85)

    def ratings(part: np.ndarray, rest: np.ndarray) -> tuple[list, list]:
        """Of the guesses that show the one shape or the other: those with `rest` in the sky,
        and those without"""
        keep, drop = [], []
        for _, low, r in lows:
            if max(_overlap(low, whole), _overlap(low, part)) > 0.85:
                (keep if (low & rest).sum() > 0.5 * rest.sum() else drop).append(r)
        return keep, drop

    def outvoted(keep: list, drop: list, rest: np.ndarray) -> bool:
        """Whether many more guesses have `rest` in the sky, and surer ones; when it has the
        light and shade of a cloud, several that are about as sure are enough"""
        if len(keep) < AGREE or not drop:
            return False
        ahead = np.mean(keep) - np.mean(drop)
        shade, light = np.percentile(lab[..., 0][rest], [5, 95])
        return sum(keep) > 1.5 * sum(drop) and ahead > 0 or \
            light - shade > CLOUD_RELIEF and ahead > -RIDGE_SURER

    lab = cv2.cvtColor(d, cv2.COLOR_RGB2LAB)
    needed, best, cut = RIDGE_SUPPORT * support(whole), 0.0, None
    clear = []
    for m, low, rating in lows:
        part = low & whole
        rest = whole & ~low
        if rating <= RIDGE_RATING or part.sum() < 0.93 * low.sum() or \
                part.mean() < MIN_SHARE or rest.mean() < MIN_SHARE or \
                part[:3].any(axis=0).mean() < 0.2:
            continue
        hangs = np.cumsum(part[::-1], axis=0)[::-1] > 0
        if (hangs & rest).sum() > 0.05 * rest.sum():
            continue  # it leaves out something in the sky, not under it
        keep, drop = ratings(part, rest)
        # snow in haze has nearly the colour of the sky, but there the model is not in doubt
        far_surer = min(len(keep), len(drop)) >= AGREE and \
            np.mean(drop) - np.mean(keep) > RIDGE_FAR_SURER
        votes = support(part)
        if not (far_surer or votes > max(needed, best)) or outvoted(keep, drop, rest) or \
                not _ends_at_a_line(part, rest, lab, RIDGE_FAINT if far_surer else RIDGE_STEP):
            continue
        if far_surer:
            clear.append((rating, m, part))
        else:
            best, cut = votes, m
    if clear:
        # the highest ridge, however many guesses stop at a line further down; of the guesses
        # that show it the surest
        top = min((part for _, _, part in clear), key=np.sum)
        cut = max((c for c in clear if _overlap(c[2], top) > 0.9), key=lambda c: c[0])[1]
    return taken if cut is None else taken & cut


def _without_specks(mask: np.ndarray) -> np.ndarray:
    """`mask` without single pixels and thin lines that stand apart from its solid parts."""
    k = np.ones((5, 5), np.uint8)
    core = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k,
                            borderType=cv2.BORDER_REPLICATE)
    return mask & (cv2.dilate(core, k) > 0)


def _fill_gaps(mask: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Bright breaks in the clouds are sky too; dark things in front of the sky are not."""
    sh, sw = mask.shape
    h, w = d.shape[:2]
    y = cv2.resize(d @ np.array([0.2126, 0.7152, 0.0722], np.float32), (sw, sh))
    hangs = np.cumsum(mask[::-1], axis=0)[::-1] > 0
    n, lab, _, _ = cv2.connectedComponentsWithStats((hangs & ~mask).astype(np.uint8),
                                                    connectivity=4)
    level = np.median(y[mask])
    out = mask.copy()
    for i in range(1, n):
        part = lab == i
        if np.median(y[part]) > level:
            out |= part
    return out


def sky_model(img: np.ndarray) -> np.ndarray | None:
    """Sky mask at the size of `img` from lumora.masks.segment, None when the model finds
    nothing that looks like sky or is shaped like one."""
    from lumora.masks import segment

    img = np.asarray(img, np.float32)
    d = _display(img)
    like = likeness(d)
    h, w = like.shape
    small = segment._shrink(img)
    taken, guesses = _by_points(small, d, like)
    if taken is not None and not _plausible(_small(taken, w, h), d, like):
        taken = None
    shaped = _by_shape(guesses, d)
    if shaped is not None and (taken is None or (shaped & taken).sum() > 0.9 * taken.sum()):
        taken = shaped
    if taken is None:
        return None
    taken = _above_ridge(taken, guesses, d)
    out = segment._tidy(taken.astype(np.uint8), [])
    return segment.full_size(out.astype(np.float32), img)


# ---- white ground under a white sky ------------------------------------------------------

GROUND_SIDE = 1024
GROUND_TEXTURE = 0.4  # log: how much more fine texture than the sky makes it ground
GROUND_SPAN = 0.9  # share of the columns whose lowest part must be ground
RIDGE_REACH = (24, 14)  # rows above and below the start of the texture to look for the ridge
RIDGE_BESIDE = 65  # columns: a bump narrower than this is no ridge
RIDGE_MOVE, RIDGE_COST = 12, 0.8  # rows the line may move per column, and the price of one
GRAIN_LEFT = 0.15  # of white noise after the coarser band
# How much rougher than the sky the cut part must be (`_relief`). On 336 labelled photos wrong
# cuts had 1.2 and 3.3, right ones 4.3 and more, but for two (2.4 and 2.8).
GROUND_RELIEF = 3.7


def without_ground(mask: np.ndarray, img: np.ndarray) -> np.ndarray:
    """`mask` cut off at the ground when it runs down to the bottom edge although the photo
    shows ground there: snow in fog, sand in a sandstorm, a salt flat. Sky and ground then
    have the same colour, and the model takes both as one piece.

    What still tells them apart is fine texture: air has none beyond the sensor's noise.
    The rough area that fills the bottom is the ground. A photo of nothing but sky (clouds, a
    bird) has no such line across the frame
    and keeps its mask, the same array."""
    h, w = mask.shape
    low = mask[-max(1, h // 50):] > 0.5
    if low.mean() < 0.4:
        return mask
    s = min(1.0, GROUND_SIDE / max(h, w))
    size = (max(32, round(w * s)), max(32, round(h * s)))
    y = luminance(cv2.resize(np.asarray(img, np.float32), size, interpolation=cv2.INTER_AREA))
    y = np.log(np.maximum(y, 1e-5)).astype(np.float32)
    fine = np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.5))
    t = np.log(cv2.GaussianBlur(fine, (0, 0), 4) + 1e-4)
    sh, sw = t.shape
    top = max(4, sh // 8)
    # dark parts are noisier: that is no texture
    t += 0.5 * np.minimum(cv2.GaussianBlur(y, (0, 0), 8) - float(np.median(y[:top])), 0)
    rough = t > float(np.median(t[:top])) + GROUND_TEXTURE
    # what hangs together with the ground at the bottom; dust and birds in the sky do not
    rough = cv2.morphologyEx(rough.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8),
                             borderType=cv2.BORDER_REPLICATE)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(rough)
    if n < 2:
        return mask
    main = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    ground = lab == main
    if ground[-max(1, sh // 50):].mean() < 0.5:
        return mask
    line = np.where(ground.any(axis=0), ground.argmax(axis=0), sh)
    if (line < 0.95 * sh).mean() < GROUND_SPAN or (line < 0.05 * sh).mean() > 0.5:
        return mask
    # things standing in front of the sky are cut out of `mask` already: behind them the
    # ground goes on from one side to the other
    things = cv2.dilate((cv2.resize(mask, size, interpolation=cv2.INTER_AREA) < 0.5
                         ).astype(np.uint8), np.ones((45, 45), np.uint8)) > 0
    x = np.arange(sw)
    free = ~things[np.minimum(line, sh - 1), x] & (line < sh)
    if free.mean() < 0.2:
        return mask
    edge = _ridge_line(y, np.interp(x, x[free], line[free]), free)
    if _relief(y, edge) < GROUND_RELIEF:
        return mask
    edge = cv2.resize(edge[None].astype(np.float32), (w, 1),
                      interpolation=cv2.INTER_LINEAR)[0] * (h / sh)
    soft = max(1.0, 1.5 * h / sh)
    air = np.clip((edge[None] - np.arange(h, dtype=np.float32)[:, None]) / soft + 0.5, 0, 1)
    return np.minimum(mask, air).astype(np.float32)


def _ridge_line(y: np.ndarray, near: np.ndarray, free: np.ndarray) -> np.ndarray:
    """The row of the ridge in each column: the path across the log lightness `y` that
    follows the strongest steps within RIDGE_REACH of `near`, where every row it moves up or
    down costs something. Where no step stands out, or a thing hides it (not `free`), the
    path runs on smoothly instead of jumping (#248)."""
    sh, sw = y.shape
    step = np.abs(cv2.Sobel(cv2.GaussianBlur(y, (0, 0), 1.5), cv2.CV_32F, 0, 1))
    step = cv2.blur(step, (9, 1))
    up, down = RIDGE_REACH
    rows = np.arange(sh)[:, None] - near[None]
    # texture above the ridge (blown sand) starts higher: look down as far as beside it
    beside = cv2.morphologyEx(near[None].astype(np.float32), cv2.MORPH_CLOSE,
                              np.ones((1, RIDGE_BESIDE), np.uint8),
                              borderType=cv2.BORDER_REPLICATE)
    inside = (rows >= -up) & (np.arange(sh)[:, None] <= beside + down)
    # a step counts by how far it stands out from what is usual there
    worth = step / (step + 2 * float(np.median(step[inside])) + 1e-6)
    worth = np.where(inside, worth * free[None], -1.0).astype(np.float32)
    moves = np.arange(-RIDGE_MOVE, RIDGE_MOVE + 1)
    best, came = worth[:, 0].copy(), np.zeros((sw, sh), np.int16)
    for c in range(1, sw):
        wide = np.pad(best, RIDGE_MOVE, constant_values=-np.inf)
        options = np.stack([wide[RIDGE_MOVE + m:RIDGE_MOVE + m + sh] - RIDGE_COST * abs(m)
                            for m in moves])
        pick = options.argmax(axis=0)
        came[c] = moves[pick]
        best = options[pick, np.arange(sh)] + worth[:, c]
    path = np.empty(sw, np.float32)
    at = int(best.argmax())
    for c in range(sw - 1, -1, -1):
        path[c] = at
        at += int(came[c, at])
    x = np.arange(sw)
    path = np.interp(x, x[free], path[free]).astype(np.float32)[None]
    return cv2.blur(path, (5, 1), borderType=cv2.BORDER_REPLICATE)[0]


def _relief(y: np.ndarray, edge: np.ndarray) -> float:
    """How much rougher the log lightness `y` is below the line `edge` than above it, at two
    scales multiplied. Blue sky under a smooth cloud has more grain, but no relief; ground
    has both."""
    below = np.arange(y.shape[0])[:, None] - edge[None]
    lower, upper = below > 12, below < -12  # the line may cut a corner
    if lower.sum() < 100 or upper.sum() < 100:
        return 0.0
    fine = np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.5))
    coarse = np.abs(cv2.GaussianBlur(y, (0, 0), 2) - cv2.GaussianBlur(y, (0, 0), 6))

    def rough(where: np.ndarray) -> float:
        grain, form = float(np.median(fine[where])), float(np.median(coarse[where]))
        # white noise leaves GRAIN_LEFT of itself at the coarser scale: that is no relief
        form = np.sqrt(max(form ** 2 - (GRAIN_LEFT * grain) ** 2, 0.0))
        # form counts for more: grain differs with colour and light
        return float(np.sqrt(grain + 1e-4) * (form + 1e-3))

    return rough(lower) / rough(upper)
