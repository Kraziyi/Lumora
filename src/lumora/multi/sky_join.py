"""A star-registered sky joined to a foreground that was shot on its own.

The sky stack (tracked, or registered on the stars) has round stars, but the land in it is
smeared, and the smear reaches above the ridge: pasted along the skyline it leaves a dark or
bright ghost there. The foreground (long exposure, focus stack, HDR merge) has the sharp land
and, behind it, its own trailed sky. Joining them takes four measurements:

- `locate`: how far the camera had moved between the two, from the ridge the two share;
- `refine_skyline`: the sky mask of the foreground made exact to the pixel, trees included;
- `clean_near_ridge`: how much smeared land every sky pixel holds. The sky's own background
  is continued down to the ridge (with the help of the foreground's sky when that predicts
  the sky further up better), and the light the land hid is given back to the stars;
- `match_ev`: the exposure difference, from the same piece of sky in both.

Edge pixels are part land, part old sky: the old sky is taken out before the new one goes in,
so branches and ridges carry no rim. Away from the skyline the land is returned bit for bit.
Everything is linear light. Which sky level looks right, where the sky sits and where the
skyline runs when it is not found are decisions (lumora.ai.sky_join).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from lumora.core.color import luminance

WORK_SIDE = 1024  # long side of the copies on which smooth things are measured
MAX_REACH = 0.12  # of the long side: how far above the ridge smeared land is looked for
CLEAN = 0.03  # less land than this in a pixel does not show
MIN_SCORE = 0.55  # correlation with the ridge below which the sky stays where it was
MIN_CONTRAST = 0.2  # land and sky closer than this cannot be told apart by brightness
MAX_BOOST = 3.0  # of the stars seen through smeared land (their noise grows alike)


def _fill(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    from lumora.multi.panorama import _fill_holes

    if img.ndim == 2:
        return _fill_holes(np.dstack([img, img]), valid)[..., 0]
    return _fill_holes(img, valid)


def _resize(img: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    h, w = shape[:2]
    if img.shape[:2] == (h, w):
        return img
    how = cv2.INTER_AREA if h < img.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=how)


def _work_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    s = min(1.0, WORK_SIDE / max(shape[:2]))
    return max(8, round(shape[0] * s)), max(8, round(shape[1] * s))


def _smooth(img: np.ndarray, use: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Background without stars, from the pixels of `use` only."""
    x = _fill(np.maximum(img, 0).astype(np.float32), use)
    return cv2.GaussianBlur(cv2.medianBlur(x, 5), (0, 0), sigma)


def _distance(on: np.ndarray) -> np.ndarray:
    """Distance of every `on` pixel to the nearest other one."""
    if on.all():
        return np.full(on.shape, np.inf, np.float32)
    return cv2.distanceTransform(on.astype(np.uint8), cv2.DIST_L2, 5)


# ---- where the sky sits -------------------------------------------------------------------

def locate(sky: np.ndarray, ground: np.ndarray, ground_sky: np.ndarray, max_move: float = 0.3
           ) -> tuple[np.ndarray, dict[str, float]]:
    """2x3 warp from foreground to sky-stack coordinates (use with WARP_INVERSE_MAP), found
    by laying the foreground's skyline on the smeared one, and {score, moved_px, ok}.
    `ground_sky`: the foreground's sky (H x W). Two views of the skyline are tried, how the
    foreground looks there and its plain outline (for land lit differently in the two).

    The smear is as wide to one side as to the other when the reference frame was taken in
    the middle of the sequence. No common ridge: the identity, ok = 0."""
    h, w = ground_sky.shape
    s = min(1.0, 640 / max(h, w))
    size = (max(8, round(h * s)), max(8, round(w * s)))
    m = _resize(ground_sky.astype(np.float32), size)
    still = np.float32([[1, 0, 0], [0, 1, 0]])
    on = m > 0.5
    if on.all() or not on.any():
        return still, {"score": 0.0, "moved_px": 0.0, "ok": 0}
    y = _outline(sky, size)
    reach = 0.06 * max(size)
    near = np.where(on, _distance(on), _distance(~on)) <= reach
    found = [_lay_on(t, y, near, max_move) for t in (
        _outline(ground, size), cv2.GaussianBlur(m, (0, 0), reach / 4))]
    warp, top = max(found, key=lambda f: f[1])
    if top < MIN_SCORE:
        return still, {"score": round(top, 3), "moved_px": 0.0, "ok": 0}
    warp[:, 2] /= s
    corners = np.float32([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]])
    moved = float(np.abs(corners @ warp.T - corners[:, :2]).max())
    if moved < 1.5 / s:  # less than the measurement can tell
        warp, moved = still, 0.0
    return warp, {"score": round(top, 3), "moved_px": round(moved, 1), "ok": 1}


def _outline(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Star-free brightness, soft enough that a sharp and a smeared ridge look alike."""
    y = cv2.medianBlur(_resize(luminance(img).astype(np.float32), size), 5)
    y = np.sqrt(np.clip(y / max(float(np.percentile(y, 95)), 1e-9), 0, 1)).astype(np.float32)
    return cv2.GaussianBlur(y, (0, 0), max(size) / 200)


def _lay_on(shape: np.ndarray, y: np.ndarray, near: np.ndarray, max_move: float
            ) -> tuple[np.ndarray, float]:
    """Best shift (then shift and rotation) of `shape` on `y`, compared where `near`."""
    size = shape.shape
    py, px = round(max_move * size[0]), round(max_move * size[1])
    field_ = cv2.copyMakeBorder(y, py, py, px, px, cv2.BORDER_REPLICATE)
    inside = cv2.copyMakeBorder(np.ones(size, np.float32), py, py, px, px, cv2.BORDER_CONSTANT)
    where = near.astype(np.float32)
    score = np.abs(cv2.matchTemplate(field_, shape, cv2.TM_CCOEFF_NORMED, mask=where))
    # what the sky stack does not show cannot vote for a position
    seen = cv2.matchTemplate(inside, where, cv2.TM_CCORR) / max(float(where.sum()), 1)
    score[~np.isfinite(score) | (seen < 0.6)] = 0
    yy, xx = np.mgrid[-py:py + 1, -px:px + 1]
    # a straight horizon fits everywhere along itself: the smaller move wins
    dy, dx = np.unravel_index(int(np.argmax(score - 0.05 * np.hypot(yy, xx) / max(size))),
                              score.shape)
    warp = np.float32([[1, 0, dx - px], [0, 1, dy - py]])
    if score[py, px] > score[dy, dx] - 0.002:
        warp = np.float32([[1, 0, 0], [0, 1, 0]])
    top = _corr(shape, y, warp, near)
    try:
        _, fine = cv2.findTransformECC(shape * (1 if top >= 0 else -1), y, warp.copy(),
                                       cv2.MOTION_EUCLIDEAN,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200,
                                        1e-6), near.astype(np.uint8), 1)
        turned = abs(np.degrees(np.arctan2(fine[1, 0], fine[0, 0])))
        corner = np.float32([[size[1] / 2, size[0] / 2, 1]])
        apart = float(np.abs(corner @ (fine - warp).T).max())
        cc = _corr(shape, y, fine, near)
        if abs(cc) > abs(top) and turned < 5 and apart < 0.05 * max(size):
            warp, top = fine.astype(np.float32), cc
    except cv2.error:
        pass
    return warp, abs(top)


def _corr(a: np.ndarray, b: np.ndarray, warp: np.ndarray, where: np.ndarray) -> float:
    moved = cv2.warpAffine(b, warp, a.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    c = float(np.corrcoef(a[where], moved[where])[0, 1])
    return c if np.isfinite(c) else 0.0


def shift_warp(dx: float, dy: float) -> np.ndarray:
    """The warp that moves the sky `dx` px to the right and `dy` px down."""
    return np.float32([[1, 0, -dx], [0, 1, -dy]])


# ---- the exact skyline ----------------------------------------------------------------------

@dataclass
class Skyline:
    sky: np.ndarray  # H x W bool: the foreground's sky, exact to the pixel
    alpha: np.ndarray  # H x W 0..1: share of sky in every pixel
    behind: np.ndarray  # H x W x 3: the foreground's own sky without stars
    land: np.ndarray  # H x W x 3: smooth land level next to the skyline
    occluder_pct: float


def refine_skyline(ground: np.ndarray, sky_mask: np.ndarray, search: float = 0.15) -> Skyline:
    """The skyline of a sharp foreground: a rough mask corrected by brightness on both sides
    of its edge, and everything standing on the land against the sky (trees, poles)."""
    h, w = sky_mask.shape
    g = np.maximum(ground, 0).astype(np.float32)
    y = luminance(g).astype(np.float32)
    first = sky_mask > 0.5
    small = _work_shape(ground.shape)
    f = max(h, w) / max(small)
    gs = _resize(g, small)
    sky = first
    margin = max(3.0, 0.008 * max(small))
    # once more from the better outline: a peak above the rough mask had coloured the sky
    for _ in range(2):
        ms = _resize(sky.astype(np.float32), small)
        behind = _smooth(gs, _distance(ms > 0.99) > margin)
        land = _smooth(gs, _distance(ms < 0.01) > margin, 0.016 * max(small))
        y_sky = _resize(luminance(behind), (h, w)).astype(np.float32)
        y_land = _resize(luminance(land), (h, w)).astype(np.float32)
        gap = y_sky - y_land
        tell = np.abs(gap) > MIN_CONTRAST * np.maximum(np.maximum(y_sky, y_land), 1e-9)
        raw = np.where(tell, (y - y_land) / np.where(tell, gap, 1), first).astype(np.float32)
        sky, occ = _split(raw, tell, first, search * h)
    # soft edge: pixels that are part land and part sky
    rim = max(1.5, 0.75 * f)
    inner, outer = _distance(sky), _distance(~sky)
    near = np.where(sky, inner, outer) <= rim + 0.5
    hard = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 0.6)
    own = np.clip(np.where(tell, raw, hard), 0, 1)
    alpha = np.where(near, own, sky).astype(np.float32)
    # meets 1 in the sky and 0 on the land without a step
    t = np.clip(np.where(sky, inner, -outer) / rim, -1, 1)
    alpha = np.where(near, np.where(t > 0, alpha + (1 - alpha) * t**2, alpha * (1 - t**2)),
                     alpha).astype(np.float32)
    return Skyline(sky, alpha, _resize(behind, (h, w)), _resize(land, (h, w)),
                   round(100 * float(occ.mean()), 3))


def _split(raw: np.ndarray, tell: np.ndarray, rough: np.ndarray, search_px: float
           ) -> tuple[np.ndarray, np.ndarray]:
    """(sky, what stands on the land against the sky), both bool, from the brightness `raw`
    (0 = land, 1 = sky) where it can `tell`, and the rough mask elsewhere."""
    edge = np.where(rough, _distance(rough), _distance(~rough))
    reach = max(4.0, 0.015 * max(rough.shape))
    zone = edge <= reach
    like = _calm(raw, rough, edge, reach)
    sky = np.where(zone & tell, like > 0.5, rough)
    # only what hangs together with the sky is sky, with the land is land
    sky = _attached(sky, rough & ~zone)
    sky = ~_attached(~sky, ~rough & ~zone)
    # trees and poles stand on the land; dark specks in the sky do not
    occ = sky & tell & (like < 0.5) & (_distance(sky) <= search_px)
    occ &= _attached(occ | ~sky, ~sky)
    return sky & ~occ, occ


def _calm(like: np.ndarray, rough: np.ndarray, edge: np.ndarray, reach: float) -> np.ndarray:
    """`like` (0 = land, 1 = sky) without star trails, lamps and grain. Lit rock can be as dark
    as the sky in places: the median grows until sure land no longer looks like sky."""
    x = (np.clip(like, -0.5, 1.5) * 127 + 64).astype(np.uint8)
    sure = ~rough & (edge > reach) & (edge <= 4 * reach)
    for k in (3, 5, 9, 15, 25):
        out = cv2.medianBlur(x, k)
        if not sure.any() or float((out[sure] > 127).mean()) < 0.03 or k > max(x.shape) / 40:
            break
    return (out.astype(np.float32) - 64) / 127


def _attached(on: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """The connected parts of `on` that hold a seed (all of it without seeds)."""
    if not (on & seeds).any():
        return on
    _, lab = cv2.connectedComponents(on.astype(np.uint8), connectivity=4)
    keep = np.unique(lab[on & seeds])
    return np.isin(lab, keep[keep > 0])


# ---- smeared land above the ridge ------------------------------------------------------------

def _trend(field_: np.ndarray, known: np.ndarray, degree: int) -> np.ndarray:
    """`field_` (H x W x C) continued smoothly from `known` to everywhere: a low polynomial
    carries the slope on, what it misses is filled in from the nearest known pixels."""
    h, w = known.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy, xx = yy / h - 0.5, xx / w - 0.5
    terms = [np.ones_like(xx), xx, yy]
    if degree > 1:
        terms += [xx * xx, xx * yy, yy * yy]
    basis = np.stack(terms, axis=-1)
    at = np.flatnonzero(known)
    at = at[:: max(1, len(at) // 20000)]
    a, b = basis.reshape(-1, len(terms))[at], field_.reshape(h * w, -1)[at]
    weight = np.ones(len(at), np.float32)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(a * weight[:, None], b * weight[:, None], rcond=None)
        miss = np.abs(a @ coef - b).max(axis=1)
        weight = 1 / np.maximum(1, miss / max(1.5 * float(np.median(miss)), 1e-6))
    fit = (basis @ coef).reshape(field_.shape).astype(np.float32)
    rest = _fill((field_ - fit).astype(np.float32), known)
    return fit + np.where(known[..., None], rest, cv2.GaussianBlur(rest, (0, 0), max(h, w) / 60))


def _drawn_out(rest: np.ndarray, where: np.ndarray, step: int = 1, turns: int = 12
               ) -> np.ndarray:
    """The part of `rest` (H x W x 3) that runs on along a line, in the pixels `where`: the
    median along the direction in which it is strongest (15 pixels, `step` apart). A star is
    shorter than half of any line through it, so nothing of it is found."""
    h, w = where.shape
    out = np.zeros_like(rest)
    found = np.flatnonzero(where)
    flat = cv2.GaussianBlur(rest, (0, 0), 0.6 * step).reshape(h * w, 3)
    y, along = luminance(flat[None])[0].astype(np.float32), step * np.arange(-7, 8)
    ways = [(np.round(along * np.sin(t)).astype(int), np.round(along * np.cos(t)).astype(int))
            for t in np.pi * np.arange(turns) / turns]
    dy, dx = np.array([d[0] for d in ways]), np.array([d[1] for d in ways])

    def line(yy: np.ndarray, xx: np.ndarray, i: Any) -> np.ndarray:
        return (np.clip(yy[:, None] + dy[i], 0, h - 1) * w
                + np.clip(xx[:, None] + dx[i], 0, w - 1))

    for at in np.array_split(found, len(found) // 200_000 + 1):  # memory
        yy, xx = np.divmod(at, w)
        best, way = np.zeros(len(at), np.float32), np.zeros(len(at), int)
        for i in range(turns):
            mid = np.partition(y[line(yy, xx, i)], 7, axis=1)[:, 7]
            more = np.abs(mid) > np.abs(best)
            best[more], way[more] = mid[more], i
        out.reshape(h * w, 3)[at] = np.partition(flat[line(yy, xx, way)], 7, axis=1)[:, 7]
    return out


def _extent(dirty: np.ndarray, away: np.ndarray, m: np.ndarray, limit: float) -> float:
    """How far from the ridge the land reaches: the distance at which the share of dirty
    pixels has come down to what it is far away (errors of the background, not land)."""
    ring = np.minimum(away[m], 1e6).astype(int)
    n = np.bincount(ring, minlength=int(limit) + 1)[:int(limit) + 1]
    part = np.bincount(ring, dirty[m], minlength=int(limit) + 1)[:int(limit) + 1] / np.maximum(
        n, 1)
    part = np.convolve(np.pad(part, 1, mode="edge"), np.ones(3) / 3, "valid")
    base = float(np.median(part[int(0.6 * limit):]))
    clean = np.flatnonzero((part <= base + 0.03) & (n > 0))
    end = int(clean[0]) if len(clean) else int(limit)
    return 0.0 if end <= 2 else 1.1 * end + 2


@dataclass
class Clean:
    sky: np.ndarray  # H x W x 3
    report: dict[str, Any] = field(default_factory=dict)


def clean_near_ridge(sky: np.ndarray, line: Skyline, valid: np.ndarray) -> Clean:
    """The placed sky stack without the smeared land above the foreground's ridge.

    `share` of land in a pixel is read from the background: b = (1 - share) * sky + share *
    land. The background is replaced by the continued one, and the detail above it (stars)
    divided by the share of the time the sky was seen."""
    h, w = line.sky.shape
    small = _work_shape(sky.shape)
    ok = _resize(valid.astype(np.float32), small) > 0.99
    m = (_resize(line.sky.astype(np.float32), small) > 0.99) & ok
    ss = _resize(np.maximum(sky, 0).astype(np.float32), small)
    away = _distance(_resize(line.sky.astype(np.float32), small) > 0.99)
    # the smear runs on across the ridge, so its background is read on both sides of it
    bg = _smooth(ss, ok, 1.0)
    # smoothing rounds off the bend where the smear begins and its streaks, which would then
    # pass for stars and be made brighter: a pale line along the ridge
    near = ok & (away <= MAX_REACH * max(small)) & (_distance(~(away > 0)) <= 8)
    for _ in range(2):
        bg = np.maximum(bg + _drawn_out(np.where(ok[..., None], ss - bg, 0).astype(
            np.float32), near), 0)
    fore = _resize(line.behind, small).astype(np.float32)
    eps = 1e-3 * float(np.median(luminance(bg)[m])) + 1e-9
    log_bg = np.log(bg + eps)
    log_ratio = log_bg - np.log(np.maximum(fore, 0) + eps)
    below = (_resize(line.sky.astype(np.float32), small) < 0.01) & ok
    land = _smooth(ss, below, 4.0) if below.sum() > 50 else np.zeros_like(bg)

    def continued(known: np.ndarray, how: str) -> np.ndarray:
        if how == "foreground":
            return np.exp(_trend(log_ratio, known, 1) + log_bg - log_ratio)
        return np.exp(_trend(log_bg, known, 2))

    def best(limit: float) -> tuple[str, float]:
        """What predicts a strip of untouched sky better from the sky above it?"""
        known, strip = m & (away > 2 * limit), m & (away > limit) & (away <= 2 * limit)
        if known.sum() < 500 or strip.sum() < 100:
            return "own sky", float("nan")
        miss = {how: float(np.median(np.abs(continued(known, how) / (bg + eps) - 1)[strip]))
                for how in ("foreground", "own sky")}
        how = min(miss, key=miss.get)
        return how, miss[how]

    farthest = float(away[m].max()) if m.any() else 0.0
    if not np.isfinite(farthest):
        return Clean(sky, {"reach_px": 0, "filled_pct": 0.0})
    limit = min(MAX_REACH * max(small), 0.4 * farthest)
    reach, share, target, how, err = limit, None, bg, "own sky", 0.0
    for _ in range(3):
        how, err = best(reach)
        target = continued(m & (away > reach), how)
        diff, room = luminance(target - bg), luminance(target - land)
        tell = np.abs(room) > MIN_CONTRAST * luminance(target)
        share = np.where(tell, diff / np.where(tell, room, 1), 0).astype(np.float32)
        share = np.clip(cv2.GaussianBlur(share, (0, 0), 1.0), 0, 1) * m
        floor = max(CLEAN, 1.5 * err if np.isfinite(err) else 0)
        new = min(limit, _extent(share > floor, away, m, limit))
        if new == 0 or abs(new - reach) < 2:
            reach = new
            break
        reach = new
    f = max(h, w) / max(small)
    report = {"reach_px": round(reach * f), "background_from": how,
              "background_error_pct": round(100 * err, 1) if np.isfinite(err) else None}
    if reach == 0:
        return Clean(sky, {**report, "filled_pct": 0.0})
    ramp = np.clip((1.4 * reach - away) / (0.4 * reach), 0, 1)
    ramp = (ramp * ramp * (3 - 2 * ramp)).astype(np.float32)
    seen = 1 - share * ramp
    lost = seen < 0.15  # land nearly all the time: no stars to bring back
    boost = np.minimum(1 / np.maximum(seen, 0.05), MAX_BOOST) * np.clip((seen - 0.05) / 0.2, 0, 1)
    # bright land leaves its own streaks in the smear, which must not pass for stars
    streaks = np.clip(luminance(land) / np.maximum(luminance(target), 1e-9) - 0.3, 0, 1)
    boost = boost * (1 - streaks) + np.clip(1 - 2 * share * ramp, 0, 1) * streaks
    boost = np.where(ramp > 0, boost, 1).astype(np.float32)
    # values under the land are never shown but are interpolated from at the edge
    use = m & ok
    boost, new_bg = _fill(boost, use), _fill(bg + (target - bg) * ramp[..., None], use)
    old_bg = _fill(bg, ok)
    active = _resize(cv2.dilate((ramp > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
                     .astype(np.float32), (h, w)) > 0
    b = _resize(boost, (h, w))[..., None]
    detail = np.where(active[..., None], sky - _resize(old_bg.astype(np.float32), (h, w)), 0)
    # the edges of the smear are sharper than the work copy: take what is left of them out too
    smeared = cv2.dilate((share * ramp > CLEAN).astype(np.uint8), np.ones((5, 5), np.uint8))
    smeared = _resize(cv2.GaussianBlur(smeared.astype(np.float32), (0, 0), 1.5), (h, w))
    smeared = smeared * (line.sky | (line.alpha > 0))
    detail = detail.astype(np.float32)
    for _ in range(2):  # the second time for thin lines, which the first only thins
        detail -= _drawn_out(detail, smeared > 0.01, int(np.clip(round(f), 1, 3)), 24
                             ) * smeared[..., None]
    out = _resize(new_bg.astype(np.float32), (h, w)) + detail * b
    out = np.where(active[..., None], np.maximum(out, 0), sky).astype(np.float32)
    report["filled_pct"] = round(100 * float((lost & m).sum() / max(m.sum(), 1)), 2)
    return Clean(out, report)


# ---- level and join -----------------------------------------------------------------------------

def match_gain(sky: np.ndarray, line: Skyline, valid: np.ndarray, reach_px: float
               ) -> tuple[np.ndarray, float]:
    """Gain per channel that brings the sky stack to the foreground's own sky, compared in
    the sky nearest to the ridge that holds no smeared land, and the spread of that ratio."""
    small = _work_shape(sky.shape)
    f = max(sky.shape[:2]) / max(small)
    m = (_resize(line.sky.astype(np.float32), small) > 0.99) & \
        (_resize(valid.astype(np.float32), small) > 0.99)
    away = _distance(_resize(line.sky.astype(np.float32), small) > 0.99)
    start = 1.4 * reach_px / f + 2
    band = m & (away > start) & (away <= start + 0.15 * max(small))
    if band.sum() < 100:
        band = m
    a = _smooth(_resize(sky.astype(np.float32), small), m)[band]
    b = _resize(line.behind, small)[band]
    ratio = luminance(b) / np.maximum(luminance(a), 1e-9)
    q1, q2, q3 = np.percentile(ratio, [25, 50, 75])
    return (np.median(b / np.maximum(a, 1e-9), axis=0).astype(np.float32),
            float((q3 - q1) / max(q2, 1e-9)))


def place(sky: np.ndarray, warp: np.ndarray, shape: tuple[int, int]
          ) -> tuple[np.ndarray, np.ndarray]:
    """The sky stack on the foreground's pixels, and where it has any (bool)."""
    h, w = shape
    if sky.shape[:2] == (h, w) and np.array_equal(warp, np.float32([[1, 0, 0], [0, 1, 0]])):
        return sky.astype(np.float32, copy=False), np.ones((h, w), bool)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    out = cv2.warpAffine(sky.astype(np.float32, copy=False), warp, (w, h), flags=flags,
                         borderMode=cv2.BORDER_REPLICATE)
    there = cv2.warpAffine(np.ones(sky.shape[:2], np.float32), warp, (w, h), flags=flags)
    return out, there > 0.999


def join(sky: np.ndarray, ground: np.ndarray, sky_mask: np.ndarray,
         warp: np.ndarray | None = None, sky_ev: float = 0.0, match_colour: bool = False,
         crop: bool = True) -> dict[str, Any]:
    """{'image', 'matte' (share of the new sky per pixel), 'report'}.

    sky_mask: rough sky of `ground` (H x W, 0..1). warp: from `locate` (default) or
    `shift_warp`. sky_ev: brightness of the sky against the foreground's own sky. crop: cut
    off where the moved sky does not reach."""
    line = refine_skyline(ground, sky_mask)
    where: dict[str, Any] = {}
    if warp is None:
        warp, where = locate(sky, ground, line.sky)
    placed, valid = place(sky, warp, ground.shape[:2])
    clean = clean_near_ridge(placed, line, valid)
    gains, spread = match_gain(clean.sky, line, valid, clean.report["reach_px"])
    level = float(luminance(gains[None, None])[0, 0])
    k = (gains if match_colour else np.float32([level] * 3)) * 2.0**sky_ev
    new = clean.sky * k
    centre = warp @ np.float32([ground.shape[1] / 2, ground.shape[0] / 2, 1])
    where["shift_px"] = [round(float(centre[0]) - ground.shape[1] / 2, 1),
                         round(float(centre[1]) - ground.shape[0] / 2, 1)]
    a = line.alpha[..., None]
    # the land's own light in an edge pixel: what is left without the old sky behind it; on
    # the sky side no brighter than land is, or trails of the old stars would show
    cap = np.where(line.sky[..., None], 1.5 * np.maximum(line.land, 0) + 1e-6, np.inf)
    own = np.clip((ground - a * line.behind) / np.maximum(1 - a, 0.05), 0, cap)
    out = np.where(a <= 0, ground, np.where(a >= 1, new, a * new + (1 - a) * own))
    bare = line.sky & ~valid
    if bare.any():  # the foreground's own sky where the stack has none
        out = np.where(bare[..., None], ground, out)
    matte = np.where(bare, 0, line.alpha).astype(np.float32)
    report = {**where, "match_ev": round(float(np.log2(max(level, 1e-9))), 2),
              "match_spread_pct": round(100 * spread, 1),
              "colour_gains": [round(float(g / level), 3) for g in gains],
              "occluder_pct": line.occluder_pct, **clean.report,
              "uncovered_pct": round(100 * float(bare.mean()), 2)}
    out = out.astype(np.float32)
    if crop and bare.any():
        from lumora.multi.panorama import largest_valid_rect

        x0, y0, x1, y1 = largest_valid_rect((~bare).astype(np.float32))
        x1, y1 = min(x1, out.shape[1]), min(y1, out.shape[0])
        out, matte = out[y0:y1, x0:x1], matte[y0:y1, x0:x1]
        report["crop"] = [x0, y0, x1, y1]
    return {"image": out, "matte": matte, "report": report}
