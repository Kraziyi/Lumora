"""Heal / remove: dust spots, wires, stray twigs (issue #126), and sensor dust detection.

A `HealSpot` is a spot (one point) or a stroke (a polyline), with a radius as a fraction of
the image width. Healing copies texture from a nearby source (given, or the best match
around the hole) and corrects it with a smooth membrane so its brightness and colour blend
into the surroundings, like a healing brush. It runs on the whole source image before the
tiled render (dust sits on the sensor, so before lens corrections), so tiles agree.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.params import HealSpot

__all__ = ["HealSpot", "heal", "detect_sensor_dust"]


def _hole(shape: tuple[int, int], pts: list[tuple[int, int]], r: int) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in pts:
        cv2.circle(m, p, r, 255, -1)
    for a, b in zip(pts, pts[1:], strict=False):
        cv2.line(m, a, b, 255, 2 * r + 1)
    return m


def _pieces(pts: list[tuple[int, int]], step: float) -> list[list[tuple[int, int]]]:
    """Cut a stroke into pieces of about `step` pixels; each is healed in turn, so a long
    wire can copy from the part already healed next to it."""
    if len(pts) == 1:
        return [pts]
    dense = []
    for a, b in zip(pts, pts[1:], strict=False):
        n = max(1, int(np.ceil(np.hypot(b[0] - a[0], b[1] - a[1]) / step)))
        dense += [(round(a[0] + (b[0] - a[0]) * i / n), round(a[1] + (b[1] - a[1]) * i / n))
                  for i in range(n)]
    dense.append(pts[-1])
    return [dense[i:i + 2] for i in range(len(dense) - 1)]


SOURCE_SPOT = 0.15  # log: a spot this deep in a source patch would be pasted with it
SOURCE_SPOT_CALM = 4.0  # ... or this many times what the skin round the hole holds
SOURCE_SPOTTY = 1.5  # a best source deeper than this times the ring's deepest grain is swapped
SOURCE_TIE = 1.5  # ... for the best-matching calm source within this of its match


def _best_offset(img: np.ndarray, hole: np.ndarray, box: tuple[int, int, int, int],
                 r: int, avoid: np.ndarray) -> tuple[int, int]:
    """Offset whose surroundings best match the hole's surroundings."""
    h, w = img.shape[:2]
    y0, y1, x0, x1 = box
    ring = cv2.dilate(hole[y0:y1, x0:x1], np.ones((2 * r + 1,) * 2, np.uint8)) > 0
    ring &= hole[y0:y1, x0:x1] == 0
    # compare shading and colour, not texture grain: copied texture is corrected only by
    # a smooth membrane, so the source must match the hole's low frequencies
    low = cv2.GaussianBlur(img, (0, 0), max(1.0, r / 2))
    tgt = low[y0:y1, x0:x1]
    # a spot inside a source is not seen by the ring it is matched on (DSC00117, IMG_6115:
    # a user heal pasted its source's own dark dot): what a closing or an opening a little
    # under the hole's size takes away, over the area every source lies in
    reach = int(5 * r) + 1
    ay0, ay1 = max(0, y0 - reach), min(h, y1 + reach)
    ax0, ax1 = max(0, x0 - reach), min(w, x1 + reach)
    ly = cv2.GaussianBlur(np.log(np.maximum(luminance(img[ay0:ay1, ax0:ax1]), 1e-6))
                          .astype(np.float32), (0, 0), 1.0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, int(0.8 * r)) + 1,) * 2)
    spots = np.maximum(cv2.morphologyEx(ly, cv2.MORPH_CLOSE, k) - ly,
                       ly - cv2.morphologyEx(ly, cv2.MORPH_OPEN, k))
    rs = spots[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0][ring]
    calm = float(np.median(rs))
    ring_top = float(np.percentile(rs, 95))  # the deepest grain the skin round it holds
    limit = max(SOURCE_SPOT, SOURCE_SPOT_CALM * calm)
    inner = hole[y0:y1, x0:x1] > 0
    tried = []  # (cost, spot depth, offset)
    for dist in (2.5 * r, 3.5 * r, 5 * r):
        for k in range(16):
            a = 2 * np.pi * k / 16
            dx, dy = int(round(dist * np.cos(a))), int(round(dist * np.sin(a)))
            if not (0 <= y0 + dy and y1 + dy <= h and 0 <= x0 + dx and x1 + dx <= w):
                continue
            if avoid[y0 + dy:y1 + dy, x0 + dx:x1 + dx][hole[y0:y1, x0:x1] > 0].any():
                continue
            src = low[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            cost = float(((src[ring] - tgt[ring]) ** 2).mean()) * (1 + 0.02 * dist / r)
            sp = spots[y0 + dy - ay0:y1 + dy - ay0, x0 + dx - ax0:x1 + dx - ax0][inner]
            tried.append((cost, float(sp.max()) if sp.size else 0.0, (dx, dy)))
    if not tried:
        return 0, 0
    # a best match holding a spot deeper than the skin round the hole does gives way to
    # the best calm source that matches about as well: a faint dot (DSC00117 0.06,
    # IMG_6115 0.08 log) is no deeper than some clean skin's grain, so no one limit
    # tells it, but beside the ring's own deepest grain (0.04 there) it stands out
    clean = [t for t in tried if t[1] <= limit] or tried
    best = min(clean, key=lambda t: t[0])
    if best[1] <= SOURCE_SPOTTY * ring_top:
        return best[2]
    near = [t for t in clean if t[0] <= SOURCE_TIE * best[0] + 1e-12
            and t[1] <= SOURCE_SPOTTY * ring_top]
    return min(near, key=lambda t: t[0])[2] if near else best[2]


def heal(img: np.ndarray, spots: Sequence[HealSpot]) -> np.ndarray:
    """Heal `spots` on linear float32 `img` (returns `img` itself when there are none)."""
    if not spots:
        return img
    out = np.array(img, np.float32, copy=True)
    h, w = out.shape[:2]
    holes = []
    marks = [(x * w, y * h, max(2.0, s.radius * w * 1.2)) for s in spots for x, y in s.points]
    for s in spots:
        r = max(2, int(round(s.radius * w * 1.2)))
        if s.by == "ai" and s.type == "spot" and len(s.points) == 1:
            grown = _mark_reach(out, s, r)  # a guessed radius: reach as far as the mark
            # a mark with a soft edge, or one by an edge of light, is healed in place: a
            # patch copied from elsewhere puts that edge in another place (#8 on 9369, a
            # dark streak from the shade side)
            edge = _by_an_edge(out, s, grown)
            if grown > r or edge:
                s = s.model_copy(update={"by": "blemish"})
            if edge and (_rim_darkening(out, s, grown) > AI_RIM_DARKEN_MAX
                         or _on_a_crease(out, s, grown)):
                continue  # it would move light, not take out a mark (see ai_heal_refused)
            dot = _small_dark_dot(out, s, r) if edge else None
            if dot is not None:
                # healed in place, a disc wider than a small dark dot evens out the edge
                # inside it (9390 nose bridge): heal no more than the dot, copied along
                # the edge where the edge runs on straight enough to match the ring
                r = min(grown, dot)
                src = _along_the_edge(out, s, r, marks)
                if src is not None:
                    s = s.model_copy(update={"by": "ai", "source": src})
            else:
                r = grown
        pts = [(int(round(x * w)), int(round(y * h))) for x, y in s.points]
        for piece in _pieces(pts, 3 * r):
            holes.append((s, r, piece, _hole((h, w), piece, r)))
    pending = np.zeros((h, w), np.int32)  # holes not healed yet are no source
    for *_, m in holes:
        pending += m > 0
    for s, r, _pts, hole in holes:
        avoid = pending > 0
        pending -= hole > 0
        if s.by == "blemish" and s.type == "spot":
            _blend_spot(out, s, r)
            continue
        if s.by == "detect" and s.type == "spot":
            calm, depth = _dust_here(out, s, r)
            if calm:  # dust only took some light: nothing has to be pasted
                _blend_spot(out, s, r, dust=True)
                continue
            if depth < DUST_HIDDEN:  # on sand or leaves it does not show, a patch would
                continue
        ys, xs = np.nonzero(hole)
        if not len(ys):
            continue
        pad = 2 * r + 2
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
        if s.source is not None:
            dx, dy = int(round(s.source[0] * w)), int(round(s.source[1] * h))
        else:
            dx, dy = _best_offset(out, hole, (y0, y1, x0, x1), r, avoid)
        sy0, sy1 = np.clip([y0 + dy, y1 + dy], 0, h)
        sx0, sx1 = np.clip([x0 + dx, x1 + dx], 0, w)
        ty0, tx0 = sy0 - dy, sx0 - dx  # the part of the box with a valid source
        ty1, tx1 = sy1 - dy, sx1 - dx
        tgt = out[ty0:ty1, tx0:tx1]
        src = out[sy0:sy1, sx0:sx1]
        m = hole[ty0:ty1, tx0:tx1]
        sel = m > 0
        # Low-frequency correction from a wide rim (a narrow one would copy the rim's
        # texture into the hole), then a soft edge so the seam does not show.
        known = (~sel).astype(np.float32)
        sig = max(2.0, float(r))
        d = (tgt - src) * known[..., None]
        fill = cv2.GaussianBlur(d, (0, 0), sig) / np.maximum(
            cv2.GaussianBlur(known, (0, 0), sig), 1e-6)[..., None]
        healed = np.maximum(src + fill, 0)
        alpha = np.maximum(cv2.GaussianBlur(sel.astype(np.float32), (0, 0), max(1.0, r / 4)),
                           cv2.erode(m, np.ones((3, 3), np.uint8)) > 0)[..., None]
        result = tgt + (healed - tgt) * (alpha * np.float32(s.strength))
        if s.type == "spot" and s.by == "ai" and _shows(result, sel, r) > 1:
            # the patch would show: heal the mark in place instead, if that shows less
            keep = out.copy()
            _blend_spot(out, s, r)
            if _shows(out[ty0:ty1, tx0:tx1], sel, r) < _shows(result, sel, r):
                continue
            out[:] = keep
        tgt = out[ty0:ty1, tx0:tx1]
        tgt[:] = result
    return out


CALM_RING = 0.02  # log: spread round a spot of dust that lies on sky, fog or still water


DUST_HIDDEN = 0.03  # log: dust fainter than this is not seen in a textured place


def _dust_here(img: np.ndarray, s: HealSpot, r: int) -> tuple[bool, float]:
    """(calm, depth) of a spot of dust in this photo. calm: most of what lies round it
    follows one smooth plane of light (a ridge at its side does not matter, sand or leaves
    all round do); depth: how far, in log light, its middle lies below that plane."""
    h, w = img.shape[:2]
    cx, cy = s.points[0][0] * w, s.points[0][1] * h
    pad = int(2.2 * r) + 2
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    y = np.log(np.maximum(luminance(img[y0:y1, x0:x1]), 1e-6)).astype(np.float32)
    y = cv2.GaussianBlur(y, (0, 0), max(1.0, r / 6))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy) / max(r, 1)
    ring = (d > 1.0) & (d <= 2.2)
    if ring.sum() < 12:
        return False, 0.0
    plane, _, use, mad = _robust_plane(y, ring)
    depth = float(np.median((plane - y)[d <= 0.4]))
    if depth > DUST_HIDDEN and ((plane - y)[ring] > 0.5 * depth).mean() > 0.12:
        return False, 0.0  # as dark goes on beyond the spot: the edge of a thing, no dust
    return mad < CALM_RING and use.mean() > 0.6, depth


PATCH_STEP = 0.04  # log luminance a patch's smooth level may stand off the skin round it
PATCH_TEXTURE = 0.6  # least share of the surrounding fine texture a patch must carry


def _shows(result: np.ndarray, hole: np.ndarray, r: int) -> float:
    """How much a healed patch stands out, > 1 when it shows: its smooth level off the
    light fall-off round it (in PATCH_STEP), or much smoother than what is round it."""
    y = np.log(np.maximum(luminance(result), 1e-6)).astype(np.float32)
    d = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 5)
    fit = (~hole) & (d <= 1.2 * r) & (d > 0.2 * r)
    if fit.sum() < 12 or not hole.any():
        return 0.0
    low = cv2.GaussianBlur(y, (0, 0), max(1.0, r / 4))
    plane = _plane_fill(low, ~hole, fit, max(2.0, float(r)))
    step = float(np.abs(low - plane)[hole].max()) / PATCH_STEP
    hf = y - cv2.GaussianBlur(y, (0, 0), max(1.0, r / 8))
    ratio = float(hf[hole].std()) / max(float(hf[fit].std()), 1e-6)
    return max(step, PATCH_TEXTURE / max(ratio, 1e-6))


REACH_CALM = 1.0  # a band departing more than the outer skin's spread is still mark
HEAL_STEP = 0.08  # log: a ring departing this far from a plane crosses an edge of light
CAP_MARGIN = 0.03  # log: how far a heal may lift a mark above its ring's darker side


def _plane_fill(v: np.ndarray, known: np.ndarray, fit: np.ndarray, sig: float
                ) -> np.ndarray:
    """`v` (one channel) inside the unknown part rebuilt from around it: the plane fitted
    on `fit` (so the light's fall-off goes on through) plus a smooth membrane of what the
    plane misses."""
    plane, e, use, mad = _robust_plane(v, fit)
    b = v[fit]
    # only skin like the ring's goes into the membrane (not hair or an eye in the box)
    k = (known & (np.abs(v - plane - np.median(e[use])) <= 3 * mad)).astype(np.float32)
    res = cv2.GaussianBlur((v - plane) * k, (0, 0), sig) / np.maximum(
        cv2.GaussianBlur(k, (0, 0), sig), 1e-6)
    lo, hi = np.percentile(b[use], [2, 98])
    span = hi - lo
    return np.clip(plane + res, lo - span, hi + span).astype(np.float32)


def _robust_plane(v: np.ndarray, fit: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """A plane fitted to `v` on `fit`, leaving out what does not follow it; returns the
    plane, the residuals on `fit`, which of them were used, and their spread."""
    hh, ww = v.shape
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    a = np.stack([xx[fit], yy[fit], np.ones(int(fit.sum()), np.float32)], 1)
    b = v[fit]
    use = np.ones(len(b), bool)
    for _ in range(3):  # robust: hair, an eye or another mark in the ring is left out
        coef = np.linalg.lstsq(a[use], b[use], rcond=None)[0]
        e = b - a @ coef
        mad = 1.4826 * float(np.median(np.abs(e[use] - np.median(e[use])))) + 1e-4
        nxt = np.abs(e - np.median(e[use])) <= 2.5 * mad
        if nxt.sum() < 12 or (nxt == use).all():
            break
        use = nxt
    plane = coef[0] * xx + coef[1] * yy + coef[2]
    return plane, e, use, mad


AI_RIM_DARKEN_MAX = 0.1  # log: an AI heal by an edge darkening its patch's rim more moves light


def _rim_darkening(out: np.ndarray, s: HealSpot, r: int) -> float:
    """How far (log, mean over the outer part of the hole, 0.6-1 radii) healing `s` in
    place at radius `r` would darken it. Taking out a bump or a mark changes the middle
    of its patch; a heal that moves light changes it out to its rim. Round 12, all the
    known cases on real crops: by a light/shade or skin/hair boundary, lit bumps rebuilt
    at the shade's level (9369 temple #2, #3) and hair pulled into the cheek (9390 #24,
    #32) darkened the rim by 0.13-0.36; good heals (9369 #0, 1, 22, 28, 30, 31, 32, 35,
    13, old #8; 9390 #6, 9, 18, 20, 33, 36, 39) by 0.08 at most or lightened it."""
    h, w = out.shape[:2]
    cx, cy = s.points[0][0] * w, s.points[0][1] * h
    pad = 3 * r + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    box = np.array(out[y0:y1, x0:x1], np.float32, copy=True)
    local = s.model_copy(update={"points": [((cx - x0) / box.shape[1],
                                             (cy - y0) / box.shape[0])],
                                 "radius": s.radius * w / box.shape[1]})
    before = np.log(np.maximum(luminance(box), 1e-6))
    _blend_spot(box, local, r)
    after = np.log(np.maximum(luminance(box), 1e-6))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy) / max(r, 1)
    rim = (d > 0.6) & (d <= 1.0)
    return float((before - after)[rim].mean()) if rim.any() else 0.0


CREASE = 0.3  # log: a valley this deep (below its closing) in the patch is a crease
CREASE_SPAN = 1.4  # ... a valley this long (heal radii) beside the middle is a crease
CREASE_ON = 0.6  # ... the heal's middle (of its radius), left out to see the crease run


def _on_a_crease(out: np.ndarray, s: HealSpot, r: int) -> bool:
    """Whether the spot sits on a crease: a long narrow dark valley (the closing of the
    light fills it, while a step of light it leaves) that runs through the heal's middle
    and out on both sides. Healed from the ring, the crease's shade moves (yi 2026-12-29,
    9362 nose wing: a dark oval, the crease paler). A dark pimple is a round valley, and
    one beside a crease leaves the crease running on one side only."""
    h, w = out.shape[:2]
    cx, cy = s.points[0][0] * w, s.points[0][1] * h
    pad = int(2.2 * r) + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    y = np.log(np.maximum(luminance(out[y0:y1, x0:x1]), 1e-6)).astype(np.float32)
    y = cv2.GaussianBlur(y, (0, 0), max(0.8, r / 8))
    k = max(3, int(r) | 1)
    valley = cv2.morphologyEx(y, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) - y
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy) / max(r, 1)
    patch = d <= 2.2
    # a crease is a long valley; a dark pimple is a round one about the heal's size. Seen
    # without the heal's middle, a crease the spot sits on is cut in two pieces leaving
    # on opposite sides; one beside it stays one piece on one side
    deep = patch & (valley > CREASE)
    n, lab, st, _ = cv2.connectedComponentsWithStats((deep & (d > CREASE_ON)).astype(np.uint8), 8)
    ends = []
    for i in range(1, n):
        piece = lab == i
        ys, xs = np.nonzero(piece)
        span = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
        near = piece & (d <= 1.2)
        if span >= CREASE_SPAN * r and near.any():
            v = np.array([float((xx[near] - cx).mean()), float((yy[near] - cy).mean())])
            ends.append(v / max(float(np.hypot(*v)), 1e-6))
    if not ends:
        return False
    # the spot is on the crease itself: healed from the ring, the crease moves
    return any(float(a @ b) < -0.5 for a in ends for b in ends)


def ai_heal_refused(img: np.ndarray, s: HealSpot) -> bool:
    """Whether `heal` leaves AI spot `s` alone: by an edge of light (or of hair), healing
    it would move the light (lit skin rebuilt at the shade's level, hair pulled in), not
    take out a mark."""
    if s.by != "ai" or s.type != "spot" or len(s.points) != 1:
        return False
    w = img.shape[1]
    r = max(2, int(round(s.radius * w * 1.2)))
    grown = _mark_reach(img, s, r)
    return _by_an_edge(img, s, grown) and (_rim_darkening(img, s, grown) > AI_RIM_DARKEN_MAX
                                           or _on_a_crease(img, s, grown))


def ai_heal_by_an_edge(img: np.ndarray, s: HealSpot) -> int | None:
    """The radius (px) `heal` heals AI spot `s` with when it lies by an edge of light and
    is healed (not refused), else None. Such a heal can leave a round print, a disc
    evened out or with its own rim (9390 #0, 9369 #18, #19); no measure tells those from
    the good ones (the Mac's 190 heals), so they are named for a closer look."""
    if s.by != "ai" or s.type != "spot" or len(s.points) != 1:
        return None
    w = img.shape[1]
    r = max(2, int(round(s.radius * w * 1.2)))
    grown = _mark_reach(img, s, r)
    if not _by_an_edge(img, s, grown) or ai_heal_refused(img, s):
        return None
    dot = _small_dark_dot(img, s, r)
    return min(grown, dot) if dot is not None else grown


def _by_an_edge(out: np.ndarray, s: HealSpot, r: int) -> bool:
    """Whether the ring a heal of radius `r` rebuilds from crosses a hard edge of light."""
    h, w = out.shape[:2]
    cx, cy = s.points[0][0] * w, s.points[0][1] * h
    pad = int(2.2 * r) + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    y = np.log(np.maximum(luminance(out[y0:y1, x0:x1]), 1e-6)).astype(np.float32)
    y = cv2.GaussianBlur(y, (0, 0), max(1.0, r / 6))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy) / max(r, 1)
    fit = (d > 1.0) & (d <= 2.2)
    if fit.sum() < 12:
        return False
    a3 = np.stack([xx[fit], yy[fit], np.ones(int(fit.sum()), np.float32)], 1)
    step = np.abs(y[fit] - a3 @ np.linalg.lstsq(a3, y[fit], rcond=None)[0])
    return float(np.percentile(step, 90)) > HEAL_STEP


MARK_FADE = 0.15  # share of its middle depth (over the skin round it) a mark's edge keeps
MARK_FIT = 1.2  # a heal reaches this far past the mark's edge (its radius over the mark's)
MARK_LONG = 2.2  # a mark this many times longer than wide is a strand or a line, not a dot
MARK_FAINT = 0.12  # log: a mark shallower than this is a stain or a glow, not a dot


def _small_dark_dot(out: np.ndarray, s: HealSpot, r: int) -> int | None:
    """The radius a heal of a small, round, dark mark at `s` needs (at most `r`), or None
    when the mark is not one: bright (a glint's warm glow reaches past its core, 9369),
    long (a hair strand, 9362) or faint (a stain). The mark is what a grey closing of
    radius `r` takes away, and its edge where the median round it falls to MARK_FADE of
    its middle depth; a step of light is not taken away, so an edge beside it does not
    count."""
    h, w = out.shape[:2]
    cx, cy = s.points[0][0] * w, s.points[0][1] * h
    pad = 3 * r + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    y = np.log(np.maximum(luminance(out[y0:y1, x0:x1]), 1e-6)).astype(np.float32)
    y = cv2.GaussianBlur(y, (0, 0), 1.0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    core = d <= 1.5
    rim = (d > r) & (d <= 1.5 * r)
    if not core.any() or not rim.any():
        return None
    dark = cv2.morphologyEx(y, cv2.MORPH_CLOSE, k) - y
    bright = y - cv2.morphologyEx(y, cv2.MORPH_OPEN, k)
    if np.median(dark[core]) < np.median(bright[core]):
        return None
    base = float(np.median(dark[rim]))
    peak = float(np.median(dark[core])) - base
    if peak < MARK_FAINT:
        return None
    m = np.clip(dark - base, 0, None) * (d <= r)
    m = m * (m > 0.3 * peak)
    tot = float(m.sum())
    mx, my = float((m * xx).sum()) / tot, float((m * yy).sum()) / tot
    sxy = float((m * (xx - mx) * (yy - my)).sum()) / tot
    lo, hi = np.linalg.eigvalsh(np.array([[float((m * (xx - mx) ** 2).sum()) / tot, sxy],
                                          [sxy, float((m * (yy - my) ** 2).sum()) / tot]]))
    if hi > MARK_LONG ** 2 * max(lo, 1e-6):
        return None
    for rr in range(1, r + 1):
        band = (d > rr) & (d <= rr + 1)
        if band.any() and float(np.median(dark[band])) - base <= MARK_FADE * peak:
            return max(2, min(r, int(np.ceil(MARK_FIT * (rr + 0.5)))))
    return r


ALONG_FROM, ALONG_TO = 1.5, 4.0  # how far (heal radii) along the edge a source may lie
ALONG_MATCH = 0.12  # ring mismatch (share of the light step across it) a source may have


def _along_the_edge(out: np.ndarray, s: HealSpot, r: int,
                    marks: Sequence[tuple[float, float, float]]
                    ) -> tuple[float, float] | None:
    """A source offset (in image fractions) for a mark by an edge of light: the spot
    shifted along the edge whose ring (r to 2.2 r) best matches the mark's own ring in
    smooth light, or None when none does within ALONG_MATCH of the step across the ring
    (the edge turns, #8 on 9369) or every place holds another mark."""
    h, w = out.shape[:2]
    cx, cy = s.points[0][0] * w, s.points[0][1] * h
    reach = int(np.ceil(ALONG_TO * r + 2.2 * r)) + 3
    x0, x1 = max(0, int(cx - reach)), min(w, int(cx + reach) + 1)
    y0, y1 = max(0, int(cy - reach)), min(h, int(cy + reach) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    y = np.log(np.maximum(luminance(out[y0:y1, x0:x1]), 1e-6)).astype(np.float32)
    low = cv2.GaussianBlur(y, (0, 0), max(1.0, r / 2))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    ring = (np.hypot(xx - cx, yy - cy) > r) & (np.hypot(xx - cx, yy - cy) <= 2.2 * r)
    gx = cv2.Sobel(low, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(low, cv2.CV_32F, 0, 1)
    j11, j22, j12 = (float((gx * gx)[ring].sum()), float((gy * gy)[ring].sum()),
                     float((gx * gy)[ring].sum()))
    th = 0.5 * np.arctan2(2 * j12, j11 - j22)
    nx, ny = float(np.cos(th)), float(np.sin(th))
    tx, ty = -ny, nx
    step = float(np.percentile(low[ring], 90) - np.percentile(low[ring], 10))
    ry, rx = np.nonzero(ring)
    want = low[ry, rx]
    best, best_cost = None, np.inf
    for sign in (1, -1):
        for dist in np.arange(ALONG_FROM * r, ALONG_TO * r + 0.5, 1.0):
            for side in (-1, 0, 1):
                dx = int(round(sign * dist * tx + side * nx))
                dy = int(round(sign * dist * ty + side * ny))
                sy, sx = ry + dy, rx + dx
                if (sy.min() < 0 or sx.min() < 0 or sy.max() >= y1 - y0
                        or sx.max() >= x1 - x0):
                    continue
                px, py = cx + dx, cy + dy
                if any(np.hypot(mx - px, my - py) < mr + r
                       for mx, my, mr in marks if np.hypot(mx - cx, my - cy) > 0.5):
                    continue
                d = low[sy, sx] - want
                cost = float(np.sqrt(np.mean((d - d.mean()) ** 2)) + abs(d.mean()))
                if cost < best_cost:
                    best, best_cost = (dx, dy), cost
    if best is None or best_cost > ALONG_MATCH * max(step, 0.05):
        return None
    return best[0] / w, best[1] / h


def _mark_reach(out: np.ndarray, s: HealSpot, r: int) -> int:
    """The radius a heal of a guessed size needs: grown (up to twice `r`) while the band just
    outside it, all the way round, still departs from the skin's smooth light the way the
    mark's centre does (round 7, 9369: a radius smaller than the bump left its edge as a
    ring). The median round the band ignores a neighbouring bump on one side."""
    h, w = out.shape[:2]
    cx, cy = s.points[0][0] * w, s.points[0][1] * h
    pad = int(5.5 * r) + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return r
    y = np.log(np.maximum(luminance(out[y0:y1, x0:x1]), 1e-6)).astype(np.float32)
    y = cv2.GaussianBlur(y, (0, 0), max(1.0, r / 6))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy) / max(r, 1)
    outer = (d > 3.0) & (d <= 4.5)
    core = d <= 0.5
    if outer.sum() < 12 or not core.any():
        return r
    plane, e, use, mad = _robust_plane(y, outer)
    res = y - plane - float(np.median(e[use]))
    sign = np.sign(float(np.median(res[core])))
    if sign == 0:
        return r
    calm = 1.4826 * float(np.median(np.abs(res[outer]))) + 1e-4
    grow = 1.0
    while grow < 2.0:
        band = (d > grow) & (d <= grow + 0.25)
        if not band.any() or sign * float(np.median(res[band])) <= REACH_CALM * calm:
            break
        grow += 0.25
    return int(round(r * min(grow, 2.0)))


def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7), so no SciPy is needed."""
    t = 1 / (1 + 0.3275911 * np.abs(x))
    p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027
             + t * 1.061405429))))
    return np.sign(x) * (1 - p * np.exp(-x * x))


def _edge_offset(ym: np.ndarray, fit: np.ndarray, xx: np.ndarray, yy: np.ndarray
                 ) -> np.ndarray | None:
    """Signed distance in pixels from a hard edge of light (positive on the lit side),
    from the ring alone; the hole's own pixels (the mark) are not asked."""
    v = ym[fit]
    med = float(np.median(v))
    lo, hi = float(np.median(v[v <= med])), float(np.median(v[v > med]))
    a3 = np.stack([xx[fit], yy[fit], np.ones(int(fit.sum()), np.float32)], 1)
    c = np.linalg.lstsq(a3, v, rcond=None)[0]
    g = float(np.hypot(c[0], c[1]))
    if hi - lo < 1e-4 or g < 1e-6:
        return None
    # the plane gives the edge's direction; its place is the split along it that fits
    # two flat sides best
    u = (c[0] * xx + c[1] * yy) / g
    p = u[fit]
    order = np.argsort(p)
    ps, vs = p[order], v[order]
    n = len(vs)
    cs, cs2 = np.cumsum(vs), np.cumsum(vs * vs)
    best, at = np.inf, None
    for i in range(max(4, n // 8), n - max(4, n // 8)):
        a_, b_ = cs[i - 1], cs[-1] - cs[i - 1]
        sse = (cs2[i - 1] - a_ * a_ / i) + (cs2[-1] - cs2[i - 1] - b_ * b_ / (n - i))
        if sse < best:
            best, at = sse, 0.5 * (ps[i - 1] + ps[i])
    if at is None:
        return None
    lin = (u - at).astype(np.float32)
    # A curved edge (a cheek's or temple's turn): a straight one through where it crosses
    # the ring lies pixels off inside the hole (#8 on 9369, a dark streak). The ring's
    # pixels on the ramp itself trace the edge: a parabola along it follows the turn.
    t = (-c[1] * xx + c[0] * yy) / g  # along the edge
    mid = 0.5 * (lo + hi)
    ramp = np.abs(v - mid) < 0.3 * (hi - lo)
    if int(ramp.sum()) < 12:
        return lin
    tr, ur = t[fit][ramp], p[ramp]
    # the hole is what matters: the ramp nearest it counts most (a tight turn is no
    # parabola all the way round a wide ring)
    near = np.hypot(xx[fit][ramp] - float(xx[fit].mean()), yy[fit][ramp] - float(
        yy[fit].mean()))
    wt = 1.0 / np.maximum(near / max(float(near.min()), 1.0), 1.0) ** 2
    t0, ts = float(xx[fit].mean() * -c[1] + yy[fit].mean() * c[0]) / g, max(
        float(np.ptp(tr)), 1.0)
    tn = (tr - t0) / ts
    q = np.stack([np.ones_like(tn), tn, tn * tn], 1) * wt[:, None]
    a = np.linalg.lstsq(q, ur * wt, rcond=None)[0]
    tt = (t - t0) / ts
    curved = (u - (a[0] + a[1] * tt + a[2] * tt * tt)).astype(np.float32)

    def misfit(sd: np.ndarray) -> float:  # the ring against two flat sides split at sd = 0
        return float(((v - np.where(sd[fit] > 0, hi, lo)) ** 2).sum())
    return curved if misfit(curved) < misfit(lin) else lin


def _clip_along(hf: np.ndarray, fit: np.ndarray, signed: np.ndarray, reach: float = 3.0
                ) -> np.ndarray:
    """`hf` clipped to the spread the ring shows at the same distance from an edge, out to
    `reach` pixels from it (as far as the blur of the smooth part spreads the edge)."""
    band = np.round(signed * 2).astype(np.int32)  # half-pixel steps
    calm = fit & (np.abs(signed) > reach)
    spread = 2.0 * float(np.std(hf[calm if calm.sum() >= 12 else fit]))
    lo, hi = np.full_like(hf, -spread), np.full_like(hf, spread)
    for b_ in np.unique(band[fit & (np.abs(signed) <= reach)]):
        near = fit & (np.abs(band - b_) <= 1)
        here = band == b_
        mid = float(np.median(hf[near]))
        lo[here], hi[here] = mid - spread, mid + spread
    return np.clip(hf, lo, hi)


def _side(signed: np.ndarray, sig: float) -> np.ndarray:
    """0 shade .. 1 lit: a sharp edge as soft as a Gaussian of `sig` makes it."""
    return (0.5 * (1 + _erf(signed / (np.sqrt(2) * sig)))).astype(np.float32)


def _two_sided_fill(v: np.ndarray, fit: np.ndarray, side: np.ndarray) -> np.ndarray:
    """`v` rebuilt on each side of an edge from that side of the ring, a plane each,
    joined as `side` says; the texture added back on top restores the edge's sharpness."""
    out = []
    for sel in (fit & (side < 0.1), fit & (side > 0.9)):  # the ramp itself left out
        if int(sel.sum()) < 8:
            return v
        out.append(_robust_plane(v, sel)[0])
    return (out[0] * (1 - side) + out[1] * side).astype(np.float32)


def _blend_spot(out: np.ndarray, s: HealSpot, r: int, dust: bool = False) -> None:
    """Heal a skin mark in place without pasting anything (yi 2026-12-22: a copied patch
    read as a flat skin-coloured disc). In log colour, the mark's smooth part is rebuilt
    from the skin round it (its light fall-off and colour continue through), while the
    skin's own fine texture stays, clipped to the strength of the texture round it so a
    mark's sharp core goes too. It fades out to nothing at the hole's edge.
    `dust` is a round shade with a sharp edge, which would stay as if it were texture: what
    it took away at each distance from its middle is put back first."""
    h, w = out.shape[:2]
    cx, cy = s.points[0][0] * w, s.points[0][1] * h
    pad = 3 * r + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    box = out[y0:y1, x0:x1]
    if box.shape[0] < 4 or box.shape[1] < 4:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy) / max(r, 1)
    known = d > 1.0
    fit = known & (d <= 2.2)
    if fit.sum() < 12:
        return
    t = np.clip((1.0 - d) / 0.35, 0, 1)
    alpha = (t * t * (3 - 2 * t))[..., None]
    lg = np.log(np.maximum(box, 1e-6)).astype(np.float32)
    healed = lg
    if dust:
        healed = lg + _shade_by_distance(lg, d, known, fit, r)[..., None] * (d < 1)[..., None]
    for _ in range(DUST_PASSES if dust else 1):
        healed = healed + (_rebuilt(healed, known, fit, r) - healed) * alpha
    box[:] = np.exp(lg + (healed - lg) * np.float32(s.strength))


def _shade_by_distance(lg: np.ndarray, d: np.ndarray, known: np.ndarray, fit: np.ndarray,
                       r: int) -> np.ndarray:
    """How much light a round shade took at each distance `d` (1 = the hole's edge) from its
    middle, in log: a mean over whole rings, so that no grain is taken for shade."""
    y = lg.mean(axis=2)
    soft = cv2.GaussianBlur(y, (0, 0), max(1.0, r / 6))
    fill = _plane_fill(soft, known, fit, max(2.0, float(r)))
    miss = fill - y
    # it was found on a small copy: its true middle may be a few pixels off
    deep = np.where(d < 1, fill - soft, 0)
    deep = np.maximum(deep - 0.5 * deep.max(), 0)
    if deep.sum() > 0:
        yy, xx = np.mgrid[:d.shape[0], :d.shape[1]].astype(np.float32)
        cx, cy = (float((c * deep).sum() / deep.sum()) for c in (xx, yy))
        d = np.hypot(xx - cx, yy - cy) / r
    bins = np.minimum((d * r).astype(np.int32), r)
    n = np.bincount(bins.ravel(), minlength=r + 1).astype(np.float32)
    ring = np.bincount(bins.ravel(), weights=miss.ravel(), minlength=r + 1) / np.maximum(n, 1)
    some = np.maximum(n[:-1], 1)
    ring = (cv2.GaussianBlur((ring[:-1] * some)[None].astype(np.float32), (0, 0), 1.0)
            / cv2.GaussianBlur(some[None], (0, 0), 1.0))[0]
    return np.interp(d * r, np.arange(r) + 0.5, ring).astype(np.float32)


def _rebuilt(lg: np.ndarray, known: np.ndarray, fit: np.ndarray, r: int) -> np.ndarray:
    """The log colour `lg` with its smooth part carried in from `known`, and its own fine
    texture, no stronger than on `fit`."""
    yy, xx = np.mgrid[:lg.shape[0], :lg.shape[1]].astype(np.float32)
    sig = max(1.0, r / 6)  # pores and grain finer than this stay
    new = np.empty_like(lg)
    lows = np.empty_like(lg)
    fills = np.empty_like(lg)
    for k in range(3):
        low = cv2.GaussianBlur(lg[..., k], (0, 0), sig)
        lows[..., k] = low
        fills[..., k] = _plane_fill(low, known, fit, max(2.0, float(r)))
    # across a hard edge of light no plane fits: rebuild from a median of the skin round
    # each point, which keeps the edge where it was (round 10, 9369: a pale smear along
    # the light/shade boundary)
    ym = lows.mean(axis=2)
    a3 = np.stack([xx[fit], yy[fit], np.ones(int(fit.sum()), np.float32)], 1)
    step = np.abs(ym[fit] - a3 @ np.linalg.lstsq(a3, ym[fit], rcond=None)[0])
    signed = _edge_offset(ym, fit, xx, yy) if (
        float(np.percentile(step, 90)) > HEAL_STEP) else None
    if signed is not None:
        side = _side(signed, sig)
        for k in range(3):
            fills[..., k] = _two_sided_fill(lows[..., k], fit, side)
    for k in range(3):
        hf = lg[..., k] - lows[..., k]
        if signed is None:
            lim = 2.0 * float(np.std(hf[fit]))
            new[..., k] = fills[..., k] + np.clip(hf, -lim, lim)
        else:  # an edge's own detail depends on the distance from it: allow what the ring
            # shows at that distance, and no more
            new[..., k] = fills[..., k] + _clip_along(hf, fit, signed, max(3.0, 3 * sig))
    # Never lighten a mark above the shadow it sits in (round 7, 9362: a spot in the shade
    # beside a lit fingertip became a pale disc). The cap is a plane through the ring's
    # darker half: on a smooth fall-off it is the same plane, across a step it is the shade.
    y0_, yf = lows.mean(axis=2), fills.mean(axis=2)
    # Across a hard edge each side is already rebuilt from its own side of the ring: a cap
    # through the darker half would hold a mark on the lit side down to the shade.
    dark = fit & (y0_ <= np.median(y0_[fit]))
    cap = yf if signed is not None or dark.sum() < 12 else _robust_plane(y0_, dark)[0]
    excess = np.maximum(yf - np.maximum(y0_, cap + CAP_MARGIN), 0)
    return new - excess[..., None]


DUST_PASSES = 2  # rebuilds of a spot of dust: the second takes what is not round about it
DUST_ROUNDS = 3  # looks for dust, each with what the last one found taken away
DUST_FAINT = 0.003  # least depth (share of the light) of a spot many photos agree on
DUST_ALONE = 0.25  # share of its depth that most of what lies round it may reach
DUST_SIGMA = 6.0  # how far its middle depth must stand off the spread of the smooth areas


def detect_sensor_dust(frames: Sequence[np.ndarray], max_side: int = 1024,
                       threshold: float = 0.06) -> list[HealSpot]:
    """Dark soft spots at the same place in (nearly) every frame of a folder.

    Scene content differs between frames, dust does not: a spot must be darker than its
    smooth neighbourhood in all but at most one of the frames that are smooth there (all of
    them when there are fewer than 4), and at least half of the frames must be smooth.
    Textured areas are ignored, as dust only shows (and only matters) where the picture is
    smooth, e.g. the sky.

    `threshold` is the depth that counts with few frames. With 5 or more, their median is
    much quieter than one frame, so spots down to DUST_FAINT are found when they stand
    clearly off its spread: they show as soon as fog or a pale sky gets more contrast.
    A spot must be darker than what is round it on every side the frame has, so a dark
    corner is none. A strong speck hides a faint one beside it, so what was found is taken
    away and the frames are looked at again.
    """
    if not frames:
        return []
    h, w = frames[0].shape[:2]
    s = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    px = max(1.0, max(size) / 640)  # sizes below are for 640 pixels
    ys, smooth = [], []
    for f in frames:
        y = np.asarray(f, np.float32)
        if y.shape[:2] != (h, w):  # turned or cropped: another place on the sensor
            continue
        if s < 1:
            y = cv2.resize(y, size, interpolation=cv2.INTER_AREA)
        y = np.log(np.maximum(luminance(y), 1e-6)).astype(np.float32)
        soft = cv2.GaussianBlur(y, (0, 0), 1.5)
        ys.append(soft)
        fine = np.abs(y - soft)
        calm = np.percentile(cv2.GaussianBlur(fine, (0, 0), 4), 10)
        # as calm as the calmest part of this photo, or nearly (sand and water are not);
        # counted over an area, so that a deep spot does not hide itself
        rough = (fine > np.clip(4 * calm, 0.004, 0.03)).astype(np.float32)
        smooth.append(cv2.GaussianBlur(rough, (0, 0), 8 * px) < 0.5)
    ok = np.stack(smooth)
    n_ok = ok.sum(axis=0)
    need = np.where(n_ok >= 4, n_ok - 1, np.maximum(n_ok, 1))
    enough = n_ok >= max(1, (len(ys) + 1) // 2)
    out: list[tuple[float, float, float, float]] = []  # depth, x, y, radius in pixels
    for _ in range(DUST_ROUNDS):
        new = []
        for d in _dust_round(ys, ok, need, enough, threshold, px):
            # the small scale first: it places and sizes a spot better
            if all(np.hypot(d[1] - o[1], d[2] - o[2]) > max(d[3], o[3]) for o in out):
                out.append(d)
                new.append(d)
        if not new:
            break
        for y in ys:
            for _, x, y0, r in new:
                _level(y, x, y0, r)
    sw, sh = size
    return [HealSpot(points=[((x + 0.5) / sw, (y + 0.5) / sh)], radius=min(r / sw, 0.25),
                     by="detect") for _, x, y, r in out]


def _level(y: np.ndarray, cx: float, cy: float, r: float) -> None:
    """Put the light round a spot into it, in place."""
    pad = int(2.2 * r) + 2
    y0, x0 = max(0, int(cy - pad)), max(0, int(cx - pad))
    box = y[y0:int(cy + pad) + 1, x0:int(cx + pad) + 1]
    yy, xx = np.mgrid[:box.shape[0], :box.shape[1]]
    d = np.hypot(xx + x0 - cx, yy + y0 - cy) / r
    ring = (d > 1.0) & (d <= 2.2)
    if ring.sum() >= 12:
        box[d <= 1.0] = _robust_plane(box, ring)[0][d <= 1.0]


def _dust_round(ys: Sequence[np.ndarray], ok: np.ndarray, need: np.ndarray,
                enough: np.ndarray, threshold: float, px: float
                ) -> list[tuple[float, float, float, float]]:
    """(depth, x, y, radius) of the spots that show in the log frames `ys` as they are."""
    found: list[tuple[float, float, float, float]] = []
    for scale in (1.0, 2.0):
        dark = np.stack([_around(y, 6 * scale * px) - y for y in ys])
        # the middle one of the smooth frames, so that a bird in one of them does not count
        depth = np.nan_to_num(_median(np.where(ok, dark, np.nan)))
        shape = None
        calm = depth[enough]
        if calm.size < 100:
            return []
        spread = 1.4826 * float(np.median(np.abs(calm - np.median(calm)))) + 1e-6
        thr = threshold
        if len(ys) >= 5:
            thr = float(np.clip(DUST_SIGMA * spread, DUST_FAINT, threshold))
        hits = enough & (depth > thr) & (((dark > 0.4 * thr) & ok).sum(axis=0) >= need)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(hits.astype(np.uint8))
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 3:
                continue
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if max(bw, bh) > 2.5 * min(bw, bh) + 2 or max(bw, bh) > 24 * scale * px:
                continue
            at = lab == i
            py, px_ = np.unravel_index(np.where(at, depth, 0).argmax(), depth.shape)
            peak = float(depth[py, px_])
            # dust takes about the same share of the light in every photo, a scene does not
            each = dark[ok[:, py, px_], py, px_] / peak
            if ((each > 0.4) & (each < 2.0)).sum() < need[py, px_]:
                continue
            cy, cx = np.nonzero(at)
            deep = np.maximum(depth[at] - 0.5 * peak, 0)
            x, y0 = (float((c * deep).sum() / deep.sum()) for c in (cx, cy))
            if shape is None:  # its steep flanks may count as texture: look at all frames
                shape = np.median(dark, axis=0)
            r = _spot_radius(shape, x, y0, peak, 14 * scale * px)
            if _dark_all_round(shape, x, y0, r, peak) and _alone(shape, x, y0, r, peak):
                found.append((peak, x, y0, 1.5 * r))
    return found


def _median(stack: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # places smooth in no frame
        return np.nanmedian(stack, axis=0).astype(np.float32)


def _around(y: np.ndarray, sigma: float) -> np.ndarray:
    """`y` blurred, its slope carried on beyond the border: light that falls off toward a
    corner is no dark spot there."""
    pad = min(int(3 * sigma) + 1, min(y.shape) - 1)
    wide = np.pad(y, pad, mode="reflect", reflect_type="odd")
    return cv2.GaussianBlur(wide, (0, 0), sigma)[pad:-pad, pad:-pad]


def _spot_radius(depth: np.ndarray, x: float, y: float, peak: float, most: float) -> float:
    """Out to where the depth, in the middle of a ring, has fallen to a fifth of its peak."""
    h, w = depth.shape
    m = int(most) + 2
    y0, y1 = max(0, int(y) - m), min(h, int(y) + m)
    x0, x1 = max(0, int(x) - m), min(w, int(x) + m)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - x, yy - y)
    r = 2.0
    while r < most:
        ring = np.abs(d - r) <= 0.8
        if ring.any() and float(np.median(depth[y0:y1, x0:x1][ring])) < 0.2 * peak:
            break
        r += 0.5
    return r


def _alone(depth: np.ndarray, x: float, y: float, r: float, peak: float) -> bool:
    """Nothing round the spot is nearly as dark: among the ripples of sand, one more dark
    dent is the scene, not dust."""
    m = int(5 * r) + 1
    y0, x0 = max(0, int(y) - m), max(0, int(x) - m)
    box = depth[y0:int(y) + m, x0:int(x) + m]
    yy, xx = np.mgrid[:box.shape[0], :box.shape[1]]
    d = np.hypot(xx + x0 - x, yy + y0 - y)
    ring = np.abs(box[(d > 2 * r) & (d <= 5 * r)])
    return ring.size < 12 or float(np.percentile(ring, 80)) < DUST_ALONE * peak


def _dark_all_round(depth: np.ndarray, x: float, y: float, r: float, peak: float) -> bool:
    """The spot ends on every side that lies inside the frame, and most sides do."""
    h, w = depth.shape
    seen = open_ = 0
    for k in range(8):
        a = 2 * np.pi * k / 8
        ray = [(int(round(y + q * r * np.sin(a))), int(round(x + q * r * np.cos(a))))
               for q in (1.3, 1.6, 1.9)]
        v = [depth[p] for p in ray if 0 <= p[0] < h and 0 <= p[1] < w]
        if not v:
            continue
        seen += 1
        open_ += min(v) > 0.4 * peak
    return seen >= 5 and open_ <= (seen == 8)  # one side may meet the land or a cloud
