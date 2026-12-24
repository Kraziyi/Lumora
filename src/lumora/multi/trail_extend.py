"""Draw real star trails on past the angle the camera recorded, for example 12 to 110 degrees.

The stars, their colours, their brightness and the circles they follow come from the photos;
the added length does not, so every result carries a `label` that says so. Steps:

1. lens and pole are fitted from the stars of a few frames (`multi/sky_turn.py`);
2. every frame, without its smooth sky glow and with burnt-out star cores in the colour of
   their halo, is laid onto one map around the pole (rows = distance from the pole, columns =
   angle around it) that turns with the stars. The mean without the highest value per cell
   drops planes, meteors and hot pixels;
3. parts of the circle the camera never saw take the stars of another part at the same
   distance from the pole; `repeated_stars_pct` reports how much of the trails that is;
4. each picture point gets the per-channel maximum of the map over the wanted angle, centred
   on the photographed part, with ends that fade;
5. the photographed sky glow is added back, the ground stays as it was, and the whole picture
   is darkened (`exposure_ev`) until long trails no longer burn out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from lumora.multi.sky_turn import (
    SENSOR_WIDTHS_MM,
    TURN_RATE,
    SkyTurn,
    SkyTurnError,
    find_stars,
    fit_sky_turn,
)

FIT_FRAMES = 10
MAP_FRAMES = 32  # evenly spread; more hardly lowers the noise
MAX_CELLS = 200_000_000
MIN_OWN_PCT = 20.0  # below this the picture would be mostly repeated stars
FADE_SHARE = 0.32  # of the whole angle, at each end
FADE_STEPS = 14
BURNT_PCT = 0.1  # of the sky, at most
BURNT_LEVEL = 0.85  # star cores above this have lost their colour


# ---- time ---------------------------------------------------------------------------------

def capture_seconds(exif: Sequence[Mapping[str, Any]]) -> list[float] | None:
    """Seconds since the first frame, or None when a frame has no capture time. Cameras write
    whole seconds; a steady interval is recovered to a fraction of a second."""
    when = [e.get("captured_at") for e in exif]
    if len(when) < 2 or any(t is None for t in when):
        return None
    t = np.array([(x - when[0]).total_seconds() for x in when])
    i = np.arange(len(t))
    line = np.polyval(np.polyfit(i, t, 1), i)
    return list(map(float, line - line[0] if np.abs(line - t).max() <= 1.0 else t))


def focal_guesses(focal_mm: float | None, side: int) -> list[float] | None:
    """Focal length in pixels for the usual sensor sizes (EXIF does not tell which)."""
    return [focal_mm / s * side for s in SENSOR_WIDTHS_MM] if focal_mm else None


# ---- sky glow -----------------------------------------------------------------------------

def _glow(frame: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """The smooth sky without stars, small. sky: 0..1 at the small size."""
    h, w = sky.shape
    a = cv2.resize(np.asarray(frame, np.float32), (w, h), interpolation=cv2.INTER_AREA)
    a = np.stack([cv2.medianBlur(a[..., c], 5) for c in range(3)], -1)
    sigma = max(h, w) / 90

    def wide(x, k):  # a blur of k * sigma, computed on a copy k times smaller
        n = (max(1, w // k), max(1, h // k))
        x = cv2.GaussianBlur(cv2.resize(x, n, interpolation=cv2.INTER_AREA), (0, 0), sigma)
        return cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)

    norm = {k: wide(sky, k)[..., None] for k in (8, 4, 2, 1)}

    def blur(x):
        out = None  # wide to narrow, so that points far from the sky get a value too
        for k, d in norm.items():
            t, c = wide(x * sky[..., None], k) / np.maximum(d, 1e-6), np.clip(d / 0.25, 0, 1)
            out = t if out is None else out * (1 - c) + t * c
        return out

    b = blur(a)
    over = (a - b)[sky > 0.5]
    limit = 1.5 * 1.4826 * np.median(np.abs(over - np.median(over, 0)), 0)
    for _ in range(4):
        b = blur(np.minimum(a, b + limit))
    return b.astype(np.float32)


def _recolour_burnt_stars(img: np.ndarray, sky: np.ndarray) -> None:
    """Give burnt-out star cores the colour of their own halo, in place. Only how blue or gold
    the halo is counts: stars are never violet or green, but lens fringes are."""
    h, w = sky.shape
    side = max(h, w)
    burnt = ((img.max(2) > BURNT_LEVEL) & sky).astype(np.uint8)
    box = np.ones((3, 3), np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(burnt, box))
    ring = max(2, round(side / 2500))
    pad, largest = 3 * ring + 2, max(12, side // 66)
    grow = np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)
    for i, (x, y, bw, bh, _) in enumerate(stats[1:n], 1):
        if bw > largest or bh > largest:  # the moon, a lamp
            continue
        r = slice(max(y - pad, 0), y + bh + pad), slice(max(x - pad, 0), x + bw + pad)
        part, core = img[r], label[r] == i
        halo = (cv2.dilate(core.astype(np.uint8), grow) > 0) & (label[r] == 0)
        dark = np.median(part.reshape(-1, 3), 0)
        light = np.clip(part - dark, 0, None)
        c = light[halo].sum(0)
        if halo.sum() < 6 or min(c[0], c[2]) <= 0:
            continue
        t = np.clip(np.log(c[2] / c[0]) / 2, -0.55, 0.55)
        c = np.array([np.exp(-t), 1, np.exp(t)])
        part[core] = dark + np.median(light[core], 1)[:, None] * (c / c.max())


def _follow_skyline(mask: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """The mask with its soft edge moved onto the skyline seen in the ground picture. In a real
    stack the rock is part of the sky layer, so a soft edge does no harm; drawn trails would run
    over the rock. Where sky and ground look too much alike the mask stays as it is."""
    band = (mask > 0.01) & (mask < 0.99)
    if not band.any():
        return mask
    side = max(mask.shape)
    width = 2 * int(cv2.distanceTransform(band.astype(np.uint8), cv2.DIST_L2, 5).max()) + 3
    near = cv2.dilate(band.astype(np.uint8), np.ones((2 * width + 1,) * 2, np.uint8)) > 0
    look = np.log(np.maximum(cv2.GaussianBlur(ground, (0, 0), max(0.7, side / 9000)), 1e-5))
    up, down = near & (mask >= 0.99), near & (mask <= 0.01)
    if min(up.sum(), down.sum()) < 50:
        return mask
    a, b = (look[x][:: max(1, int(x.sum()) // 200_000)] for x in (up, down))
    # the mix of colours that tells sky from ground best (Fisher)
    spread = np.cov(a.T) + np.cov(b.T) + 1e-6 * np.eye(3)
    v = np.linalg.solve(spread, a.mean(0) - b.mean(0))
    if (a.mean(0) - b.mean(0)) @ v < 6:
        return mask
    look = (look @ v).astype(np.float32)

    def around(where):  # its value nearby
        w = where.astype(np.float32)
        n = cv2.GaussianBlur(look * w, (0, 0), width)
        return n / np.maximum(cv2.GaussianBlur(w, (0, 0), width), 1e-6)

    low, high = around(down), around(up)
    edge = np.clip(2 * (look - low) / np.maximum(high - low, 1e-6) - 0.5, 0, 1)
    rest = np.where(band, mask, mask > 0.5)  # 1 % of a bright trail still shows on dark rock
    out = np.where(band & (high > low), cv2.medianBlur(edge, 5), rest).astype(np.float32)
    # bright specks on the rock are not sky: only what hangs together with it is
    _, label = cv2.connectedComponents((out > 0.02).astype(np.uint8))
    joined = np.zeros(int(label.max()) + 1, bool)
    joined[np.unique(label[mask >= 0.99])] = True
    joined[0] = True
    return out * joined[label]


# ---- the map around the pole --------------------------------------------------------------

class _PoleMap:
    """Rows: distance from the pole; columns: angle around it at the time of the first frame,
    over the whole circle or, when the pole is far outside, the part the trails need."""

    def __init__(self, fit: SkyTurn, sky: np.ndarray, target: float, middle: float):
        self.fit, (self.h, self.w) = fit, sky.shape
        self.sense = 1.0 if fit.axis @ fit.lens.to_rays(
            np.array([(self.w - 1) / 2, (self.h - 1) / 2])) >= 0 else -1.0
        self.pole = fit.axis * self.sense
        self.e1 = np.cross(self.pole, np.eye(3)[int(np.argmin(np.abs(self.pole)))])
        self.e1 /= np.linalg.norm(self.e1)
        self.e2 = np.cross(self.pole, self.e1)
        self.middle = middle
        # where the sky lies on the map, from a coarse grid of picture points
        step = max(1, max(self.h, self.w) // 400)
        gy, gx = np.mgrid[0:self.h:step, 0:self.w:step]
        away, around = self.polar(fit.lens.to_rays(np.stack([gx, gy], -1).astype(float)))
        inside = sky[::step, ::step] > 0
        dy, dx = np.gradient(away, step)
        focal = fit.lens.focal_px
        # as fine as the finest place in the picture, but for the last corners
        fine = float(np.percentile(1 / np.maximum(np.hypot(dy, dx), 0.2 / focal)[inside], 90))
        a = np.sort(around[inside])
        gaps = np.diff(np.append(a, a[0] + 2 * np.pi))
        k = int(gaps.argmax())
        span = 2 * np.pi - gaps[k] + target + np.radians(12)
        self.full = span >= 2 * np.pi
        span = 2 * np.pi if self.full else span
        self.start = 0.0 if self.full else float(
            a[(k + 1) % len(a)] - self.sense * middle - target / 2 - np.radians(6))
        pad = 4 / focal
        self.top = max(0.0, float(away[inside].min()) - pad)
        reach = float(away[inside].max()) + pad - self.top
        rows, cols = reach * fine, span * 0.6 * focal
        s = min(1.0, (MAX_CELLS / (rows * cols)) ** 0.5, 32000 / rows, 32000 / cols)
        self.rows, self.cols = max(8, int(rows * s)), max(32, int(cols * s))
        self.d_away, self.d_around = reach / self.rows, span / self.cols
        self.points = (around[inside], away[inside])

    def polar(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = rays @ self.e1, rays @ self.e2, rays @ self.pole
        return np.arctan2(np.hypot(x, y), z), np.arctan2(y, x)

    def column(self, around: np.ndarray) -> np.ndarray:
        """Column of picture points for the middle of the photographed time, 0..cols."""
        a = around - self.sense * self.middle - self.start
        return np.mod(a, 2 * np.pi) / self.d_around

    def pixels(self, y0: int, y1: int, turned: float, step: int) -> np.ndarray:
        """Pixel positions of map cells (y0..y1) in a frame taken after `turned` radians,
        every `step` cells, with one step more at the end."""
        r = np.arange(y0, y1 + 2 * step, step)
        c = np.arange(0, self.cols + 2 * step, step)
        t = (self.top + (r + 0.5) * self.d_away)[:, None]
        p = self.start + (c + 0.5) * self.d_around + self.sense * turned
        rays = (np.cos(t)[..., None] * self.pole + (np.sin(t) * np.cos(p))[..., None] * self.e1
                + (np.sin(t) * np.sin(p))[..., None] * self.e2)
        return self.fit.lens.to_pixels(rays)[0].astype(np.float32)


def _dense(coarse: np.ndarray, step: int, rows: int, cols: int) -> np.ndarray:
    """A coarse grid (one value per `step` cells) at every cell."""
    if step == 1:
        return coarse[:rows, :cols]
    m = np.array([[1 / step, 0, 0], [0, 1 / step, 0]], np.float32)
    return cv2.warpAffine(coarse, m, (cols, rows), flags=cv2.INTER_LINEAR
                          | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _strips(n: int, size: int) -> list[tuple[int, int]]:
    return [(i, min(n, i + size)) for i in range(0, n, size)]


def _star_map(frames, picks, seconds, pm: _PoleMap, sky: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(stars without glow, cells the camera saw, mean glow at small size)."""
    h, w = sky.shape
    k = min(1.0, 832 / max(h, w))
    small = (max(1, round(w * k)), max(1, round(h * k)))
    safe = cv2.erode(sky.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=1)
    small_sky = (cv2.resize(safe.astype(np.float32), small, interpolation=cv2.INTER_AREA)
                 > 0.99).astype(np.float32)
    weight = safe.astype(np.float32)
    shape = (pm.rows, pm.cols)
    total, top = np.zeros((*shape, 3), np.float32), np.zeros((*shape, 3), np.float16)
    count = np.zeros(shape, np.uint8)
    step = int(np.clip(np.radians(0.4) / pm.d_around, 1, 16))
    glow = np.zeros((small[1], small[0], 3), np.float64)
    strips = _strips(pm.rows, 512)

    for i in picks:
        img = np.array(frames[i], np.float32)
        g = _glow(img, small_sky)
        _recolour_burnt_stars(img, sky)
        glow += g
        turned = pm.fit.angle_at(seconds[i])

        def clean(rows, img=img, g=g):  # in place: glow off, ground black
            y0, y1 = rows
            m = np.array([[small[0] / w, 0, 0.5 * small[0] / w - 0.5],
                          [0, small[1] / h, (y0 + 0.5) * small[1] / h - 0.5]], np.float32)
            img[y0:y1] -= cv2.warpAffine(g, m, (w, y1 - y0), flags=cv2.INTER_LINEAR
                                         | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            img[y0:y1] *= weight[y0:y1, :, None]

        def lay(rows, img=img, turned=turned):
            y0, y1 = rows
            xy = _dense(pm.pixels(y0, y1, turned, step), step, y1 - y0, pm.cols)
            x, y = xy[..., 0], xy[..., 1]
            near = (x > -2) & (y > -2) & (x < w + 1) & (y < h + 1)
            cols = np.flatnonzero(near.any(0))
            if not len(cols):
                return
            c = slice(cols[0], cols[-1] + 1)
            x, y = np.where(near, x, -9)[:, c], np.where(near, y, -9)[:, c]
            seen = cv2.remap(weight, x, y, cv2.INTER_LINEAR, borderValue=0) > 0.995
            v = cv2.remap(img, x, y, cv2.INTER_CUBIC, borderValue=0) * seen[..., None]
            total[y0:y1, c] += v
            np.maximum(top[y0:y1, c], v, out=top[y0:y1, c], casting="same_kind")
            count[y0:y1, c] += seen

        with ThreadPoolExecutor(6) as ex:
            list(ex.map(clean, _strips(h, 512)))
            list(ex.map(lay, strips))

    def mean(rows):
        r = slice(*rows)
        n = count[r, :, None].astype(np.float32)
        drop = n >= 3  # without the highest: a plane, a meteor, a hot pixel
        total[r] = np.maximum((total[r] - top[r] * drop) / np.maximum(n - drop, 1), 0)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(mean, strips))
    return total, count > 0, (glow / len(picks)).astype(np.float32)


def _fill(stars: np.ndarray, seen: np.ndarray, turned: float, pm: _PoleMap) -> None:
    """Give cells the camera never saw the stars from another angle at the same distance from
    the pole, in place. Whole blocks move by one angle, so stars stay in one piece."""
    bc = int(np.clip(turned / pm.d_around / 6, 1, 32))
    br = min(16, max(1, pm.rows // 64))
    rows, cols = -(-pm.rows // br), -(-pm.cols // bc)
    pad = np.pad(seen, ((0, rows * br - pm.rows), (0, cols * bc - pm.cols)), "wrap")
    own = pad.reshape(rows, br, cols, bc).all((1, 3))
    # angles far apart first, then every small one until nothing is left
    order = [round(k * 0.381966 * cols) % cols for k in range(1, 60)]
    order += list(range(1, cols))
    move, todo = np.zeros((rows, cols), int), ~own
    todo &= own.any(1)[:, None]
    for s in dict.fromkeys(order):
        if not todo.any():
            break
        hit = todo & np.roll(own, s, 1)
        move[hit] = s
        todo &= ~hit
    at = np.arange(pm.cols)

    def row(b):
        r = slice(b * br, min((b + 1) * br, pm.rows))
        m = np.repeat(move[b], bc)[:pm.cols] * bc
        src = np.mod(at - m, pm.cols)
        # (cols need not be a multiple of the block: a move over the seam can end in a gap)
        part = stars[r]
        new = part[:, src] * seen[r][:, src, None]
        stars[r] = np.where((m > 0)[None, :, None], np.maximum(new, part), part)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(row, range(rows)))


def running_max(a: np.ndarray, n: int) -> np.ndarray:
    """max(a[:, i], ..., a[:, i + n - 1]) around the circle, at a cost that does not depend on
    n (van Herk: maxima from both sides of blocks of n)."""
    cols = a.shape[1]
    n = int(np.clip(n, 1, cols))
    if n == 1:
        return a.copy()
    size = -(-(cols + n - 1) // n) * n
    x = np.take(a, np.arange(size) % cols, axis=1).reshape(len(a), -1, n)
    left = np.maximum.accumulate(x, 2).reshape(len(a), -1)
    right = np.maximum.accumulate(x[..., ::-1], 2)[..., ::-1].reshape(len(a), -1)
    return np.maximum(right[:, :cols], left[:, n - 1:n - 1 + cols])


def _draw(stars: np.ndarray, pm: _PoleMap, target: float, fade: float) -> None:
    """Replace the star map by its trails, in place: the maximum over the wanted angle around
    each cell, weighted so that the ends fade over `fade`, lightly smoothed along the arc."""
    smooth = int(target / 27.5 / pm.d_around) | 1

    def rows(r):
        for c in range(3):
            a = stars[r[0]:r[1], :, c]
            out = None
            for k in range(1, FADE_STEPS + 1):
                f = k / FADE_STEPS
                half = (target / 2 - fade * (k - 1) / (FADE_STEPS - 1)) / pm.d_around
                n = 2 * max(0, round(half)) + 1
                v = np.roll(running_max(a, n), n // 2, 1) * (f * f * (3 - 2 * f))
                out = v if out is None else np.maximum(out, v)
            pad = min(2 * smooth, pm.cols)
            out = np.concatenate([out[:, -pad:], out, out[:, :pad]], 1)
            for _ in range(3):
                out = cv2.blur(out, (smooth, 1), borderType=cv2.BORDER_REPLICATE)
            stars[r[0]:r[1], :, c] = out[:, pad:-pad]

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(rows, _strips(pm.rows, 128)))


def _own_share(seen: np.ndarray, pm: _PoleMap, target: float) -> float:
    """Share (percent) of the drawn trail length, over the sky, whose stars the camera saw."""
    c = max(1, pm.cols // 720)
    r = max(1, pm.rows // 400)
    s = seen[::r, ::c].astype(np.float32)
    n = min(round(target / pm.d_around / c) | 1, s.shape[1])
    pad = np.concatenate([s, s, s], 1)
    share = cv2.blur(pad, (n, 1))[:, s.shape[1]:2 * s.shape[1]]
    around, away = pm.points
    x = (pm.column(around) / c).astype(int) % s.shape[1]
    y = np.clip((away - pm.top) / pm.d_away / r, 0, len(s) - 1).astype(int)
    return 100 * float(share[y, x].mean())


# ---- all together -------------------------------------------------------------------------

def label_for(photographed: float, target: float) -> str:
    return (f"Extended star trails: {photographed:.1f} degrees photographed, drawn on to "
            f"{target:g} degrees from the same stars")


def extend_star_trails(frames: Sequence[np.ndarray], seconds: Sequence[float] | None,
                       target_degrees: float, sky_mask: np.ndarray | None, ground: np.ndarray,
                       focal_px: Sequence[float] | None = None, exposure_s: float = 0.0
                       ) -> tuple[np.ndarray, dict[str, Any]]:
    """Trails of `target_degrees` from a fixed-camera sequence. Returns (picture, report).

    frames: may load lazily; up to FIT_FRAMES + MAP_FRAMES are read, one at a time. seconds:
    start of each frame (`capture_seconds`). sky_mask: H x W 0..1. ground: the picture used
    where there is no sky. focal_px: possible focal lengths (`focal_guesses`), None = unknown.
    exposure_s: of one frame, counted as photographed. Raises SkyTurnError, with the reason,
    instead of drawing trails that would be wrong or mostly invented."""
    if seconds is None:
        raise SkyTurnError("a frame has no capture time, so the turning of the sky is unknown")
    order = sorted(range(len(frames)), key=lambda i: seconds[i])
    t0 = seconds[order[0]]
    seconds = [s - t0 for s in seconds]
    span = seconds[order[-1]]
    photographed = float(np.degrees(TURN_RATE * (span + exposure_s)))
    if target_degrees <= photographed:
        raise SkyTurnError(f"the photos already hold {photographed:.1f} degrees; choose more "
                           "than that")
    h, w = ground.shape[:2]
    mask = np.ones((h, w), np.float32) if sky_mask is None else sky_mask.astype(np.float32)
    sky = mask > 0.5
    if sky.mean() < 0.01:
        raise SkyTurnError("there is no sky to draw trails in; check the horizon")

    def spread(n):
        n = min(n, len(order))
        return [order[i] for i in sorted({round(j * (len(order) - 1) / max(n - 1, 1))
                                          for j in range(n)})]

    fit_on = spread(FIT_FRAMES)
    with ThreadPoolExecutor(2) as ex:
        stars = list(ex.map(lambda i: find_stars(frames[i], mask), fit_on))
    fit = fit_sky_turn(stars, [seconds[i] for i in fit_on], w, h, mask, focal_px)

    target, turned = np.radians(target_degrees), fit.angle_at(span)
    # up to the edge of the mask, so that the blend at the horizon has trails too
    pm = _PoleMap(fit, mask > 0.02, target, turned / 2)
    trails, seen, glow = _star_map(frames, spread(MAP_FRAMES), seconds, pm, sky)
    own = _own_share(seen, pm, target)
    if own < MIN_OWN_PCT:
        raise SkyTurnError(
            f"the camera saw only {own:.0f} % of the stars that {target_degrees:g} degree trails "
            f"need ({MIN_OWN_PCT:.0f} needed): use a smaller angle, a longer sequence or a "
            "wider lens")
    _fill(trails, seen, turned, pm)
    _draw(trails, pm, target, min(FADE_SHARE * target, (target - turned) / 2))

    # back into the picture
    mask = _follow_skyline(mask, np.asarray(ground, np.float32))
    trails = np.concatenate([trails, trails[:, :1]], 1)  # the circle closes
    out = np.empty((h, w, 3), np.float32)
    step = int(np.clip(fit.lens.focal_px / 250, 1, 16))
    gh, gw = glow.shape[:2]

    def put(rows):
        y0, y1 = rows
        gy, gx = np.mgrid[y0:y1 + 2 * step:step, 0:w + 2 * step:step].astype(np.float64)
        rays = fit.lens.to_rays(np.stack([gx, gy], -1)).astype(np.float32)
        away, around = pm.polar(_dense(rays, step, y1 - y0, w))
        x = (pm.column(around) - 0.5).astype(np.float32)
        y = ((away - pm.top) / pm.d_away - 0.5).astype(np.float32)
        x = np.where(x < 0, x + pm.cols, x) if pm.full else x
        v = cv2.remap(trails, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m = np.array([[gw / w, 0, 0.5 * gw / w - 0.5],
                      [0, gh / h, (y0 + 0.5) * gh / h - 0.5]], np.float32)
        v += cv2.warpAffine(glow, m, (w, y1 - y0), flags=cv2.INTER_LINEAR
                            | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        k = mask[y0:y1, :, None]
        out[y0:y1] = v * k + ground[y0:y1] * (1 - k)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(put, _strips(h, 256)))
    peak = float(np.percentile(out[sky].max(1), 100 - BURNT_PCT))
    ev = -float(np.ceil(np.log2(peak) * 100 + 1) / 100) if peak >= 0.99 else 0.0
    out *= 2.0**ev
    pole, front = fit.lens.to_pixels(pm.pole)
    return out, {
        "label": label_for(photographed, target_degrees),
        "photographed_degrees": round(photographed, 2),
        "extended_to_degrees": float(target_degrees),
        "own_stars_pct": round(own, 1), "repeated_stars_pct": round(100 - round(own, 1), 1),
        "exposure_ev": round(ev, 2),
        "lens_fit": {"residual_px": round(fit.residual_px, 3),
                     "stars_found_again_pct": round(fit.matched_pct, 1),
                     "star_pairs": fit.pairs, "focal_px": round(float(fit.lens.focal_px), 1),
                     "pole_xy": [round(float(v), 1) for v in pole] if front else None}}
