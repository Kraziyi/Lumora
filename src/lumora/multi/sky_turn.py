"""Lens and turning sky of a fixed camera, fitted from the stars of a sequence.

On a tripod every star keeps its place on the sky while the whole sky turns about the
celestial pole, 15.04 degrees an hour. So one lens, one pole and the capture times explain
where every star stands in every frame. `fit_sky_turn` finds them: a search over all pole
directions on two frames (and over focal lengths, when the sensor size is not known), then
least squares over pairs of frames further and further apart.

The rest of Lumora should use only three things: `lens.to_rays(xy)` (pixel to sky direction),
`lens.to_pixels(rays)` (back, plus whether the lens can see it) and `SkyTurn.turn(rays,
angle)`. The lens here is a small one for this purpose (straight-line projection, three
distortion terms, free centre). It has the same two methods as the lens model of the
multi-camera sky alignment (`multi/skymap.py`, pull request 96, not merged when this was
written), so it can be exchanged for that one later.

A poor fit would draw wrong trails, so the fit is measured on the frames and refused with a
`SkyTurnError` that says why. NumPy + OpenCV only, no random numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

SIDEREAL_DAY_S = 86164.09
TURN_RATE = 2 * np.pi / SIDEREAL_DAY_S  # radians per second
MIN_TURN_DEG = 2.0
MIN_STARS = 25
MIN_MATCHED_PCT = 40.0
SENSOR_WIDTHS_MM = (36.0, 23.5, 22.3, 17.3, 43.8, 13.2)  # long side: full frame, APS-C, ...


class SkyTurnError(ValueError):
    """The sequence does not allow a trustworthy fit; the message says why."""


# ---- lens ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class RadialLens:
    """Straight-line projection with r_d = r (1 + k1 r^2 + k2 r^4 + k3 r^6), r in focal
    lengths, about a free centre. Camera axes: x right, y down, z forward."""

    focal_px: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0

    def to_rays(self, xy: np.ndarray) -> np.ndarray:
        """... x 2 pixel positions -> ... x 3 unit directions."""
        d = (np.asarray(xy, np.float64) - (self.cx, self.cy)) / self.focal_px
        rd = np.hypot(d[..., 0], d[..., 1])
        r = rd.copy()
        for _ in range(12):  # Newton
            q = r * r
            f = r * (1 + q * (self.k1 + q * (self.k2 + q * self.k3))) - rd
            slope = 1 + q * (3 * self.k1 + q * (5 * self.k2 + q * 7 * self.k3))
            r = np.clip(r - f / np.maximum(slope, 0.2), 0, 3 * rd)
        u = d * (r / np.maximum(rd, 1e-12))[..., None]
        v = np.concatenate([u, np.ones(u.shape[:-1] + (1,))], -1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def to_pixels(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """... x 3 directions -> (... x 2 pixel positions, whether the lens can see them)."""
        rays = np.asarray(rays, np.float64)
        ok = rays[..., 2] > 0.1 * np.linalg.norm(rays, axis=-1)
        u = rays[..., :2] / np.where(ok, rays[..., 2], 1.0)[..., None]
        q = (u**2).sum(-1)
        scale = 1 + q * (self.k1 + q * (self.k2 + q * self.k3))
        ok &= 1 + q * (3 * self.k1 + q * (5 * self.k2 + q * 7 * self.k3)) > 0
        xy = u * (scale * self.focal_px)[..., None] + (self.cx, self.cy)
        return np.where(ok[..., None], xy, -1e6), ok


def rotate(rays: np.ndarray, axis: np.ndarray, angle) -> np.ndarray:
    """Directions turned by `angle` (radians, a number or one per ray) about `axis`."""
    a = np.asarray(angle, np.float64)[..., None]
    along = (rays @ axis)[..., None] * axis
    return along + (rays - along) * np.cos(a) + np.cross(axis, rays) * np.sin(a)


@dataclass(frozen=True)
class SkyTurn:
    """The fitted lens and pole, with the numbers that say how good the fit is."""

    lens: RadialLens
    axis: np.ndarray  # unit direction the sky turns about, right-handed, in camera axes
    rate: float  # measured turning speed over the sidereal one, close to 1
    residual_px: float  # median distance between predicted and found stars
    matched_pct: float  # stars of the first frame found again in the last one
    pairs: int  # star pairs behind the fit

    def turn(self, rays: np.ndarray, angle) -> np.ndarray:
        """Where directions stand after the sky has turned by `angle` radians."""
        return rotate(rays, self.axis, angle)

    def angle_at(self, seconds: float) -> float:
        return TURN_RATE * self.rate * seconds


# ---- stars --------------------------------------------------------------------------------

def find_stars(img: np.ndarray, sky_mask: np.ndarray | None = None, max_stars: int = 1200
               ) -> np.ndarray:
    """N x 3 (x, y, brightness) of the stars in the sky, brightest first, spread over the
    picture. The blur grows with the picture, so short star arcs count as one star."""
    y = np.asarray(img, np.float32).mean(2)
    h, w = y.shape
    s = max(0.8, max(h, w) / 2000)
    y = cv2.GaussianBlur(y, (0, 0), s)
    d = y - cv2.GaussianBlur(y, (0, 0), 4 * s)
    half = max(2, round(2.5 * s))
    box = np.ones((4 * half + 1, 4 * half + 1), np.uint8)
    ok = np.ones((h, w), bool)
    if sky_mask is not None:
        ok = cv2.erode((sky_mask > 0.5).astype(np.uint8), box, borderValue=1) > 0
    if ok.sum() < 100:
        return np.zeros((0, 3))
    some = d[ok][:: max(1, int(ok.sum()) // 200_000)]
    noise = 1.4826 * float(np.median(np.abs(some - np.median(some))))
    peak = (d > max(8 * noise, 1e-6)) & ok & (d >= cv2.dilate(d, box))
    peak[:half + 1] = peak[-half - 1:] = False
    peak[:, :half + 1] = peak[:, -half - 1:] = False
    ys, xs = np.nonzero(peak)
    if not len(ys):
        return np.zeros((0, 3))
    order = np.argsort(-d[ys, xs], kind="stable")
    cell = (ys * 8 // h) * 8 + xs * 8 // w  # an even share per cell of an 8 x 8 grid
    rank = np.empty(len(ys), int)
    for c in np.unique(cell):
        idx = order[cell[order] == c]
        rank[idx] = np.arange(len(idx))
    keep = order[np.argsort(rank[order], kind="stable")][:max_stars]
    g = np.arange(-half, half + 1)
    win = np.stack([d[a - half:a + half + 1, b - half:b + half + 1]
                    for a, b in zip(ys[keep], xs[keep], strict=True)])
    win = np.clip(win - 0.1 * win.max((1, 2), keepdims=True), 0, None)
    t = win.sum((1, 2))
    out = np.stack([xs[keep] + (win * g).sum((1, 2)) / t,
                    ys[keep] + (win * g[:, None]).sum((1, 2)) / t, t], 1)
    return out[np.argsort(-out[:, 2], kind="stable")]


# ---- fit ----------------------------------------------------------------------------------

def _nearest(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each point of a: distance to and index of the nearest point of b."""
    dist, idx = np.empty(len(a)), np.empty(len(a), int)
    for i in range(0, len(a), 512):
        d2 = ((a[i:i + 512, None] - b[None]) ** 2).sum(2)
        idx[i:i + 512] = d2.argmin(1)
        dist[i:i + 512] = np.sqrt(d2.min(1))
    return dist, idx


def _sphere(step_deg: float) -> np.ndarray:
    """Directions about `step_deg` apart over the whole sphere (Fibonacci spiral)."""
    n = int(4 * np.pi / np.radians(step_deg) ** 2)
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def _search(a, b, angle, focals, w, h, tol) -> list[tuple[float, float, np.ndarray]]:
    """(score, focal, pole) of the best pole per focal length, best first. Score: share of the
    stars of `a` with a star of `b` within `tol` px of where they should be, above chance."""
    cell = tol / 3
    gh, gw = int(h / cell) + 2, int(w / cell) + 2
    far = np.ones((gh, gw), np.uint8)
    far[np.round(b[:, 1] / cell).astype(int), np.round(b[:, 0] / cell).astype(int)] = 0
    near = cv2.distanceTransform(far, cv2.DIST_L2, 5) * cell < tol
    chance = float(near.mean())
    axes = _sphere(4.0)
    out = []
    for f in focals:
        lens = RadialLens(f, (w - 1) / 2, (h - 1) / 2)
        rays = lens.to_rays(a[:300, :2])
        best = (-1.0, f, axes[0])
        for ax in np.array_split(axes, 16):
            along = (rays @ ax.T).T[..., None] * ax[:, None]
            r = along + (rays[None] - along) * np.cos(angle) \
                + np.cross(ax[:, None], rays[None]) * np.sin(angle)
            xy, _ = lens.to_pixels(r)
            inside = (xy > 0).all(2) & (xy[..., 0] < w - 1) & (xy[..., 1] < h - 1)
            gx = np.where(inside, xy[..., 0] / cell, 0).round().astype(int)
            gy = np.where(inside, xy[..., 1] / cell, 0).round().astype(int)
            hit = (near[gy, gx] & inside).sum(1)
            score = np.where(inside.sum(1) > 0.4 * len(rays),
                             hit / np.maximum(inside.sum(1), 1), 0) - chance
            i = int(score.argmax())
            if score[i] > best[0]:
                best = (float(score[i]), f, ax[i])
        out.append(best)
    return sorted(out, key=lambda t: -t[0])


def _basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = np.eye(3)[int(np.argmin(np.abs(axis)))]
    u = np.cross(axis, e)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _refine(matches, lens: RadialLens, axis: np.ndarray, rate: float, w: int, h: int,
            scale: float) -> tuple[RadialLens, np.ndarray, float]:
    """Least squares (Levenberg-Marquardt, soft L1 beyond `scale` px) over matched stars.
    matches: (xy in one frame, xy in the other, seconds between them)."""
    a = np.concatenate([m[0] for m in matches])
    b = np.concatenate([m[1] for m in matches])
    t = np.concatenate([np.full(len(m[0]), m[2]) for m in matches])
    u, v = _basis(axis)
    side, mx, my = max(w, h), (w - 1) / 2, (h - 1) / 2
    # log focal, k1..k3, centre off the middle, pole along u and v, turning speed - 1; what
    # few stars cannot decide stays near a plain lens and the speed of the clock
    p = np.array([0, lens.k1, lens.k2, lens.k3, (lens.cx - mx) / side, (lens.cy - my) / side,
                  0, 0, rate - 1])
    width = np.array([10, 0.3, 0.3, 0.3, 0.02, 0.02, 10, 10, 1e-3])

    def unpack(p):
        ln = RadialLens(lens.focal_px * float(np.exp(p[0])), mx + p[4] * side,
                        my + p[5] * side, *map(float, p[1:4]))
        ax = axis + p[6] * u + p[7] * v
        return ln, ax / np.linalg.norm(ax), 1.0 + float(p[8])

    def resid(p):
        ln, ax, r = unpack(p)
        xy, ok = ln.to_pixels(rotate(ln.to_rays(a), ax, TURN_RATE * r * t))
        d = np.where(ok[:, None], xy - b, 10 * scale)
        return np.concatenate([d.ravel(), p / width * scale])

    def cost(r):
        return float((np.sqrt(1 + (r / scale) ** 2) - 1).sum())

    lam, r = 1e-3, resid(p)
    c = cost(r)
    for _ in range(25):
        k = (1 + (r / scale) ** 2) ** -0.25  # square root of the soft L1 weight
        jac = np.stack([(resid(p + 1e-6 * e) - r) / 1e-6 for e in np.eye(len(p))], 1)
        jw = jac * k[:, None]
        m, g = jw.T @ jw, jw.T @ (r * k)
        gain = 0.0
        for _ in range(8):
            q = p - np.linalg.solve(m + lam * np.diag(np.diag(m) + 1e-12), g)
            new = resid(q)
            if (cn := cost(new)) < c:
                gain, p, r, c, lam = c - cn, q, new, cn, lam / 5
                break
            lam *= 5
        if gain < 1e-7 * c:
            break
    return unpack(p)


def _matches(stars, seconds, pairs, lens, axis, rate, tol):
    out = []
    for i, j in pairs:
        a, b, t = stars[i][:300], stars[j], seconds[j] - seconds[i]
        xy, _ = lens.to_pixels(rotate(lens.to_rays(a[:, :2]), axis, TURN_RATE * rate * t))
        dist, k = _nearest(xy, b[:, :2])
        g = dist < tol
        out.append((a[g, :2], b[k[g], :2], t))
    return out


def _pairs(upto: int) -> list[tuple[int, int]]:
    """Neighbours, plus every frame against the first and the last."""
    last = upto - 1
    return sorted({(i, i + 1) for i in range(last)} | {(0, i) for i in range(1, upto)}
                  | {(i, last) for i in range(last)})


def _found_again(a, b, t, lens, axis, rate, tol, sky, w, h) -> tuple[int, int]:
    """Stars of `a` that should stand in the sky of the other frame, and how many do."""
    xy, ok = lens.to_pixels(rotate(lens.to_rays(a[:300, :2]), axis, TURN_RATE * rate * t))
    m = max(w, h) / 50
    ok &= (xy > m).all(1) & (xy[:, 0] < w - m) & (xy[:, 1] < h - m)
    xy = xy[ok]
    if sky is not None and len(xy):
        sy, sx = sky.shape
        xy = xy[sky[(xy[:, 1] * sy / h).astype(int), (xy[:, 0] * sx / w).astype(int)] > 0]
    return len(xy), int((_nearest(xy, b[:, :2])[0] < tol).sum()) if len(xy) else 0


def fit_sky_turn(stars: Sequence[np.ndarray], seconds: Sequence[float], width: int,
                 height: int, sky_mask: np.ndarray | None = None,
                 focal_px: Sequence[float] | None = None) -> SkyTurn:
    """Lens and pole from the stars (`find_stars`) of a few frames spread over a sequence,
    in order of time. focal_px: possible focal lengths in pixels; None tries all from very
    wide to a short telephoto. Raises SkyTurnError when the result cannot be trusted."""
    stars = [np.asarray(s, np.float64) for s in stars]
    fewest = min((len(s) for s in stars), default=0)
    if len(stars) < 2 or fewest < MIN_STARS:
        raise SkyTurnError(f"too few stars to fit the lens ({fewest} in one frame, "
                           f"{MIN_STARS} needed)")
    side = max(width, height)
    span = seconds[-1] - seconds[0]
    turned = np.degrees(TURN_RATE * span)
    if turned < MIN_TURN_DEG:
        raise SkyTurnError(f"the sky turned only {turned:.1f} degrees, {MIN_TURN_DEG:g} are "
                           "needed to find the pole")
    focals = list(focal_px or side * 0.25 * 1.12 ** np.arange(22))
    unit = max(1.0, side / 2000)  # px that count as one at this size
    # two frames in which stars moved clearly, but not so far that the 4 degree grid misses
    tol = 1.5 * unit
    first = sorted(range(1, len(stars)), key=lambda j: abs(
        TURN_RATE * (seconds[j] - seconds[0]) * float(np.median(focals)) - 12 * tol))[0]
    angle = TURN_RATE * (seconds[first] - seconds[0])
    starts = _search(stars[0], stars[first], angle, focals, width, height, tol)
    sky = None if sky_mask is None else sky_mask > 0.5
    best: SkyTurn | None = None
    n = len(stars)
    for _, f, axis in starts[:5]:
        lens, rate = RadialLens(f, (width - 1) / 2, (height - 1) / 2), 1.0
        # frames further and further apart, tolerance tighter and tighter
        for step, upto in enumerate([*range(first + 1, n + 1), n, n, n]):
            limit = unit * max(1.0, 2.5 - 0.25 * step)
            got = _matches(stars, seconds, _pairs(upto), lens, axis, rate, limit)
            if sum(len(m[0]) for m in got) < MIN_STARS:
                break
            lens, axis, rate = _refine(got, lens, axis, rate, width, height, 0.3 * unit)
        else:
            got = _matches(stars, seconds, _pairs(n), lens, axis, rate, unit)
            err = np.concatenate([np.hypot(*(lens.to_pixels(rotate(
                lens.to_rays(a), axis, TURN_RATE * rate * t))[0] - b).T) for a, b, t in got])
            due, found = _found_again(stars[0], stars[-1], span, lens, axis, rate, unit, sky,
                                      width, height)
            pct = 100 * found / max(due, 1)
            if len(err) and due >= 10 and (best is None or pct > best.matched_pct):
                best = SkyTurn(lens, axis, rate, float(np.median(err)), pct, len(err))
            if pct > 75:
                break
    if best is None or best.matched_pct < MIN_MATCHED_PCT:
        if (_nearest(stars[0][:300, :2], stars[-1][:, :2])[0] < unit).mean() > 0.5:
            raise SkyTurnError("the stars stay in place from frame to frame: was the camera on "
                               "a tracker? Only a fixed camera records star trails")
        raise SkyTurnError(
            "no lens and pole put the same stars in the first and the last frame ("
            f"{best.matched_pct if best else 0:.0f} % found, {MIN_MATCHED_PCT:.0f} needed): "
            "the camera moved, the frames are cloudy, or the lens is a fisheye")
    limit = 0.45 * unit
    if best.residual_px > limit or abs(best.rate - 1) > 0.01:
        raise SkyTurnError(
            f"the lens fit is too rough: stars stand {best.residual_px:.2f} px from where they "
            f"should be ({limit:.2f} allowed), turning speed {best.rate:.3f} of the clock's")
    return best
