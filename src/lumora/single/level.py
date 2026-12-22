"""Measure how far a photo is tilted: from the horizon and from vertical lines.

Measurement only: `estimate_level` reports the correction in degrees that, put into
`GeometryParams.rotate_deg`, levels the image (positive = counter-clockwise, the
`apply_geometry` convention), with the evidence behind it. Deciding whether to apply it
(a deliberately tilted shot, a sloping hillside that is not the horizon) is a judgement.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance

MAX_TILT = 20.0  # lines further from horizontal/vertical are not level references
STEEP_DEG = 3.0  # handheld tilt is rarely more; steeper needs better evidence
MAX_ALONE_DEG = 8.0  # nobody holds a camera this far off unnoticed: a shore, a slope, a roof
AGREE_DEG = 2.0  # horizon and verticals further apart than this contradict each other
UNTRUSTED = 0.25  # confidence cap below every auto-apply and warning threshold


def _segments(img: np.ndarray, max_side: int, shortest: float = 1 / 8
              ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    from lumora.core.image import linear_to_srgb

    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    y = linear_to_srgb(np.clip(luminance(small), 0, None))
    y8 = (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)
    y8 = cv2.GaussianBlur(y8, (0, 0), 1.8)
    lo, hi = np.percentile(np.abs(cv2.Sobel(y8, cv2.CV_32F, 1, 1)), [70, 99])
    edges = cv2.Canny(y8, max(5.0, float(lo)), max(20.0, float(hi)))
    sh, sw = y8.shape
    segs = cv2.HoughLinesP(edges, 1, np.pi / 1440, threshold=max(20, sw // 20),
                           minLineLength=max(20, int(sw * shortest)), maxLineGap=max(3, sw // 100))
    segs = np.zeros((0, 4), np.float32) if segs is None else segs.reshape(-1, 4).astype(
        np.float32)
    if not len(segs):
        segs = _long_line(edges)
    return segs, s, cv2.GaussianBlur(y.astype(np.float32), (0, 0), 1.5), edges


def _long_line(edges: np.ndarray) -> np.ndarray:
    """The one near-level line across the frame, if there is one. `HoughLinesP` samples edge
    pixels at random and now and then misses even a clean horizon above busy water."""
    h, w = edges.shape
    t = np.radians(MAX_TILT)
    found = cv2.HoughLines(edges, 1, np.pi / 1440, max(20, w // 3), min_theta=np.pi / 2 - t,
                           max_theta=np.pi / 2 + t)
    if found is None or not found.size:
        return np.zeros((0, 4), np.float32)
    rho, theta = found.reshape(-1, found.shape[-1])[0, :2]
    left, right = ((rho - x * np.cos(theta)) / np.sin(theta) for x in (0, w - 1))
    if _support(edges, float(np.degrees(np.arctan2(right - left, w - 1))),
                float(left + right) / 2) < 0.5 * w:
        return np.zeros((0, 4), np.float32)
    return np.array([[0, left, w - 1, right]], np.float32)


def _contrast(y: np.ndarray, seg: np.ndarray, offset: float = 3.0) -> float:
    """Mean brightness difference across a segment (a real horizon separates two regions;
    texture edges do not)."""
    x0, y0, x1, y1 = seg
    n = max(8, int(np.hypot(x1 - x0, y1 - y0) / 2))
    t = np.linspace(0.1, 0.9, n)
    xs, ys = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
    nx, ny = -(y1 - y0), x1 - x0
    norm = max(np.hypot(nx, ny), 1e-6)
    nx, ny = nx / norm * offset, ny / norm * offset
    h, w = y.shape

    def sample(px, py):
        px = np.clip(np.round(px).astype(int), 0, w - 1)
        py = np.clip(np.round(py).astype(int), 0, h - 1)
        return y[py, px]

    return float(abs(np.mean(sample(xs + nx, ys + ny) - sample(xs - nx, ys - ny))))


def _refine(y: np.ndarray, segs: np.ndarray, vertical: bool, reach: int = 4
            ) -> float | None:
    """Sub-pixel angle of the brightness step along `segs`: at points every 2 px along each
    segment, the strongest gradient across it (parabolic peak), then a line fit with outliers
    dropped. Hough endpoints are whole pixels; this pins a long line's angle to a few
    hundredths of a degree. Returns the tilt in the estimate_level convention."""
    h, w = y.shape
    gy, gx = np.gradient(y)
    offs = np.arange(-reach, reach + 1, dtype=np.float32)
    angles, weights = [], []
    for x0, y0, x1, y1 in segs:
        d = np.array([x1 - x0, y1 - y0], np.float32)
        n = float(np.hypot(*d))
        if n < 8:
            continue
        d /= n
        nrm = np.array([-d[1], d[0]], np.float32)
        pts = []
        for t in np.arange(2.0, n - 2.0, 2.0):
            c = np.array([x0, y0], np.float32) + d * t
            px = c[0] + offs * nrm[0]
            py = c[1] + offs * nrm[1]
            if px.min() < 1 or py.min() < 1 or px.max() > w - 2 or py.max() > h - 2:
                continue
            xi, yi = np.round(px).astype(int), np.round(py).astype(int)
            g = np.abs(gx[yi, xi] * nrm[0] + gy[yi, xi] * nrm[1])
            k = float(np.argmax(g))
            ki = int(k)
            if 0 < ki < len(g) - 1:
                den = g[ki - 1] - 2 * g[ki] + g[ki + 1]
                if den < 0:
                    k = ki + 0.5 * (g[ki - 1] - g[ki + 1]) / den
            pts.append(c + nrm * (k - reach))
        if len(pts) < 5:
            continue
        p = np.array(pts, np.float64)
        keep = np.ones(len(p), bool)
        for _ in range(3):
            q = p[keep]
            mu = q.mean(0)
            _, _, vt = np.linalg.svd(q - mu)
            res = np.abs((p - mu) @ vt[1])
            keep = res <= max(0.75, 2.5 * float(np.median(res[keep])))
        direction = vt[0] if vt[0] @ d >= 0 else -vt[0]
        a = float(np.degrees(np.arctan2(direction[1], direction[0])))
        a = (a + 90) % 180 - 90
        if vertical:
            a = a - 90 if a > 0 else a + 90
        angles.append(a)
        weights.append(float(keep.sum()) * n)  # long, clean segments count most
    if not angles:
        return None
    return float(np.average(angles, weights=weights))


def _peak(values: np.ndarray, weights: np.ndarray, bw: float = 0.3) -> float:
    """Angle with the most weight within +-bw degrees, refined by a weighted mean."""
    grid = np.arange(-MAX_TILT, MAX_TILT + 0.01, 0.05)
    dens = (weights[None, :] * np.exp(-0.5 * ((grid[:, None] - values[None, :]) / bw) ** 2)
            ).sum(1)
    g = grid[int(np.argmax(dens))]
    near = np.abs(values - g) < 2 * bw
    return float(np.average(values[near], weights=weights[near]))


def _line_share(segs: np.ndarray, deg: float, weights: np.ndarray, width: float,
                band: float) -> float:
    """Share of the weight lying on one line at DEG: near 1 for a horizon, low for a stack
    of parallel edges (railings, stairs, shelves)."""
    mx, my = segs[:, [0, 2]].mean(1), segs[:, [1, 3]].mean(1)
    ys = my + np.tan(np.radians(deg)) * (width / 2 - mx)
    near = np.abs(ys[:, None] - ys[None, :]) <= band
    return float((near * weights[None, :]).sum(1).max() / max(weights.sum(), 1e-9))


def _support(edges: np.ndarray, deg: float, y_mid: float, reach: int = 2) -> float:
    """Columns in which an edge lies on the line at DEG through (centre, Y_MID), beyond what
    the texture next to the line gives by chance. The line search returns whole-pixel pieces
    of a nearly level line at slightly different angles; the pixels themselves do not lie."""
    h, w = edges.shape
    x = np.arange(w)
    line = y_mid + np.tan(np.radians(deg)) * (x - w / 2)

    def hits(offset: int) -> float:
        rows = np.round(line + offset).astype(int)[None] + np.arange(-reach, reach + 1)[:, None]
        ok = (rows >= 0) & (rows < h)
        return float((ok & (edges[np.clip(rows, 0, h - 1), x[None]] > 0)).any(0).sum())

    step = 3 * reach + 2
    return max(0.0, hits(0) - max(hits(-step), hits(step)))


def _judge(fams: dict[str, tuple[float, float]], share: float, width: float
           ) -> tuple[str, float]:
    """Which family to trust and how much (issue #180).

    A steep angle is only believable on its own when it comes from one long line; parallel
    diagonals are railings or stairs. When horizon and verticals disagree, straight
    verticals beat a steep "horizon"; otherwise nobody is trusted."""
    hdeg, hpx = fams.get("horizon", (0.0, 0.0))
    vdeg, vpx = fams.get("verticals", (0.0, 0.0))
    # horizons are the stronger cue for landscapes; verticals win only when clearly longer
    src = "horizon" if hpx * 1.5 >= vpx else "verticals"
    conf = {"horizon": min(1.0, hpx / (0.6 * width)), "verticals": min(1.0, vpx / (0.6 * width))}
    if "horizon" in fams and abs(hdeg) > STEEP_DEG and share < 0.6:
        conf["horizon"] = min(conf["horizon"], UNTRUSTED * share / 0.6)
    solid = min(hpx, vpx) >= 0.25 * width
    if len(fams) == 2 and solid and abs(hdeg - vdeg) > AGREE_DEG:
        if abs(vdeg) <= 1.0 and abs(hdeg) > STEEP_DEG:
            src = "verticals"
        elif abs(hdeg) <= 1.0 and abs(vdeg) > STEEP_DEG:
            src = "horizon"
        else:
            conf = {k: min(c, UNTRUSTED) for k, c in conf.items()}
    lone = len(fams) < 2 or abs(hdeg - vdeg) > AGREE_DEG
    if abs(fams[src][0]) > MAX_ALONE_DEG and lone:
        conf[src] = min(conf[src], UNTRUSTED)
    return src, conf[src]


def estimate_level(img: np.ndarray, max_side: int = 1000) -> dict:
    """Return {'rotate_deg', 'source' ('horizon' | 'verticals' | None), 'confidence' 0..1,
    'horizon_deg', 'verticals_deg', 'horizon_px', 'verticals_px', 'horizon_y'}.

    Angles are the correction for `rotate_deg`; *_px is the total length of agreeing lines
    (analysed size); horizon_y is the horizon height at the centre (0..1 from the top)."""
    segs, s, y, edges = _segments(img, max_side)
    h, w = img.shape[:2]
    sw = w * s
    out = {"rotate_deg": 0.0, "source": None, "confidence": 0.0, "horizon_deg": None,
           "verticals_deg": None, "horizon_px": 0.0, "verticals_px": 0.0, "horizon_y": None}
    if len(segs) == 0:
        return out
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    length = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx))  # image coords, y down
    ang = (ang + 90) % 180 - 90  # -90..90
    contrast = np.array([_contrast(y, sg) for sg in segs])
    # long lines with a clear brightness step dominate; texture edges barely count
    weight = length**2 * contrast
    horiz = np.abs(ang) <= MAX_TILT
    vert = np.abs(np.abs(ang) - 90) <= MAX_TILT
    fams: dict[str, tuple[float, float]] = {}
    share = 1.0
    if horiz.any() and weight[horiz].sum() > 0:
        a, wt = ang[horiz], weight[horiz]
        med = _peak(a, wt)
        agree = np.abs(a - med) < 0.6
        med = _refine(y, segs[horiz][agree], False) or med
        px = float(length[horiz][agree].sum())
        hs = segs[horiz][agree]
        mx, my = hs[:, [0, 2]].mean(1), hs[:, [1, 3]].mean(1)
        ys = my + np.tan(np.radians(med)) * (sw / 2 - mx)
        share = _line_share(hs, med, wt[agree], sw, 0.03 * h * s)
        mid = float(np.average(ys, weights=wt[agree]))
        half = np.tan(np.radians(med)) * sw / 2
        whole = _refine(y, np.array([[2, mid - half, sw - 3, mid + half]], np.float32), False, 6)
        px = max(px, _support(edges, med, mid))
        if whole is not None and abs(whole - med) < 0.6 and share > 0.6:
            # one line across the frame: its full length pins the angle
            got, at = max((_support(edges, whole, mid + d), mid + d) for d in range(-3, 4))
            if got >= max(0.5 * sw, 0.95 * _support(edges, med, mid)):
                med, mid, px = whole, at, max(px, got)
        fams["horizon"] = (med, px)
        out["horizon_y"] = round(mid / (h * s), 4)
    if vert.any() and weight[vert].sum() > 0:
        # tilt of near-vertical lines, same sign convention as the horizon
        a = np.where(ang[vert] > 0, ang[vert] - 90, ang[vert] + 90)
        med = _peak(a, weight[vert])
        agree = np.abs(a - med) < 0.6
        med = _refine(y, segs[vert][agree], True) or med
        fams["verticals"] = (med, float(length[vert][agree].sum()))
    for k, (deg, px) in fams.items():
        out[f"{k}_deg"] = round(deg, 3)
        out[f"{k}_px"] = round(px, 1)
    if fams:
        src, conf = _judge(fams, share, sw)
        out["source"] = src
        out["rotate_deg"] = round(fams[src][0], 3)
        out["confidence"] = round(float(conf), 3)
    return out


def for_portrait(level: dict) -> dict:
    """`level` of a photo with a face. Railings, roofs and stairs behind a person run at any
    angle, and nobody holds a portrait 7 degrees off by accident, so a steep "horizon" is
    reported but not trusted."""
    if abs(level["rotate_deg"]) <= STEEP_DEG:
        return level
    return {**level, "confidence": min(level["confidence"], UNTRUSTED)}


UPRIGHT_SHORTEST = 1 / 16  # of the width: window frames count
UPRIGHT_LINES = 5  # agreeing lines for full confidence: a tapering tower has only two
UPRIGHT_MIN_SPREAD = 0.25  # lines this far apart (of the width) show whether they converge


def estimate_upright(img: np.ndarray, max_side: int = 1000) -> dict:
    """What makes vertical lines vertical and parallel (a camera tilted up or down).

    Near-vertical lines meet in a vanishing point. Returns the rotation that puts it straight
    above or below the centre and the `perspective_v` that moves it to infinity, for
    `GeometryParams`: {'rotate_deg', 'perspective_v', 'confidence' 0..1, 'lines',
    'convergence_deg' (angle between the outermost lines), 'spread' (their distance, share of
    the width)}. Leaning trees or a tower that really leans fool it: a judgement decides."""
    from lumora.core.params import GeometryParams
    from lumora.single.lens import _PERSPECTIVE_K

    out = {"rotate_deg": 0.0, "perspective_v": 0.0, "confidence": 0.0, "lines": 0,
           "convergence_deg": 0.0, "spread": 0.0}
    segs, s, y, _ = _segments(img, max_side, UPRIGHT_SHORTEST)
    h, w = y.shape
    if not len(segs):
        return out
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    segs = segs[np.abs(ang - 90) <= MAX_TILT]
    half = np.hypot(w / 2.0, h / 2.0)
    rows, mids, weight, tilts = [], [], [], []
    for sg in segs:
        n = float(np.hypot(sg[2] - sg[0], sg[3] - sg[1]))
        c = _contrast(y, sg)
        tilt = _refine(y, sg[None], True)
        if c < 0.02 or tilt is None:
            continue
        mid = np.array([(sg[0] + sg[2] - w + 1) / 2, (sg[1] + sg[3] - h + 1) / 2]) / half
        t = np.radians(tilt)
        d = np.array([-np.sin(t), np.cos(t)])  # along the line, y down
        rows.append([d[1], -d[0], -(d[1] * mid[0] - d[0] * mid[1])])
        mids.append(mid[0] * half / w)
        weight.append(n * n * min(c, 0.3))
        tilts.append(tilt)
    if len(rows) < 2:
        return out
    lines, wt = np.array(rows), np.array(weight)
    mids, tilts = np.array(mids), np.array(tilts)

    def vanishing(wts):
        _, _, vt = np.linalg.svd(lines * np.sqrt(wts)[:, None])
        return vt[-1]

    def miss(vp):
        """Angle between each line and the direction to the point, in degrees."""
        # the point of each line at the height of the centre (none of them is near level)
        pts = np.stack([-lines[:, 2] / lines[:, 0], np.zeros(len(lines))], 1)
        to = vp[:2] - vp[2] * pts
        d = np.stack([-lines[:, 1], lines[:, 0]], 1)
        cross = np.abs(to[:, 0] * d[:, 1] - to[:, 1] * d[:, 0])
        return np.degrees(np.arcsin(np.clip(cross / np.maximum(
            np.hypot(to[:, 0], to[:, 1]), 1e-9), 0, 1)))

    best, support = None, -1.0
    strong = np.argsort(-wt, kind="stable")[:40]
    for n, i in enumerate(strong):  # pairs of lines propose a point; the best is agreed on
        for j in strong[n + 1:]:
            vp = np.cross(lines[i], lines[j])
            if np.linalg.norm(vp) < 1e-9 or abs(vp[0]) > np.tan(np.radians(MAX_TILT)) * abs(vp[1]):
                continue
            got = float(wt[miss(vp) < 0.5].sum())
            if got > support:
                best, support = vp, got
    if best is None:
        return out
    agree = miss(best) < 0.5
    vp = vanishing(np.where(agree, wt, 0))
    if vp[1] < 0:
        vp = -vp
    roll = float(np.degrees(np.arctan2(vp[0], vp[1])))  # direction to the point vs straight down
    v = float(-vp[2] / np.hypot(vp[0], vp[1]) / _PERSPECTIVE_K)
    spread = float(np.ptp(mids[agree]))
    if spread < UPRIGHT_MIN_SPREAD:
        v = 0.0  # lines side by side show the tilt only
        roll = float(-np.average(tilts[agree], weights=wt[agree]))
    # pieces of one line cross the centre height at one place
    at = np.sort(-lines[agree, 2] / lines[agree, 0] * half / w)
    distinct = 1 + int((np.diff(at) > 0.01).sum())
    lo, hi = np.argmin(mids[agree]), np.argmax(mids[agree])
    limit = GeometryParams.model_fields["perspective_v"].metadata[1].le
    out.update(rotate_deg=round(-roll, 3), perspective_v=round(float(np.clip(v, -limit, limit)), 3),
               lines=distinct, spread=round(spread, 3),
               convergence_deg=round(float(abs(tilts[agree][lo] - tilts[agree][hi])), 2))
    seen = min(1.0, float(wt[agree].sum()) / (0.02 * h * h))
    out["confidence"] = round(float(seen * float(wt[agree].sum() / wt.sum())
                              * min(1.0, spread / UPRIGHT_MIN_SPREAD)
                              * min(1.0, distinct / UPRIGHT_LINES)), 3)
    return out
