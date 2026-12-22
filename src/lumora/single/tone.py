"""Global tone: exposure, contrast, highlights/shadows, whites/blacks, point curves."""

from __future__ import annotations

import numpy as np

from lumora.core.color import luminance
from lumora.core.params import ToneCurve, ToneParams
from lumora.single.filters import smoothstep

_MID_GREY = 0.18


def white_stops(white: float) -> float:
    """Stops from middle grey to white (at least display white)."""
    return float(np.log2(max(white, 1.0) / _MID_GREY))


def expose(img: np.ndarray, ev: float, white: float = 1.0) -> np.ndarray:
    """Exposure in linear light. Darkening holds white: what is white because the sensor or
    the file ran out of range (the sun, the moon, a pale sky) has no detail to bring back
    and would only turn grey. The hold fades out quickly below white and is monotone."""
    if ev >= 0:
        return img * np.float32(2.0 ** ev) if ev else img
    ly = np.log2(np.maximum(luminance(img), 1e-6) / _MID_GREY)
    t = np.clip(ly / white_stops(white), 0, 1)
    return img * np.power(2.0, ev * (1 - t ** 4))[..., None].astype(np.float32, copy=False)


def exposed_white(white: float, ev: float) -> float:
    """Where white is after `expose`."""
    return white * 2.0 ** max(ev, 0.0)


GOLD = 0.35  # stops of green less per stop of darkening


def keep_gold(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Bright yellow that was darkened to `after`, turned towards gold at the same luminance.

    The glow around a low sun is yellow only because red ran out of range; the light is
    orange. Darkened with its ratios kept it would look olive green."""
    r, g, b = (before[..., i] for i in range(3))
    y0, y1 = np.maximum(luminance(before), 1e-6), np.maximum(luminance(after), 1e-6)
    cut = np.clip(np.log2(y0 / y1), 0, 1.5)
    top = np.maximum(np.maximum(r, g), 1e-6)
    ratio = g / np.maximum(r, 1e-6)
    w = (smoothstep(np.log2(y0 / _MID_GREY), 0.3, 1.5)
         * smoothstep((np.minimum(r, g) - b) / top, 0.15, 0.6)
         * smoothstep(ratio, 0.45, 0.75) * (1 - smoothstep(ratio, 1.1, 1.3)))
    if not (w * cut).any():
        return after
    out = after.copy()
    out[..., 1] *= np.power(2.0, -GOLD * cut * w).astype(np.float32, copy=False)
    return out * (y1 / np.maximum(luminance(out), 1e-6))[..., None].astype(np.float32, copy=False)


def apply_tone(img: np.ndarray, p: ToneParams, white: float = 1.0) -> np.ndarray:
    """Exposure in linear light, then region-weighted moves in log2 luminance.

    Works on luminance and scales RGB by the ratio, so hue and saturation are kept. `white`
    is the luminance of white in `img`: pulling highlights or contrast leaves it white.
    """
    out = expose(img, p.exposure_ev, white)
    white = exposed_white(white, p.exposure_ev)
    if not (p.contrast or p.highlights or p.shadows or p.whites or p.blacks):
        return keep_gold(img, out) if p.exposure_ev < 0 else out
    y = np.maximum(luminance(out), 1e-6)
    ly = np.log2(y / _MID_GREY)  # stops from middle grey
    top = white_stops(white)
    hold = np.clip(ly / top, 0, 1) ** 6
    ly = ly * (1.0 + 0.5 * p.contrast * (1 - hold if p.contrast < 0 else 1.0))
    ly += p.shadows * 1.5 * (1 - smoothstep(ly, -6, 0)) * smoothstep(ly, -12, -6)
    if p.highlights < 0:
        # full strength on bright detail, white itself only as far as it is over range
        over = min(-p.highlights, top - white_stops(1.0))
        ly -= -p.highlights * smoothstep(ly, 0, 2.5) * (1 - hold) + over * hold
    else:
        ly += p.highlights * 1.0 * smoothstep(ly, 0, 2.5)
    ly += p.whites * 0.5 * smoothstep(ly, 1.5, 2.5)
    ly += p.blacks * 0.5 * (1 - smoothstep(ly, -8, -5))
    ny = _MID_GREY * np.power(2.0, ly)
    return keep_gold(img, out * (ny / y)[..., None].astype(np.float32, copy=False))


def pchip(points: list[tuple[float, float]], n: int = 4096) -> np.ndarray:
    """Sample a monotone cubic (Fritsch-Carlson) curve through `points` on [0, 1].

    Endpoints (0, 0) and (1, 1) are added when no point sits on x = 0 or x = 1.
    """
    pts = sorted((float(x), float(y)) for x, y in points)
    if pts[0][0] > 0:
        pts.insert(0, (0.0, 0.0))
    if pts[-1][0] < 1:
        pts.append((1.0, 1.0))
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    keep = np.concatenate([[True], np.diff(xs) > 1e-6])
    xs, ys = xs[keep], ys[keep]
    grid = np.linspace(0, 1, n)
    if len(xs) == 2:
        return np.clip(np.interp(grid, xs, ys), 0, 1)
    h = np.diff(xs)
    delta = np.diff(ys) / h
    m = np.zeros_like(xs)
    m[0], m[-1] = delta[0], delta[-1]
    for i in range(1, len(xs) - 1):
        if delta[i - 1] * delta[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    idx = np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, len(xs) - 2)
    t = (grid - xs[idx]) / h[idx]
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    out = (h00 * ys[idx] + h10 * h[idx] * m[idx] + h01 * ys[idx + 1]
           + h11 * h[idx] * m[idx + 1])
    return np.clip(out, 0, 1)


def _lookup(x: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Linearly interpolated table lookup on [0, 1] (much faster than np.interp)."""
    t = table.astype(np.float32, copy=False)
    pos = np.clip(x, 0, 1) * np.float32(len(t) - 1)
    i0 = np.minimum(pos.astype(np.int32), len(t) - 2)
    f = pos - i0
    return t[i0] + f * (t[i0 + 1] - t[i0])


_CURVE_N = 65536


def _linear_domain_table(curves: list[np.ndarray]) -> np.ndarray:
    """Compose encode -> curves (display space) -> decode into one table over sqrt(linear)."""
    u = np.linspace(0, 1, _CURVE_N, dtype=np.float64)
    x = u * u
    disp = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    for t in curves:
        disp = np.interp(disp, np.linspace(0, 1, len(t)), t)
    lin = np.where(disp <= 0.04045, disp / 12.92, np.power((disp + 0.055) / 1.055, 2.4))
    return lin.astype(np.float32)


def apply_curve(img: np.ndarray, c: ToneCurve) -> np.ndarray:
    """Apply point curves in display space. Linear values above 1 keep their excess.

    Implemented as one precomputed 64k table per channel (indexed by sqrt of the linear
    value), so the per-pixel cost is a single lookup.
    """
    if c.is_identity():
        return img
    master = [pchip(c.master)] if c.master else []
    out = np.empty(img.shape, np.float32)
    for ch, pts in enumerate((c.red, c.green, c.blue)):
        table = _linear_domain_table(master + ([pchip(pts)] if pts else []))
        x = img[..., ch]
        v = np.clip(x, 0, 1, dtype=np.float32)
        np.sqrt(v, out=v)
        v *= np.float32(_CURVE_N - 1)
        v += np.float32(0.5)
        res = table[v.astype(np.uint16)]
        res += np.maximum(x - 1.0, 0)
        out[..., ch] = res
    return out
