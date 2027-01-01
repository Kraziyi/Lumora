"""Letters of the print along the edge of 35 mm film, drawn from strokes.

The letterforms are those of NegativeConverter (github.com/lexluthor0304/NegativeConverter,
`edgeGlyphs.js`, MIT, Copyright (c) 2025 lex; docs/licenses.md), which drew them after scans of
real film. A letter stands in a box one capital high (y grows downwards) and is a function of
its width `w` and of half its stroke `t`. No font of the system is used, so every computer
draws the same print.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from math import atan2, cos, degrees, hypot, radians, sin

import numpy as np

Stroke = tuple  # ("L", x1, y1, x2, y2, width) or ("A", cx, cy, rx, ry, from, to) in degrees
Glyph = tuple[float, Callable[[float, float], list[Stroke]]]


def _line(x1, y1, x2, y2, width=1.0) -> Stroke:
    return ("L", x1, y1, x2, y2, width)


def _arc(cx, cy, rx, ry, a0, a1) -> Stroke:
    return ("A", cx, cy, max(0.001, rx), max(0.001, ry), a0, a1)


def _path(*points) -> list[Stroke]:
    return [_line(*a, *b) for a, b in zip(points, points[1:], strict=False)]


def _round_path(k: float, t: float, *points) -> list[Stroke]:
    """Level and upright strokes whose inner corners are quarter arcs of radius k."""
    def unit(p, q):
        n = hypot(q[0] - p[0], q[1] - p[1]) or 1
        return (q[0] - p[0]) / n, (q[1] - p[1]) / n

    def length(p, q):
        return hypot(q[0] - p[0], q[1] - p[1])

    out, at, inset = [], points[0], 0.0
    for i in range(1, len(points)):
        v = points[i]
        d1 = unit(points[i - 1], v)
        start = (at[0] + d1[0] * inset, at[1] + d1[1] * inset)
        if i + 1 == len(points):
            out.append(_line(*start, *v))
            break
        after = points[i + 1]
        d2 = unit(v, after)
        r = min(k, length(points[i - 1], v) / 2, length(v, after) / 2)
        a = (v[0] - d1[0] * r, v[1] - d1[1] * r)
        b = (v[0] + d2[0] * r, v[1] + d2[1] * r)
        c = (a[0] + d2[0] * r, a[1] + d2[1] * r)
        # square ends run on by half a stroke: stop that much short of the arc
        end = (a[0] - d1[0] * min(t, r), a[1] - d1[1] * min(t, r))
        if (end[0] - start[0]) * d1[0] + (end[1] - start[1]) * d1[1] > 1e-9:
            out.append(_line(*start, *end))
        elif length(at, a) > 1e-9:
            m = ((at[0] + a[0]) / 2, (at[1] + a[1]) / 2)
            out.append(_line(*m, *m))
        p0, p1 = (round(degrees(atan2(p[1] - c[1], p[0] - c[0]))) % 360 for p in (a, b))
        a0 = p0 if (p1 - p0) % 360 == 90 else p1
        out.append(_arc(*c, r, r, a0, a0 + 90))
        at, inset = b, min(t, r)
    return out


def _five(w, t):
    rx, cy = w / 2 - t, 0.665
    ry, x = 1 - t - cy, t + 0.02
    a = radians(262)
    return [_line(w - t, t, x, t), _line(x, t, x, 0.38),
            _line(x, 0.38, w / 2 + rx * cos(a), cy + ry * sin(a)),
            _arc(w / 2, cy, rx, ry, 262, 490)]


def _two(w, t):
    rx, ry, a = w / 2 - t, 0.3 - t, radians(25)
    return [_arc(w / 2, 0.3, rx, ry, 180, 385),
            _line(w / 2 + rx * cos(a), 0.3 + ry * sin(a), t, 1 - t),
            _line(t, 1 - t, w - t, 1 - t)]


def _grotesk_a(w, t):
    half = (w / 2 - t) * (0.7 - t) / (1 - 2 * t)
    return [_line(w / 2, t, t, 1 - t), _line(w / 2, t, w - t, 1 - t),
            _line(w / 2 - half, 0.7, w / 2 + half, 0.7)]


# Kodak: a bold, wide sans-serif
GROTESK: dict[str, Glyph] = {
    "A": (1.06, _grotesk_a),
    "B": (0.88, lambda w, t: [
        _line(t, t, t, 1 - t), _line(t, t, w * .52, t), _line(t, .5, w * .55, .5),
        _line(t, 1 - t, w * .55, 1 - t),
        _arc(w * .52, (t + .5) / 2, w - t - .05 - w * .52, (.5 - t) / 2, 270, 450),
        _arc(w * .55, (1.5 - t) / 2, w - t - w * .55, (.5 - t) / 2, 270, 450)]),
    "C": (0.92, lambda w, t: [_arc(w / 2, .5, w / 2 - t, .5 - t, 38, 322)]),
    "D": (0.98, lambda w, t: [
        _line(t, t, t, 1 - t), _line(t, t, w * .42, t), _line(t, 1 - t, w * .42, 1 - t),
        _arc(w * .42, .5, w - t - w * .42, .5 - t, 270, 450)]),
    "E": (0.8, lambda w, t: [_line(t, t, t, 1 - t), _line(t, t, w - t, t),
                             _line(t, .5, w - t - .05, .5), _line(t, 1 - t, w - t, 1 - t)]),
    "F": (0.76, lambda w, t: [_line(t, t, t, 1 - t), _line(t, t, w - t, t),
                              _line(t, .5, w - t - .06, .5)]),
    "G": (0.94, lambda w, t: [_arc(w / 2, .5, w / 2 - t, .5 - t, 8, 322),
                              _line(w * .54, .56, w - t, .56), _line(w - t, .56, w - t, .72)]),
    "H": (0.92, lambda w, t: [_line(t, t, t, 1 - t), _line(w - t, t, w - t, 1 - t),
                              _line(t, .5, w - t, .5)]),
    "I": (0.3, lambda w, t: [_line(w / 2, t, w / 2, 1 - t)]),
    "J": (0.72, lambda w, t: [_line(w - t, t, w - t, .66),
                              _arc(w / 2, .66, w / 2 - t, .34 - t, 0, 180)]),
    "K": (0.92, lambda w, t: [_line(t, t, t, 1 - t), _line(w - t, t, t + .04, .64),
                              _line(t + (w - 2 * t) * .36, .45, w - t, 1 - t)]),
    "L": (0.74, lambda w, t: [_line(t, t, t, 1 - t), _line(t, 1 - t, w - t, 1 - t)]),
    "M": (1.08, lambda w, t: [_line(t, t, t, 1 - t), _line(w - t, t, w - t, 1 - t),
                              _line(t, t, w / 2, .78), _line(w / 2, .78, w - t, t)]),
    "N": (0.94, lambda w, t: [_line(t, t, t, 1 - t), _line(w - t, t, w - t, 1 - t),
                              _line(t, t, w - t, 1 - t)]),
    "O": (1.03, lambda w, t: [_arc(w / 2, .5, w / 2 - t, .5 - t, 0, 360)]),
    "P": (0.86, lambda w, t: [
        _line(t, t, t, 1 - t), _line(t, t, w * .52, t), _line(t, .56, w * .52, .56),
        _arc(w * .52, (t + .56) / 2, w - t - w * .52, (.56 - t) / 2, 270, 450)]),
    "R": (0.9, lambda w, t: [
        _line(t, t, t, 1 - t), _line(t, t, w * .5, t), _line(t, .55, w * .5, .55),
        _arc(w * .5, (t + .55) / 2, w * .5 - t - .02, (.55 - t) / 2, 270, 450),
        _line(w * .5, .55, w - t, 1 - t)]),
    "S": (0.86, lambda w, t: [_arc(w / 2, .27, w / 2 - t - .02, .23, 90, 335),
                              _arc(w / 2, .73, w / 2 - t, .23, 270, 515)]),
    "T": (0.84, lambda w, t: [_line(t, t, w - t, t), _line(w / 2, t, w / 2, 1 - t)]),
    "U": (0.92, lambda w, t: [_line(t, t, t, .62), _line(w - t, t, w - t, .62),
                              _arc(w / 2, .62, w / 2 - t, .38 - t, 0, 180)]),
    "V": (1.0, lambda w, t: [_line(t, t, w / 2, 1 - t), _line(w / 2, 1 - t, w - t, t)]),
    "X": (0.96, lambda w, t: [_line(t, t, w - t, 1 - t), _line(w - t, t, t, 1 - t)]),
    "Y": (0.96, lambda w, t: [_line(t, t, w / 2, .52), _line(w - t, t, w / 2, .52),
                              _line(w / 2, .52, w / 2, 1 - t)]),
    "0": (0.72, lambda w, t: [_arc(w / 2, .5, w / 2 - t, .5 - t, 0, 360)]),
    "1": (0.48, lambda w, t: [_line(w - t - .04, t, w - t - .04, 1 - t),
                              _line(w - t - .04, t, t, .3)]),
    "2": (0.72, _two),
    "3": (0.72, lambda w, t: [_arc(w / 2, .27, w / 2 - t - .02, .27 - t / 2, 200, 450),
                              _arc(w / 2, .735, w / 2 - t, .265 - t / 2, 270, 520)]),
    "4": (0.76, lambda w, t: [_line(w * .68, t, w * .68, 1 - t), _line(w * .68, t, t, .7),
                              _line(t, .7, w - t, .7)]),
    "5": (0.72, _five),
    "6": (0.72, lambda w, t: [_arc(w / 2, .66, w / 2 - t, .34 - t, 0, 360),
                              _arc(w / 2, .52, w / 2 - t, .52 - t, 180, 318)]),
    "7": (0.7, lambda w, t: [_line(t, t, w - t, t), _line(w - t, t, w * .36, 1 - t)]),
    "8": (0.72, lambda w, t: [_arc(w / 2, .27, w / 2 - t - .03, .27 - t / 2, 0, 360),
                              _arc(w / 2, .735, w / 2 - t, .265 - t / 2, 0, 360)]),
    "9": (0.72, lambda w, t: [_arc(w / 2, .34, w / 2 - t, .34 - t, 0, 360),
                              _arc(w / 2, .48, w / 2 - t, .52 - t, 0, 138)]),
    "-": (0.5, lambda w, t: [_line(t, .56, w - t, .56)]),
}


def _cut(w, t, c=0.2):
    """Left, right, top, bottom of the strokes and the size of a corner cut."""
    r, b = w - t, 1 - t
    return t, r, t, b, min(c, (r - t) / 2)


def _grid_a(w, t):
    x, r, T, B, _ = _cut(w, t)
    c = min(.3, (r - x) * .25)
    return [*_path((x, B), (x, T + c), (x + c, T), (r - c, T), (r, T + c), (r, B)),
            _line(x, .58, r, .58)]


def _grid_b(w, t):
    x, r, T, B, c = _cut(w, t, .16)
    return [*_path((x, T), (r - c, T), (r, T + c), (r, .5 - c), (r - c, .5), (x, .5)),
            *_path((r - c, .5), (r, .5 + c), (r, B - c), (r - c, B), (x, B), (x, T))]


def _grid_c(w, t):
    x, r, T, B, c = _cut(w, t)
    return _path((r, T + c * .6), (r - c, T), (x + c, T), (x, T + c), (x, B - c), (x + c, B),
                 (r - c, B), (r, B - c * .6))


def _grid_d(w, t):
    x, r, T, B, c = _cut(w, t, .26)
    return _path((x, T), (r - c, T), (r, T + c), (r, B - c), (r - c, B), (x, B), (x, T))


def _grid_g(w, t):
    x, r, T, B, c = _cut(w, t)
    return _path((r, T + c * .6), (r - c, T), (x + c, T), (x, T + c), (x, B - c), (x + c, B),
                 (r - c, B), (r, B - c), (r, .56), (w * .55, .56))


def _grid_p(w, t):
    x, r, T, B, c = _cut(w, t, .16)
    return _path((x, B), (x, T), (r - c, T), (r, T + c), (r, .54 - c), (r - c, .54), (x, .54))


def _grid_s(w, t):
    x, r, T, B, c = _cut(w, t, .18)
    k = c * .6
    return _path((r, T + k), (r - c, T), (x + c, T), (x, T + c), (x, .5 - k), (x + k, .5),
                 (r - k, .5), (r, .5 + k), (r, B - c), (r - c, B), (x + c, B), (x, B - k))


def _box(w, t, k=0.16):
    x, r, T, B, _ = _cut(w, t)
    k = min(k, (r - x) / 2, (B - T) / 2)
    return [_line(x + k, T, r - k, T), _line(x + k, B, r - k, B), _line(x, T + k, x, B - k),
            _line(r, T + k, r, B - k), _arc(x + k, T + k, k, k, 180, 270),
            _arc(r - k, T + k, k, k, 270, 360), _arc(r - k, B - k, k, k, 0, 90),
            _arc(x + k, B - k, k, k, 90, 180)]


def _grid_2(w, t):
    x, r, T, B, _ = _cut(w, t)
    return [_arc(w / 2, T + .24, (r - x) / 2, .24, 180, 360), _line(r, T + .24, r, .46),
            _line(r, .46, x, B - t * .3), _line(x, B, r, B)]


def _grid_3(w, t):
    x, r, T, B, c = _cut(w, t, .12)
    up, down = max(T + c, .33 - t), min(B - c, .67 + t)
    return [*_path((x, up), (x, T + c), (x + c, T), (r - c, T), (r, T + c), (r, B - c),
                   (r - c, B), (x + c, B), (x, B - c), (x, down)),
            _line(x + (r - x) * .36, .5, r, .5, .65)]


def _grid_5(w, t):
    x, r, T, B, c = _cut(w, t, .18)
    return _path((r, T), (x, T), (x, .42), (r - c, .42), (r, .42 + c), (r, B - c), (r - c, B),
                 (x + c * .4, B))


def _grid_6(w, t):
    x, r, T, B, _ = _cut(w, t)
    ry, k = (B - .44) / 2, .2
    return [_arc(w / 2, .44 + ry, (r - x) / 2, ry, 0, 360), _line(x, .44 + ry, x, T + k),
            _arc(x + k, T + k, k, k, 180, 270), _line(x + k, T, r - t, T)]


def _grid_9(w, t):
    x, r, T, B, _ = _cut(w, t)
    ry, k = (.56 - T) / 2, .2
    return [_arc(w / 2, T + ry, (r - x) / 2, ry, 0, 360), _line(r, T + ry, r, B - k),
            _arc(r - k, B - k, k, k, 0, 90), _line(r - k, B, x + t, B)]


def _grid_8(w, t):
    x, r, T, B, c = _cut(w, t, .16)
    return [*_path((x + c, T), (r - c, T), (r, T + c), (r, .5 - c), (r - c, .5), (x + c, .5),
                   (x, .5 - c), (x, T + c), (x + c, T)),
            *_path((x + c, .5), (x, .5 + c), (x, B - c), (x + c, B), (r - c, B), (r, B - c),
                   (r, .5 + c), (r - c, .5))]


ARROW = "▷"  # outlined, before Fujichrome's half-frame numbers


# Fujifilm: one thin stroke on a grid, corners cut at 45 degrees
GRID: dict[str, Glyph] = {
    "A": (0.9, _grid_a), "B": (0.9, _grid_b), "C": (0.9, _grid_c), "D": (0.9, _grid_d),
    "E": (0.84, lambda w, t: [*_path((w - t, t), (t, t), (t, 1 - t), (w - t, 1 - t)),
                              _line(t, .5, w - t - .08, .5)]),
    "F": (0.84, lambda w, t: [*_path((w - t, t), (t, t), (t, 1 - t)),
                              _line(t, .5, w - t - .1, .5)]),
    "G": (0.9, _grid_g),
    "H": (0.9, lambda w, t: [_line(t, t, t, 1 - t), _line(w - t, t, w - t, 1 - t),
                             _line(t, .5, w - t, .5)]),
    "I": (0.3, lambda w, t: [_line(w / 2, t, w / 2, 1 - t)]),
    "J": (0.84, lambda w, t: _path((w - t, t), (w - t, 1 - t - .2), (w - t - .2, 1 - t),
                                   (t + .2, 1 - t), (t, 1 - t - .2))),
    "K": (0.9, lambda w, t: [_line(t, t, t, 1 - t), _line(t, .54, w - t, t),
                             _line(t + .22 * (w - 2 * t), .46, w - t, 1 - t)]),
    "L": (0.84, lambda w, t: _path((t, t), (t, 1 - t), (w - t, 1 - t))),
    "M": (1.0, lambda w, t: _path((t, 1 - t), (t, t), (w / 2, .62), (w - t, t), (w - t, 1 - t))),
    "N": (0.9, lambda w, t: _path((t, 1 - t), (t, t), (w - t, 1 - t), (w - t, t))),
    "O": (0.9, _box), "P": (0.9, _grid_p),
    "R": (0.9, lambda w, t: [*_grid_p(w, t), _line(w - t - .2, .54, w - t, 1 - t)]),
    "S": (0.9, _grid_s),
    "T": (0.9, lambda w, t: [_line(t, t, w - t, t), _line(w / 2, t, w / 2, 1 - t)]),
    "U": (0.9, lambda w, t: _path((t, t), (t, .8 - t), (t + .2, 1 - t), (w - t - .2, 1 - t),
                                  (w - t, .8 - t), (w - t, t))),
    "V": (0.9, lambda w, t: _path((t, t), (t, .55), (w / 2, 1 - t), (w - t, .55), (w - t, t))),
    "W": (1.0, lambda w, t: _path((t, t), (t, 1 - t), (w / 2, .5), (w - t, 1 - t), (w - t, t))),
    "X": (0.9, lambda w, t: [_line(t, t, w - t, 1 - t), _line(w - t, t, t, 1 - t)]),
    "Y": (0.9, lambda w, t: [*_path((t, t), (w / 2, .5), (w - t, t)),
                             _line(w / 2, .5, w / 2, 1 - t)]),
    "0": (0.9, _box),
    "1": (0.62, lambda w, t: [_line(w - t - .06, t, w - t - .06, 1 - t),
                              _line(w - t - .06, t, t, .3)]),
    "2": (0.9, _grid_2), "3": (0.9, _grid_3),
    "4": (0.9, lambda w, t: [_line(w * .68, t, w * .68, 1 - t),
                             *_path((w * .68, t), (t, .68), (w - t, .68))]),
    "5": (0.9, _grid_5), "6": (0.9, _grid_6),
    "7": (0.9, lambda w, t: _path((t, t + .12), (t, t), (w - t, t), (w - t, .34),
                                  (w * .45, 1 - t))),
    "8": (0.9, _grid_8), "9": (0.9, _grid_9),
    "Ⅲ": (0.9, lambda w, t: [_line(t, t, w - t, t), _line(t, 1 - t, w - t, 1 - t),
                             *(_line(x, t, x, 1 - t) for x in (t, w / 2, w - t))]),
    "-": (0.6, lambda w, t: [_line(t, .55, w - t, .55)]),
    ARROW: (1.0, lambda w, t: _path((t, t), (w * .58, t), (w - t, .5), (w * .58, 1 - t),
                                    (t, 1 - t), (t, t))),
}


def _chrome_2(w, t):
    x, r, T, B, c = _cut(w, t, .18)
    return _path((x, T + c), (x + c, T), (r - c, T), (r, T + c), (r, .42), (x, .78), (x, B),
                 (r, B))


def _chrome_6(w, t):
    x, r, T, B, c = _cut(w, t, .16)
    return _path((r, T), (x + c, T), (x, T + c), (x, B - c), (x + c, B), (r - c, B), (r, B - c),
                 (r, .4 + c), (r - c, .4), (x, .4))


def _chrome_9(w, t):
    x, r, T, B, c = _cut(w, t, .16)
    return _path((x, B), (r - c, B), (r, B - c), (r, T + c), (r - c, T), (x + c, T), (x, T + c),
                 (x, .6 - c), (x + c, .6), (r, .6))


# Fujichrome: digits with cuts where Fujicolor's are round, and an I with feet
GRID_CHROME = {**GRID, "I": (0.43, lambda w, t: [
    _line(t, t, w - t, t), _line(w / 2, t, w / 2, 1 - t), _line(t, 1 - t, w - t, 1 - t)]),
    "2": (0.9, _chrome_2), "6": (0.9, _chrome_6), "9": (0.9, _chrome_9)}


def _harman_8(w, t):
    i = (w - 2 * t) * .07
    x, r, T, B, _ = _cut(w, t)
    return [*_round_path(.12, t, (x + i, .5), (x + i, T), (r - i, T), (r - i, .5), (x + i, .5)),
            *_round_path(.13, t, (x, .5), (x, B), (r, B), (r, .5), (x, .5))]


def _small_box(w, t):
    x, r, T, B, c = _cut(w, t, .13)
    return _path((x + c, T), (r - c, T), (r, T + c), (r, B - c), (r - c, B), (x + c, B),
                 (x, B - c), (x, T + c), (x + c, T))


# Harman (Ilford, CineStill): the grid with small round corners and a 1 that has a foot
HARMAN = {
    **GRID,
    "0": (0.9, _small_box), "O": (0.9, _small_box),
    "1": (0.9, lambda w, t: [_line(w / 2, t, w / 2, 1 - t), _line(w / 2, t, t, .3),
                             _line(t, 1 - t, w - t, 1 - t)]),
    "2": (0.9, lambda w, t: [
        *_round_path(.16, t, (t, t + .2), (t, t), (w - t, t), (w - t, .46)),
        _line(w - t, .46, t, 1 - t), _line(t, 1 - t, w - t, 1 - t)]),
    "3": (0.9, lambda w, t: [
        *_round_path(.14, t, (t, t + .1), (t, t), (w - t, t), (w - t, 1 - t), (t, 1 - t),
                     (t, .9 - t)), _line(t + (w - 2 * t) * .38, .5, w - t, .5)]),
    "5": (0.9, lambda w, t: [
        *_path((w - t, t), (t, t), (t, .44)),
        *_round_path(.14, t, (t, .44), (w - t, .44), (w - t, 1 - t), (t, 1 - t), (t, .92 - t))]),
    "6": (0.9, lambda w, t: _round_path(.14, t, (w - t, t), (t, t), (t, 1 - t), (w - t, 1 - t),
                                        (w - t, .46), (t, .46))),
    "7": (0.9, lambda w, t: _path((t, t), (w - t, t), (w - t, .3), (t + (w - 2 * t) * .4, .66),
                                  (t + (w - 2 * t) * .4, 1 - t))),
    "8": (0.9, _harman_8),
    "9": (0.9, lambda w, t: _round_path(.14, t, (t, 1 - t), (w - t, 1 - t), (w - t, t), (t, t),
                                        (t, .54), (w - t, .54))),
    "A": (0.9, lambda w, t: [*_round_path(.22, t, (t, 1 - t), (t, t), (w - t, t),
                                          (w - t, 1 - t)), _line(t, .58, w - t, .58)]),
    "C": (0.9, lambda w, t: _round_path(.1, t, (w - t, t + .14), (w - t, t), (t, t), (t, 1 - t),
                                        (w - t, 1 - t), (w - t, .86 - t))),
    "D": (0.9, lambda w, t: [_line(t, t, t, 1 - t),
                             *_round_path(.12, t, (t, t), (w - t, t), (w - t, 1 - t),
                                          (t, 1 - t))]),
    "S": (0.9, lambda w, t: _round_path(.1, t, (w - t, t + .14), (w - t, t), (t, t), (t, .5),
                                        (w - t, .5), (w - t, 1 - t), (t, 1 - t), (t, .86 - t))),
    "U": (0.9, lambda w, t: _round_path(.1, t, (t, t), (t, 1 - t), (w - t, 1 - t), (w - t, t))),
}

SETS: dict[str, dict[str, Glyph]] = {
    "grotesk": GROTESK, "grid": GRID, "grid_chrome": GRID_CHROME, "harman": HARMAN}


def _distance(strokes: list[Stroke], u: np.ndarray, v: np.ndarray, half: float) -> np.ndarray:
    """Distance of points to the ink (negative inside)."""
    best = np.full(np.broadcast(u, v).shape, np.inf)
    for s in strokes:
        if s[0] == "A":
            _, cx, cy, rx, ry, a0, a1 = s
            px, py = u - cx, v - cy
            angle = a0 + (np.degrees(np.arctan2(py / ry, px / rx)) - a0) % 360
            q, r = np.hypot(px / rx, py / ry), np.hypot(px, py)
            on = np.where(q > 1e-9, np.abs(r - r / np.maximum(q, 1e-9)), min(rx, ry))
            ends = [np.hypot(px - rx * cos(radians(a)), py - ry * sin(radians(a)))
                    for a in (a0, a1)]
            d = np.where(angle <= a1, on, np.minimum(*ends)) - half
        else:
            _, x1, y1, x2, y2, width = s
            t, n = half * width, hypot(x2 - x1, y2 - y1)
            if n < 1e-9:
                d = np.maximum(np.abs(u - x1), np.abs(v - y1)) - t
            else:
                ux, uy = (x2 - x1) / n, (y2 - y1) / n
                px, py = u - x1, v - y1
                along = px * ux + py * uy
                if min(abs(ux), abs(uy)) < 1e-9:  # level and upright strokes end square
                    a = np.abs(along - n / 2) - (n / 2 + t)
                    b = np.abs(px * uy - py * ux) - t
                    d = np.where((a > 0) & (b > 0), np.hypot(a, b), np.maximum(a, b))
                else:  # a diagonal that reaches the top or the bottom is cut flat there
                    reach = 1.5 * t / max(.2, abs(uy))
                    lo, hi = (reach if y <= t + .02 or y >= 1 - t - .02 else 0
                              for y in (y1, y2))
                    at = np.clip(along, -lo, n + hi)
                    d = np.hypot(px - ux * at, py - uy * at) - t
        best = np.minimum(best, d)
    return best


def advance(letters: str, char: str) -> float:
    """Width of a letter's box, in capitals."""
    return SETS[letters][char][0]


@lru_cache(maxsize=512)
def draw(letters: str, char: str, cap: float, stroke: float, widen: float, dots: int = 0
         ) -> np.ndarray:
    """Coverage 0..1 of one letter: `cap` pixels high, `stroke` its stroke as a share of that,
    `widen` times its usual width. dots: printed by a row of lamps, this many over the height
    of a capital, so slanted and round strokes come out as steps."""
    w, of = SETS[letters][char]
    w *= widen
    up = 3
    if dots:
        k = max(1, round(stroke * dots))
        cols = max(k, round(w * dots))
        cols += (cols - k) % 2  # a stem in the middle falls on whole lamps
        x, y = (np.arange(cols) + .5) / dots, (np.arange(dots) + .5) / dots
        on = _distance(of(cols / dots, k / dots / 2), x[None], y[:, None], k / dots / 2) < 1e-6
        h, wide = max(1, round(cap * up)), max(1, round(cap * up * cols / dots))
        rows = np.minimum((np.arange(h) + .5) * dots / h, dots - 1e-6).astype(int)
        at = np.minimum((np.arange(wide) + .5) * cols / wide, cols - 1e-6).astype(int)
        ink = on[rows[:, None], at[None]].astype(np.float32)
    else:
        h, wide = max(1, round(cap * up)), max(1, int(np.ceil(w * cap * up)))
        x, y = (np.arange(wide) + .5) / (cap * up), (np.arange(h) + .5) / (cap * up)
        d = _distance(of(w, stroke / 2), x[None], y[:, None], stroke / 2)
        ink = np.clip(.5 - d * cap * up, 0, 1).astype(np.float32)
    # back to whole pixels
    hh, ww = -(-ink.shape[0] // up), -(-ink.shape[1] // up)
    ink = np.pad(ink, ((0, hh * up - ink.shape[0]), (0, ww * up - ink.shape[1])))
    out = ink.reshape(hh, up, ww, up).mean((1, 3))
    out.setflags(write=False)
    return out
