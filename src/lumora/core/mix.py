"""Part of the way from one set of edit parameters to another, on their dumped dicts.

Used by a plan's strength and between timelapse keyframes: at half way the picture must be
about half changed. A plain mix of numbers does not do that for a hue (half way from an unset
0 to violet 265 is green), a curve, or a look that is switched on by its name."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

HUES = ("hue_deg", "warm_hue_deg", "cool_hue_deg")
CURVE_X = np.linspace(0, 1, 17)


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _hue(x: float, y: float, t: float) -> float:
    d = (y - x + 180.0) % 360.0 - 180.0
    return (x + d * t) % 360.0


def _off(x: dict, y: dict, amount: str, absent: Callable[[dict], bool]) -> tuple[dict, dict]:
    """A side that is off takes the settings of the other one, at amount 0: only how much of
    the look there is changes, not which look it is."""
    if absent(x) and not absent(y):
        return {**y, amount: 0.0}, y
    if absent(y) and not absent(x):
        return x, {**x, amount: 0.0}
    return x, y


def _curve(x: list, y: list, t: float) -> list:
    if x == y:
        return x
    from lumora.single.tone import pchip

    at = sorted({*CURVE_X.tolist(), *(float(p[0]) for p in [*x, *y])})
    ends = []
    for pts in (x, y):
        table = pchip(pts) if pts else np.linspace(0, 1, 4096)
        ends.append(np.interp(at, np.linspace(0, 1, len(table)), table))
    v = ends[0] + (ends[1] - ends[0]) * t
    return [(a, float(b)) for a, b in zip(at, v, strict=True)]


def _by_place(x: list[dict], y: list[dict], amount: str, t: float, switch: float) -> list[dict]:
    """Lists of effects, matched by their place; one that is missing has no strength."""
    out = []
    for i in range(max(len(x), len(y))):
        a = x[i] if i < len(x) else {**y[i], amount: 0.0}
        b = y[i] if i < len(y) else {**x[i], amount: 0.0}
        out.append(_mix(a, b, t, switch))
    return out


def _dodge_burn(x: list[dict], y: list[dict], t: float) -> list[dict]:
    ev = [{(d["region"], d["side"]): d["ev"] for d in s} for s in (x, y)]
    return [{"region": k[0], "side": k[1],
             "ev": ev[0].get(k, 0.0) * (1 - t) + ev[1].get(k, 0.0) * t}
            for k in dict.fromkeys([*ev[0], *ev[1]])]


def _mix(x: Any, y: Any, t: float, switch: float) -> Any:
    if isinstance(x, dict) and isinstance(y, dict):
        if "hue_deg" in y:
            x, y = _off(x, y, "saturation", lambda d: not d.get("saturation"))
        return {k: _hue(x[k], v, t) if k in HUES and k in x and _number(v)
                else _mix(x.get(k), v, t, switch) for k, v in y.items()}
    if _number(x) and _number(y):
        return x + (y - x) * t
    return x if t < switch else y


def mix_sections(a: dict[str, Any], b: dict[str, Any], t: float, switch: float = 0.0
                 ) -> dict[str, Any]:
    """The sections of `b`, at the share `t` of the way from `a`. What cannot be mixed (a
    crop, a mask, the name of a look) changes at `switch`."""
    if t <= 0 or t >= 1:
        return {k: (a if t <= 0 else b)[k] for k in b}
    out = {}
    for k, y in b.items():
        x = a[k]
        if k == "curve":
            out[k] = {c: _curve(x[c], y[c], t) for c in y}
            continue
        if k == "palette":
            x, y = _off(x, y, "amount", lambda d: not d["amount"])
        elif k == "gradient_map":
            x, y = _off(x, y, "opacity", lambda d: not d["stops"] or not d["opacity"])
        elif k == "film":
            for name, amount in (("stock", "strength"), ("lut", "lut_strength")):
                gone = x[name] is None, y[name] is None
                if gone[0] != gone[1]:
                    full, off = (y, x) if gone[0] else (x, y)
                    off = {**off, name: full[name], amount: 0.0}
                    x, y = (off, full) if gone[0] else (full, off)
        out[k] = _mix(x, y, t, switch)
        if k == "gradient_map" and len(x["stops"]) == len(y["stops"]):
            out[k]["stops"] = [
                (_mix(p[0], q[0], t, switch),
                 tuple(_mix(c, d, t, switch) for c, d in zip(p[1], q[1], strict=True)))
                for p, q in zip(x["stops"], y["stops"], strict=True)]
        elif k == "light":
            out[k]["rays"] = _by_place(x["rays"], y["rays"], "strength", t, switch)
        elif k == "retouch":
            out[k]["dodge_burn"] = _dodge_burn(x["dodge_burn"], y["dodge_burn"], t)
    return out
