"""From a version's readings of tone and colour to a table that gives a photo this look.

What can be told without the same scene in digital:

- **Contrast.** The maker's published curve of the film (`curves.json`) is the start: how fast
  shadows fall and whites run out. The roll sets its exposure (how light the sky came out) and
  its black and white. The lightness spread of the photos belongs to the scenes as much as to
  the film: it corrects the curve from two kinds of light on, more with more photos. A film
  without a curve has only that spread to go by.
- **Greys.** Concrete, cloud or asphalt are grey in life, so their colour in the film photos is
  the cast of film and scan, at that lightness. The darkest parts count half as much.
- **Known things.** Blue sky and foliage against their usual colour in ordinary digital photos
  (`BASELINE`): how much more or less colour, and which way the hue leans.

Hues nobody saw get the curve and the cast and nothing else.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, get_args

import numpy as np

from lumora.filmdata.schema import TONES, Grey, Look

# Median CIELAB in 296 ordinary phone photos (docs/licenses.md); thing -> Lab
BASELINE: dict[str, tuple[float, float, float]] = {
    "blue-sky": (62.6, 4.6, -38.2), "foliage": (35.7, -7.0, 17.7)}
BASE_TONES = (1.6, 3.0, 10.6, 22.9, 41.9, 58.6, 69.8, 82.0, 88.2)
ENOUGH = 10  # photos that count as much as the starting curve
# An ordinary photo has some contrast of its own already: its lightness is taken as that of the
# scene with this gamma. A judgement (the camera's own curve is not known), checked by eye.
OWN_CONTRAST = 1.2
LAYERS = 0.5  # share of the curve that works on each colour, as film does; rest on lightness
CAST_MAX = 15.0
BLACK = 8.0  # lighter than this, the darkest part of a photo is a thing with its own colour
PULL = 0.5  # how far different blues of the sky come together on the roll's
HUE_WIDTH = 25.0  # degrees around a thing's hue that follow it
GREYS = get_args(Grey)


def _greys(look: Look) -> np.ndarray:
    """Rows (L, a, b, weight) of what is neutral in life."""
    rows = []
    for p in (p for p in look.photos if p.medium == "film"):
        rows += [(*t.lab, 1.0) for t in p.things if t.kind in GREYS]
        if p.darkest[0] < BLACK:
            rows.append((*p.darkest, 0.5))
    return np.array(rows, np.float64).reshape(-1, 4)


def _cast(rows: np.ndarray) -> np.ndarray:
    """a, b of a grey at L = 0, 5 ... 100 of the film photo. Clear white stays white."""
    at = np.linspace(0, 100, 21)
    if not len(rows):
        return np.zeros((21, 2))
    k = rows[:, 3] * np.exp(-0.5 * ((at[:, None] - rows[:, 0]) / 20) ** 2)
    k += rows[:, 3] * 1e-4 / (1 + np.abs(at[:, None] - rows[:, 0]))  # far from any reading
    ab = k @ rows[:, 1:3] / k.sum(1, keepdims=True)
    ab *= len(rows) / (len(rows) + 1)  # few readings count less
    top = max(rows[:, 0].max(), 60)
    ab *= np.clip((100 - at) / (100 - top), 0, 1)[:, None]
    size = np.hypot(*ab.T)[:, None]
    return ab * np.minimum(1, CAST_MAX / np.maximum(size, 1e-6))


@lru_cache(maxsize=1)
def _curves() -> list[dict[str, Any]]:
    path = Path(__file__).with_name("curves.json")
    curves: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))["curves"]
    return curves


def makers_curve(film: str | None) -> dict[str, Any] | None:
    """The maker's published curve that stands for this film."""
    return next((c for c in _curves() if film in c["films"]), None)


def _y(lightness: np.ndarray) -> np.ndarray:
    x = np.asarray(lightness, np.float64)
    return np.where(x > 8, ((x + 16) / 116) ** 3, x / 903.3)


def _l(y: np.ndarray) -> np.ndarray:
    return np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y)


AXIS = np.linspace(0, 100, 401)


def _slide(curve: dict[str, Any], sky: float | None) -> np.ndarray:
    """Lightness on the slide for AXIS, exposed so that a blue sky comes out as light as on
    the roll, or a middle tone as light as it was. The clearest film is 100."""
    from lumora.single.tone import pchip

    x, d = np.array(curve["log_h"]), np.array(curve["density"])
    unit = (x - x[0]) / (x[-1] - x[0])
    table = 1 - pchip(list(zip(unit, 1 - d / d.max(), strict=True)))
    grey = np.log10(10 / curve["iso"])  # log exposure of an 18 % grey
    scene = np.log10(np.maximum(_y(AXIS), 1e-5) / 0.18) / OWN_CONTRAST + grey

    def drawn(more: float) -> np.ndarray:
        h = np.clip((scene + more - x[0]) / (x[-1] - x[0]), 0, 1)
        dens = np.interp(h, np.linspace(0, 1, len(table)), table) * d.max()
        out = _l(10 ** (d.min() - dens))
        out = out * (1 + (100 / out[-1] - 1) * (out / out[-1]) ** 2)  # clear film, lights only
        out[0] = 0
        return out
    at, want = (BASELINE["blue-sky"][0], sky) if sky is not None else (55.0, 55.0)
    tries = [drawn(m) for m in np.linspace(-0.4, 0.4, 81)]
    return min(tries, key=lambda t: abs(float(np.interp(at, AXIS, t)) - want))


def _tone(look: Look, curve: dict[str, Any] | None) -> np.ndarray:
    """Lightness out for the lightness in AXIS."""
    photos = [p for p in look.photos if p.medium == "film"]
    black = float(np.clip(min(p.darkest[0] for p in photos), 0, 20)) * 0.8
    white = 100 - 0.8 * float(np.clip(97 - max(p.lightest[0] for p in photos), 0, 15))
    skies = [t.lab[0] for p in photos for t in p.things if t.kind == "blue-sky"]
    start = AXIS if curve is None else _slide(
        curve, float(np.clip(np.median(skies), 45, 75)) if skies else None)
    base = np.interp(BASE_TONES, AXIS, start)
    q = np.median([p.tones for p in photos], axis=0)
    weight = len(photos) / (len(photos) + ENOUGH)
    if len({p.light for p in photos}) == 1:  # one kind of light: the scenes', mostly
        weight *= 0.5 if curve is None else 0
    shift = (q - base)[1:-1]
    middle = np.interp(50, TONES[1:-1], shift)  # overall lightness is the exposure's
    shift = weight * np.clip(shift - middle, -10, 10)
    x = np.array([0, *BASE_TONES[1:-1], 100.0])
    out = start + np.interp(AXIS, x, [0, *shift, 0])
    out = np.maximum.accumulate(np.clip(out, 0, 100))
    return np.asarray(black + out / 100 * (white - black))


def _develop(lab: np.ndarray, tone: np.ndarray, layers: float) -> np.ndarray:
    """The tone curve on a photo: `layers` = how much of it works on each colour apart."""
    from lumora.core.color import lab_to_rgb, rgb_to_lab

    light = np.interp(lab[..., 0], AXIS, tone)
    if not layers:
        return np.stack([light, lab[..., 1], lab[..., 2]], -1)
    rgb = np.maximum(lab_to_rgb(lab.astype(np.float32)), 0).astype(np.float64)
    each = rgb_to_lab(_y(np.interp(_l(rgb), AXIS, tone)).astype(np.float32))
    k = np.sqrt(np.clip(light / np.maximum(lab[..., 0], 1), 0, 1.5))  # darker, less colour
    whole = np.stack([light, lab[..., 1] * k, lab[..., 2] * k], -1)
    return np.asarray(layers * each + (1 - layers) * whole)


def _things(look: Look, develop: Callable[[np.ndarray], np.ndarray]
            ) -> list[dict[str, float | str]]:
    out: list[dict[str, float | str]] = []
    for kind, usual in BASELINE.items():
        base = develop(np.array([usual]))[0]  # what the curve alone makes of it
        labs = [t.lab for p in look.photos if p.medium == "film" for t in p.things
                if t.kind == kind]
        if not labs:
            continue
        lab = np.median(np.array(labs), axis=0)
        turn = np.degrees(np.arctan2(lab[2], lab[1]) - np.arctan2(base[2], base[1]))
        out.append({"kind": kind, "hue": float(np.degrees(np.arctan2(base[2], base[1])) % 360),
                    "chroma": float(np.clip(np.hypot(*lab[1:]) / np.hypot(*base[1:]), 0.6, 1.6)),
                    "turn": float(np.clip((turn + 180) % 360 - 180, -25, 25)),
                    "strong": float(np.hypot(*lab[1:])),
                    "pull": PULL if kind == "blue-sky" else 0.0,
                    "sure": len(labs) / (len(labs) + 1)})
    return out


def look_numbers(look: Look, film: str | None = None) -> dict[str, Any]:
    """What the readings say, as `look_table` draws it."""
    if not any(p.medium == "film" for p in look.photos):
        raise ValueError("this film version has no photo to take a look from")
    curve = makers_curve(film)
    tone, layers = _tone(look, curve), LAYERS if curve else 0.0
    rows = _greys(look)
    return {"tone": tone, "layers": layers, "cast": _cast(rows),
            "things": _things(look, lambda lab: _develop(lab, tone, layers)),
            "curve": curve["id"] if curve else None, "greys": int((rows[:, 3] == 1).sum())}


def chart_numbers(film: str, hues: Sequence[tuple[float, float, float]]) -> dict[str, Any]:
    """What a maker published about a film, as `look_table` draws it: the curve, and per Lab
    hue how much more colour and which turn its chart colours have beyond the curve."""
    curve = makers_curve(film)
    if curve is None:
        raise ValueError(f"no published curve for {film!r}")
    return {"tone": _slide(curve, None), "layers": LAYERS, "cast": np.zeros((21, 2)),
            "things": [{"kind": "chart", "hue": h, "chroma": c, "turn": t, "strong": 1.0,
                        "pull": 0.0, "sure": 1.0} for h, c, t in hues],
            "curve": curve["id"], "greys": 0}


def transfer(lab: np.ndarray, n: dict[str, Any], cast: float = 1.0) -> np.ndarray:
    """An ordinary photo's Lab -> the film version's."""
    paper = np.clip((100 - lab[..., 0]) / 10, 0, 1)  # paper white stays white
    lab = _develop(lab, n["tone"], n["layers"])
    light, chroma = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    gain, turn, known = (np.zeros_like(chroma) for _ in range(3))
    for t in n["things"]:
        far = (hue - t["hue"] + 180) % 360 - 180
        k = t["sure"] * np.exp(-(far / HUE_WIDTH) ** 2)
        # phones disagree about the blue of a sky; a roll shows it one way, and never stronger
        strong = np.log(np.maximum(chroma, 1e-3) * t["chroma"] / t["strong"])
        gain = gain + k * (np.log(t["chroma"]) - t["pull"] * np.maximum(strong, 0))
        turn = turn + k * (t["turn"] - t["pull"] * np.clip(far, -40, 40))
        known = known + k
    over = np.maximum(known, 1)
    s = np.clip((chroma - 6) / 20, 0, 1)
    s = s * s * (3 - 2 * s)  # greys have no hue
    c = chroma * np.exp(s * gain / over)
    h = np.radians(hue + s * turn / over)
    # a measured colour has the cast in it; one that nobody saw (skin) takes half of it
    tint = cast * paper * (1 - s * np.maximum(np.minimum(known, 1), 0.5))
    at = np.linspace(0, 100, len(n["cast"]))
    return np.stack([light, c * np.cos(h) + tint * np.interp(light, at, n["cast"][:, 0]),
                     c * np.sin(h) + tint * np.interp(light, at, n["cast"][:, 1])], -1)


def look_table(n: dict[str, Any], cast: float = 1.0) -> Any:
    """The look as a 3D table over sRGB."""
    from lumora.core.color import lab_to_rgb, rgb_to_lab
    from lumora.single.lut import bake

    return bake(lambda x: lab_to_rgb(transfer(rgb_to_lab(x), n, cast)))
