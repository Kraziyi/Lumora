"""From a version's readings of tone and colour to a table that gives a photo this look.

What can be told without the same scene in digital:

- **Greys.** Concrete, cloud or asphalt are grey in life, so their colour in the film photos is
  the cast of film and scan, at that lightness. The darkest parts count half as much.
- **Black and white.** How dark and how light the photos ever get.
- **Known things.** Blue sky and foliage against their usual colour in ordinary digital photos
  (`BASELINE`): how much more or less colour, and which way the hue leans.

Contrast in between belongs to the scenes as much as to the film. It is used from `ENOUGH`
photos in two kinds of light on. Hues nobody saw get the cast and nothing else.
"""

from __future__ import annotations

from typing import Any, get_args

import numpy as np

from lumora.filmdata.schema import TONES, Grey, Look

# Median CIELAB in 296 ordinary phone photos (docs/licenses.md); thing -> Lab
BASELINE: dict[str, tuple[float, float, float]] = {
    "blue-sky": (62.6, 4.6, -38.2), "foliage": (35.7, -7.0, 17.7)}
BASE_TONES = (1.6, 3.0, 10.6, 22.9, 41.9, 58.6, 69.8, 82.0, 88.2)
ENOUGH = 10  # photos before the contrast between black and white counts
CAST_MAX = 15.0
HUE_WIDTH = 25.0  # degrees around a thing's hue that follow it
GREYS = get_args(Grey)


def _greys(look: Look) -> np.ndarray:
    """Rows (L, a, b, weight) of what is neutral in life."""
    rows = []
    for p in (p for p in look.photos if p.medium == "film"):
        rows += [(*t.lab, 1.0) for t in p.things if t.kind in GREYS]
        if p.darkest[0] < 25:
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


def _tone(look: Look) -> tuple[np.ndarray, np.ndarray, bool]:
    """Lightness in -> lightness out, and whether the contrast in between is the film's."""
    photos = [p for p in look.photos if p.medium == "film"]
    black = float(np.clip(min(p.darkest[0] for p in photos), 0, 20)) * 0.8
    white = 100 - 0.8 * float(np.clip(97 - max(p.lightest[0] for p in photos), 0, 15))
    shaped = len(photos) >= ENOUGH and len({p.light for p in photos}) >= 2
    x = np.array([0, *BASE_TONES[1:-1], 100.0])
    y = black + x / 100 * (white - black)
    if shaped:
        q = np.median([p.tones for p in photos], axis=0)
        shift = (q - np.array(BASE_TONES))[1:-1] * len(photos) / (len(photos) + ENOUGH)
        middle = np.interp(50, TONES[1:-1], shift)  # overall lightness is the exposure's
        y[1:-1] += np.clip(shift - middle, -10, 10)
        y = np.maximum.accumulate(y)
    return x, y, shaped


def _things(look: Look) -> list[dict[str, float | str]]:
    out: list[dict[str, float | str]] = []
    for kind, base in BASELINE.items():
        labs = [t.lab for p in look.photos if p.medium == "film" for t in p.things
                if t.kind == kind]
        if not labs:
            continue
        lab = np.median(np.array(labs), axis=0)
        turn = np.degrees(np.arctan2(lab[2], lab[1]) - np.arctan2(base[2], base[1]))
        out.append({"kind": kind, "hue": float(np.degrees(np.arctan2(base[2], base[1])) % 360),
                    "chroma": float(np.clip(np.hypot(*lab[1:]) / np.hypot(*base[1:]), 0.6, 1.6)),
                    "turn": float(np.clip((turn + 180) % 360 - 180, -25, 25)),
                    "sure": len(labs) / (len(labs) + 1)})
    return out


def look_numbers(look: Look) -> dict[str, Any]:
    """What the readings say, as `look_table` draws it."""
    if not any(p.medium == "film" for p in look.photos):
        raise ValueError("this film version has no photo to take a look from")
    x, y, shaped = _tone(look)
    rows = _greys(look)
    return {"tone": (x, y), "cast": _cast(rows), "things": _things(look), "contrast": shaped,
            "greys": int((rows[:, 3] == 1).sum())}


def transfer(lab: np.ndarray, n: dict[str, Any], cast: float = 1.0) -> np.ndarray:
    """An ordinary photo's Lab -> the film version's."""
    light = np.interp(lab[..., 0], *n["tone"])
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    gain, turn, known = (np.zeros_like(chroma) for _ in range(3))
    for t in n["things"]:
        far = (hue - t["hue"] + 180) % 360 - 180
        k = t["sure"] * np.exp(-(far / HUE_WIDTH) ** 2)
        gain, turn, known = gain + k * np.log(t["chroma"]), turn + k * t["turn"], known + k
    over = np.maximum(known, 1)
    s = np.clip((chroma - 6) / 20, 0, 1)
    s = s * s * (3 - 2 * s)  # greys have no hue
    c = chroma * np.exp(s * gain / over)
    h = np.radians(hue + s * turn / over)
    tint = cast * (1 - s * np.minimum(known, 1))  # a measured colour has the cast in it
    tint = tint * np.clip((100 - lab[..., 0]) / 10, 0, 1)  # paper white stays white
    at = np.linspace(0, 100, len(n["cast"]))
    return np.stack([light, c * np.cos(h) + tint * np.interp(light, at, n["cast"][:, 0]),
                     c * np.sin(h) + tint * np.interp(light, at, n["cast"][:, 1])], -1)


def look_table(n: dict[str, Any], cast: float = 1.0) -> Any:
    """The look as a 3D table over sRGB."""
    from lumora.core.color import lab_to_rgb, rgb_to_lab
    from lumora.single.lut import bake

    return bake(lambda x: lab_to_rgb(transfer(rgb_to_lab(x), n, cast)))
