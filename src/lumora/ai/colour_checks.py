"""Does a heavy colour grade still look like light, or like dye?

Both pictures are sRGB display values (0..1) of the same framing: the edit and the photo it
started from. Two things tell the grades a person called unnatural from the one they kept
(four versions of a dusk city, 2026-12-25), and work whatever the look is:

- `colour_push_pct`: how much more colourful the whole picture became;
- `white_cast`: how much colour the white things (boats, houses, snow) took on, in CIELAB;
- `white_scene_cast`: the same where most of the frame is white (sandstorm, snow, fog), sky
  included. There the eye has nothing else to look at and sees a far smaller tint.

Three others were tried on the same pictures and left out: the spread of hues (a blue hour photo
has one hue before any edit), sharp edges in the change of colour (the version with the visible
patch had the lowest value) and how far hues turned (the same for the version that was liked and
for one that was not). Those are found by looking.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from lumora.core.params import (
    ColorGradingParams,
    ColorParams,
    EditParams,
    FilmParams,
    GradientMapParams,
    HSLParams,
    PaletteParams,
    SelectiveColorParams,
    ToneCurve,
)

SIDE = 384
GREY = 0.03  # Oklab chroma below which a photo counts as nearly grey
WHITE_L, WHITE_C = 65.0, 7.0  # CIELAB lightness and chroma of a white or pale grey thing
WHITE_SCENE = 0.5  # share of the frame from which on it is a white scene
WHITE_LEAST = 0.002  # share of the frame; fewer white pixels say nothing
CAUSE = 0.2  # a section that made this share of the push is named


def _fit(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.resize(np.asarray(img, np.float32), size, interpolation=cv2.INTER_AREA)


def _chroma(display: np.ndarray) -> float:
    from lumora.core.color import srgb_to_work
    from lumora.core.image import srgb_to_linear
    from lumora.single.palette import to_oklab

    lab = to_oklab(srgb_to_work(srgb_to_linear(display)).astype(np.float32))
    return float(np.hypot(lab[..., 1], lab[..., 2]).mean())


def _push(display: np.ndarray, start: float) -> float:
    return (_chroma(display) - start) / max(start, GREY)


def colour_metrics(display: np.ndarray, start: np.ndarray, sky: np.ndarray | None = None
                   ) -> dict[str, Any]:
    """`colour_push_pct` and, when the photo has white things, `white_cast` (in a white scene
    `white_scene_cast`) of an edit against its start. Outside white
    scenes `sky` (0..1, in this framing) is left out of the whites: pale clouds may take the
    colour of the light. Empty when the framings differ."""
    from lumora.core.color import rgb_to_lab, srgb_to_work
    from lumora.core.image import srgb_to_linear

    (h, w), (h0, w0) = display.shape[:2], start.shape[:2]
    if abs(h / w - h0 / w0) > 0.01:
        return {}
    s = min(1.0, SIDE / max(h, w))
    size = max(1, round(w * s)), max(1, round(h * s))
    d, a = (np.clip(_fit(x, size), 0, 1) for x in (display, start))
    out: dict[str, Any] = {
        "colour_push_pct": round(100 * max(0.0, _push(d, _chroma(a))), 1)}
    ld, la = (rgb_to_lab(srgb_to_work(srgb_to_linear(x)).astype(np.float32)) for x in (d, a))
    cd, ca = (np.hypot(x[..., 1], x[..., 2]) for x in (ld, la))
    white = (la[..., 0] > WHITE_L) & (ca < WHITE_C)
    name = "white_scene_cast" if white.mean() >= WHITE_SCENE else "white_cast"
    if sky is not None and name == "white_cast":
        white &= _fit(sky, size) < 0.5
    if white.mean() >= WHITE_LEAST:
        out[name] = round(max(0.0, float(np.median(cd[white] - ca[white]))), 1)
    return out


def _without(p: EditParams, section: str) -> EditParams | None:
    """`p` without the colour part of one section; None when it has none."""
    if section == "curve":
        plain: Any = ToneCurve(master=p.curve.master)
    elif section == "local":
        plain = [a.model_copy(update={
            "color": ColorParams(), "hsl": HSLParams(), "selective_color": SelectiveColorParams(),
            "curve": ToneCurve(master=a.curve.master)}) for a in p.local]
    else:
        plain = {"color": ColorParams, "hsl": HSLParams, "grading": ColorGradingParams,
                 "palette": PaletteParams, "gradient_map": GradientMapParams,
                 "selective_color": SelectiveColorParams, "film": FilmParams}[section]()
    return None if plain == getattr(p, section) else p.model_copy(update={section: plain})


def colour_causes(show: Callable[[EditParams], np.ndarray], params: EditParams,
                  start: np.ndarray) -> list[str]:
    """The sections that pushed the colour, strongest first. Each is taken out in turn and
    `show` renders the rest (small, sRGB display); it is named when a fifth of the push goes
    with it. Several names mean that they add up: lower one, not all."""
    base = _chroma(np.clip(start, 0, 1))
    full = _push(show(params), base)
    if full <= 0:
        return []
    found = []
    for section in ("palette", "grading", "color", "hsl", "local", "curve", "film",
                    "gradient_map", "selective_color"):
        rest = _without(params, section)
        if rest is not None and (part := (full - _push(show(rest), base)) / full) >= CAUSE:
            found.append((part, section))
    return [name for _, name in sorted(found, reverse=True)]
