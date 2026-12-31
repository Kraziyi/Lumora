"""Noise that speckles a range mask (issue #251).

Near the limit of a colour, channel or luminance range each pixel's noise decides for itself
whether the local edit applies, which leaves specks. The preview an AI judges is averaged down
and does not show them. Here the photo is reduced by taking every n-th pixel, which keeps the
full noise, and rendered as it is and once more with the range masks smoothed. What differs in
areas without detail is speckle; real detail (leaves, lit windows) is not looked at.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from lumora.core.params import EditParams, GeometryParams
from lumora.masks.spec import ChannelMask, ColorRangeMask, LuminanceRangeMask, MaskSpec

SIDE = 1024
SMOOTH = 0.003  # of the width of the reduced photo: about 3 px, enough to average the noise
WINDOW = 12.0  # px; how wide the strength of the specks is averaged


def _ranged(params: EditParams) -> list[int]:
    """Local edits with a range and no smoothing."""
    return [i for i, a in enumerate(params.local)
            if isinstance(a.mask, MaskSpec) and not a.mask.smooth and a.amount > 0
            and any(isinstance(c.shape, (ChannelMask, ColorRangeMask, LuminanceRangeMask))
                    for c in a.mask.components)]


def _smoothed(params: EditParams, which: list[int]) -> EditParams:
    return params.model_copy(update={"local": [
        a.model_copy(update={"mask": a.mask.model_copy(update={"smooth": SMOOTH})})
        if i in which else a for i, a in enumerate(params.local)]})


def _specks(as_is: np.ndarray, quiet: np.ndarray, calm: np.ndarray) -> np.ndarray:
    """Strength of the pixel-sized difference around each calm pixel, in display levels."""
    d = as_is - quiet
    d -= cv2.GaussianBlur(d, (0, 0), 3.0)  # a mask that ends elsewhere is no speck
    on = calm.astype(np.float32)
    power = cv2.GaussianBlur((d * d).sum(axis=-1) / 3 * on, (0, 0), WINDOW)
    near = cv2.GaussianBlur(on, (0, 0), WINDOW)
    return np.where(calm & (near > 0.3), np.sqrt(power / np.maximum(near, 1e-3)), 0) * 255


def speckle_metrics(img: np.ndarray, params: EditParams,
                    masks: dict[str, np.ndarray] | None = None,
                    meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """`speckle` (display levels) of the worst place of an edit on the linear photo `img`, with
    `speckle_at` (x, y of the uncropped photo, 0..1) and `speckle_local`, the number of the
    local edit that does most of it. Empty without a range that lacks `smooth`."""
    from lumora.ai.artifacts import _light, _smooth
    from lumora.ai.checks import THRESHOLDS
    from lumora.core.io import to_display
    from lumora.single.render import render

    which = _ranged(params)
    if not which:
        return {}
    n = max(1, round(max(img.shape[:2]) / SIDE))
    few = np.ascontiguousarray(img[::n, ::n], np.float32)
    params = params.model_copy(update={
        "geometry": GeometryParams(),
        "effects": params.effects.model_copy(update={"grain": 0.0}),
        "film": params.film.model_copy(update={"grain": 0.0})})

    def show(p: EditParams) -> np.ndarray:
        return to_display(render(few, p, masks=masks, meta=meta)).astype(np.float32)

    as_is, quiet = show(params), show(_smoothed(params, which))
    calm = _smooth(_light(quiet))
    found = _specks(as_is, quiet, calm)
    worst = float(found.max())
    y, x = np.unravel_index(int(np.argmax(found)), found.shape)
    out: dict[str, Any] = {"speckle": round(worst, 1)}
    if worst > THRESHOLDS["speckle"][0]:
        out["speckle_at"] = [round(float(x + 0.5) / few.shape[1], 3),
                             round(float(y + 0.5) / few.shape[0], 3)]
        # the one whose smoothing leaves the least at that place
        left = {i: _specks(show(_smoothed(params, [i])), quiet, calm)[y, x] for i in which} \
            if len(which) > 1 else {which[0]: 0.0}
        out["speckle_local"] = min(left, key=left.__getitem__)
    return out
