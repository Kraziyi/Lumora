"""Colour palette: warm light toward one hue, cool light toward another (`PaletteParams`).

HSL bands move a range of hues and stop, so a cloud that crosses the limit of a band gets a
patch with an edge. Here the move is one smooth function of the colour. It works in Oklab,
where turning a blue toward violet does not change how light or how strong it looks.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import RGB_TO_XYZ, apply_matrix, srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import PaletteParams
from lumora.single.filters import smoothstep

_XYZ_TO_LMS = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                        [0.0329845436, 0.9293118715, 0.0361456387],
                        [0.0482003018, 0.2643662691, 0.6338517070]])
_LMS_TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                        [1.9779984951, -2.4285922050, 0.4505937099],
                        [0.0259040371, 0.7827717662, -0.8086757660]])
_TO_LMS = _XYZ_TO_LMS @ RGB_TO_XYZ
_FROM_LMS = np.linalg.inv(_TO_LMS)
_FROM_LAB = np.linalg.inv(_LMS_TO_LAB)

WARM_AXIS = 55.0  # Oklab hue of warm light; the opposite is cool
SPLIT = 0.05  # how far `balance` 1 moves the limit between warm and cool on that axis
SOFT = 0.03  # half the width of the change from one to the other, for pale colours
SOFT_HUE = 0.8  # the same for strong colours, as a share of their chroma: a pink cloud lies
# on the limit, and a narrow change would split it into orange and violet along its noise
PULL = 0.65  # share of the way at amount 1: pinks beside the gold stay pinks
WARM_REACH = (30.0, 100.0)  # degrees from the target hue: all of the pull, none of it
COOL_REACH = (60.0, 125.0)
SHADE = (0.55, 0.95)  # Oklab lightness: what is darker is shade, what is lighter is lit
SHADE_COOL = 0.6  # chroma of the cool colour that replaces the warm one there
LEAVES = (80.0, 125.0)  # Oklab hues where yellow ends and leaves begin: they do not turn gold


def to_oklab(img: np.ndarray) -> np.ndarray:
    """Oklab of linear working-space RGB."""
    return apply_matrix(np.cbrt(apply_matrix(img, _TO_LMS)), _LMS_TO_LAB)


def from_oklab(lab: np.ndarray) -> np.ndarray:
    return apply_matrix(apply_matrix(lab, _FROM_LAB) ** 3, _FROM_LMS)


def oklab_hue(hue_deg: float) -> float:
    """Oklab hue in degrees of a fully saturated colour-picker (HSV) hue."""
    rgb = cv2.cvtColor(np.array([[[hue_deg % 360, 1.0, 1.0]]], np.float32), cv2.COLOR_HSV2RGB)
    _, a, b = to_oklab(srgb_to_work(srgb_to_linear(rgb)))[0, 0]
    return float(np.degrees(np.arctan2(b, a)))


def warmth(lab: np.ndarray) -> np.ndarray:
    """How warm (+) or cool (-) each Oklab colour is."""
    u = np.radians(WARM_AXIS)
    return lab[..., 1] * np.float32(np.cos(u)) + lab[..., 2] * np.float32(np.sin(u))


def apply_palette(img: np.ndarray, p: PaletteParams) -> np.ndarray:
    if p.is_identity():
        return img
    lab = to_oklab(np.maximum(img, 0).astype(np.float32, copy=False))
    split = -SPLIT * p.balance
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    soft = np.sqrt(SOFT ** 2 + (SOFT_HUE * chroma) ** 2)
    warm = smoothstep((warmth(lab) - split) / soft, -1.0, 1.0)
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    # past yellow, up to the hue opposite the warm axis
    leaf = smoothstep(hue, *LEAVES) + (hue < WARM_AXIS - 180.0)
    turn = np.zeros_like(chroma)
    gain = np.ones_like(chroma)
    further = 40.0 * max(p.balance, 0.0)  # what counts as warm is reached as well
    sides = warm * (1.0 - leaf), 1.0 - warm
    for target, share, reach in ((p.warm_hue_deg, sides[0], [r + further for r in WARM_REACH]),
                                 (p.cool_hue_deg, sides[1], COOL_REACH)):
        d = (np.float32(oklab_hue(target)) - hue + 180.0) % 360.0 - 180.0
        near = p.amount * share * (1.0 - smoothstep(np.abs(d), *reach))
        turn += PULL * near * d
        gain += p.saturation * near
    # one turn from both pulls: colours between warm and cool keep their strength
    h = np.radians(hue + turn)
    c = chroma * gain
    a, b = c * np.cos(h), c * np.sin(h)
    if p.shade:  # less sun and more sky light: through grey, not round the hues
        s = p.shade * p.amount * sides[0] * (1.0 - smoothstep(lab[..., 0], *SHADE))
        cool = np.radians(oklab_hue(p.cool_hue_deg))
        a += s * (SHADE_COOL * c * np.float32(np.cos(cool)) - a)
        b += s * (SHADE_COOL * c * np.float32(np.sin(cool)) - b)
    out = from_oklab(np.stack([lab[..., 0], a, b], axis=-1))
    return out.astype(np.float32, copy=False)
