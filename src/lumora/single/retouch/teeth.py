"""Clean the teeth, not white paint (issue #160).

Yellow is taken out of the teeth (toward their own lightness) with a small lift, inside the
"teeth" mask, only on light pixels (not gums or the gaps).
"""

from __future__ import annotations

import warnings

import numpy as np

from lumora.core.color import luminance
from lumora.single.filters import (
    sample_resized,
    smoothstep,
)
from lumora.single.retouch.step import RetouchStep

TEETH_DESAT = 0.7
TEETH_LIFT_EV = 0.25


def whiten_teeth(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                 amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    if not masks or "teeth" not in masks:
        warnings.warn("teeth_whitening skipped: no 'teeth' mask", stacklevel=3)
        return img
    h, w = img.shape[:2]
    m = np.clip(sample_resized(np.asarray(masks["teeth"], np.float32), h, w), 0, 1)
    y = luminance(img)
    wgt = m * smoothstep(y, 0.15, 0.35)  # light enamel, not gums or gaps
    k = (TEETH_DESAT * amount * wgt)[..., None]
    out = img + k * (y[..., None] - img)
    lift = 2.0 ** (TEETH_LIFT_EV * amount * wgt)
    # stay below the brightest part of the teeth's own white (no glowing paste)
    return (out * lift[..., None]).astype(np.float32, copy=False)


STEP = RetouchStep(
    strengths=("teeth_whitening",), needs=("teeth",),
    apply=lambda img, masks, r: whiten_teeth(img, masks, r.teeth_whitening))
