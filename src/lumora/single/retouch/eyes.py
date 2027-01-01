"""The eyes (issues #159, #160): each part by itself, light and colour only.

- sclera_whitening: bright, not too colourful pixels inside the "eyes" mask move toward a
  neutral of the same luminance; the iris (dark) is left alone, catchlights are already
  neutral.
- eye_brighten: the iris (the darker part inside the "eyes" mask) lifted up to +EYE_MAX_EV.
"""

from __future__ import annotations

import warnings

import numpy as np

from lumora.core.color import luminance, rgb_to_lab
from lumora.single.filters import (
    sample_resized,
    smoothstep,
)
from lumora.single.retouch.step import RetouchStep

SCLERA_MAX = 0.85
EYE_MAX_EV = 0.35


def whiten_sclera(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                  amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    if not masks or "eyes" not in masks:
        warnings.warn("sclera_whitening skipped: no 'eyes' mask", stacklevel=3)
        return img
    h, w = img.shape[:2]
    eyes = np.clip(sample_resized(np.asarray(masks["eyes"], np.float32), h, w), 0, 1)
    lab = rgb_to_lab(img)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    wgt = eyes * smoothstep(lab[..., 0], 50.0, 65.0) * (1.0 - smoothstep(chroma, 30.0, 45.0))
    y = luminance(img)[..., None]
    k = (SCLERA_MAX * amount * wgt)[..., None]
    return (img + k * (y - img)).astype(np.float32, copy=False)


def brighten_eyes(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                  amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    if not masks or "eyes" not in masks:
        warnings.warn("eye_brighten skipped: no 'eyes' mask", stacklevel=3)
        return img
    h, w = img.shape[:2]
    m = np.clip(sample_resized(np.asarray(masks["eyes"], np.float32), h, w), 0, 1)
    y = luminance(img)
    iris = m * (1.0 - smoothstep(y, 0.12, 0.3))  # the darker part: iris, not the whites
    gain = 2.0 ** (EYE_MAX_EV * amount * iris)
    return (img * gain[..., None]).astype(np.float32, copy=False)


SCLERA = RetouchStep(
    strengths=("sclera_whitening",), needs=("eyes",),
    apply=lambda img, masks, r: whiten_sclera(img, masks, r.sclera_whitening))
IRIS = RetouchStep(
    strengths=("eye_brighten",), needs=("eyes",),
    apply=lambda img, masks, r: brighten_eyes(img, masks, r.eye_brighten))
