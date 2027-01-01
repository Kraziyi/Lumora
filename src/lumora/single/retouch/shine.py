"""Oily shine and bright skin (issue #155).

- shine_reduction: on the face (eyes, brows, lips and teeth left out), pixels near clipping
  are moved toward the surrounding skin (its colour, a little brighter so they still read as
  lit); the surrounding colour is a masked blur at 6 % of the face size.
- skin_highlight_rolloff: skin luminance above display 0.72 gets a soft shoulder; luminance
  only.
"""

from __future__ import annotations

import warnings

import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.single.filters import (
    current_region,
    sample_resized,
    smoothstep,
)
from lumora.single.retouch.face import (
    _blur,
    face_size_px,
)
from lumora.single.retouch.step import RetouchStep

SHINE_LO, SHINE_HI = 0.80, 0.97  # display max channel
SHINE_LIFT = 1.25  # healed hotspots stay this much brighter than the skin around
SHINE_SIGMA = 0.06  # of the face size
ROLL_T = 0.72


def shine_halo(masks: dict[str, np.ndarray] | None, full_w: int) -> float:
    fs = face_size_px(masks, full_w)
    return 0.0 if fs is None else 4 * max(1.0, SHINE_SIGMA * fs) + 2


def _mask(masks, name: str, h: int, w: int) -> np.ndarray | None:
    if not masks or name not in masks:
        return None
    return np.clip(sample_resized(np.asarray(masks[name], np.float32), h, w), 0, 1)


def reduce_shine(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                 amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    h, w = img.shape[:2]
    face = _mask(masks, "face", h, w)
    if face is None:
        warnings.warn("shine_reduction skipped: no 'face' mask", stacklevel=3)
        return img
    feats = [m for k in ("eyes", "brows", "lips", "teeth") if (m := _mask(masks, k, h, w))
             is not None]
    region = face * (1.0 - np.maximum.reduce(feats)) if feats else face
    disp_max = linear_to_srgb(np.clip(img.max(axis=2), 0, 1))
    hot = smoothstep(disp_max, SHINE_LO, SHINE_HI) * region
    if not hot.any():
        return img
    fs = face_size_px(masks, current_region(h, w).full_w)
    sigma = max(1.0, SHINE_SIGMA * fs)
    wgt = (region * (1.0 - hot)).astype(np.float32)
    ref = _blur(img * wgt[..., None], sigma) / np.maximum(_blur(wgt, sigma), 1e-4)[..., None]
    target = np.minimum(img, ref * SHINE_LIFT)
    return (img + (amount * hot)[..., None] * (target - img)).astype(np.float32, copy=False)


def roll_off_skin(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                  amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    h, w = img.shape[:2]
    skin = _mask(masks, "skin", h, w)
    if skin is None:
        warnings.warn("skin_highlight_rolloff skipped: no 'skin' mask", stacklevel=3)
        return img
    y = luminance(img)
    yd = linear_to_srgb(np.clip(y, 0, 1))
    over = np.maximum(yd - ROLL_T, 0)
    k = 2.0 * amount
    yd2 = np.where(over > 0, ROLL_T + over / (1 + k * over / (1 - ROLL_T)), yd)
    gain = srgb_to_linear(yd2) / np.maximum(srgb_to_linear(yd), 1e-6)
    gain = np.where(y > 1, 1.0, gain)  # leave HDR values alone
    return (img * (1 + skin * (gain - 1))[..., None]).astype(np.float32, copy=False)


SHINE = RetouchStep(
    strengths=("shine_reduction",), needs=("face",),
    apply=lambda img, masks, r: reduce_shine(img, masks, r.shine_reduction),
    halo=lambda r, masks, h, w: shine_halo(masks, w))
ROLLOFF = RetouchStep(
    strengths=("skin_highlight_rolloff",), needs=("skin",),
    apply=lambda img, masks, r: roll_off_skin(img, masks, r.skin_highlight_rolloff))
