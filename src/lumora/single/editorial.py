"""Editorial portrait tone (issue #155): shine reduction, skin highlight roll-off and a
black-and-white mixer.

- shine: on the face (eyes, brows, lips and teeth left out), pixels near clipping are moved
  toward the surrounding skin (its colour, a little brighter so they still read as lit);
  the surrounding colour is a masked blur at 6 % of the face size.
- roll-off: skin luminance above display 0.72 gets a soft shoulder; luminance only.
- mono: grey = working-space luminance times 2**(per-hue weight x saturation).
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.core.params import HSL_BANDS, MonoParams, RetouchParams
from lumora.single.dodge_burn import face_size_px
from lumora.single.filters import current_region, sample_resized, smoothstep

SHINE_LO, SHINE_HI = 0.80, 0.97  # display max channel
SHINE_LIFT = 1.25  # healed hotspots stay this much brighter than the skin around
SHINE_SIGMA = 0.06  # of the face size
ROLL_T = 0.72


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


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


def apply_mono(img: np.ndarray, p: MonoParams) -> np.ndarray:
    if not p.enabled:
        return img
    from lumora.single.color import _band_weights

    y = luminance(img)
    weights = {b: getattr(p, b) for b in HSL_BANDS if getattr(p, b)}
    if weights:
        peak = np.maximum(img.max(axis=2, keepdims=True), 1.0)
        disp = linear_to_srgb(np.clip(img / peak, 0, 1)).astype(np.float32)
        hsv = cv2.cvtColor(disp, cv2.COLOR_RGB2HSV)
        bw = _band_weights(hsv[..., 0], set(weights))
        ev = sum(bw[b] * np.float32(v) for b, v in weights.items()) * hsv[..., 1]
        y = y * np.exp2(ev)
    return np.repeat(y[..., None], 3, axis=2).astype(np.float32, copy=False)


def apply_editorial(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                    p: RetouchParams) -> np.ndarray:
    out = reduce_shine(img, masks, p.shine_reduction)
    return roll_off_skin(out, masks, p.skin_highlight_rolloff)
