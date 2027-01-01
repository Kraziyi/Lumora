"""Soften dark circles under the eyes (issue #51 / #160).

Light and colour only, never shape, and never all the way: painting them out reads as fake.
Dark circles and the shadow of bags are a smooth deficit of light (and often a blue/purple
cast) under the eyes compared with the cheek skin around. Per colour channel, the smooth
under-eye level is pulled toward the smooth level of the skin around it, by up to
UNDER_EYE_MAX of the difference. Only the smooth part changes, so texture, lashes and pores
stay. The correction is a whole-image field (computed once on the analysis pass), so tiles
and previews agree.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from lumora.single.filters import (
    _REGION,
    AnalysisDone,
    sample_resized,
)
from lumora.single.retouch.step import RetouchStep

UNDER_EYE_MAX = 0.75
UNDER_EYE_FIELD = 512  # side of the correction field


def _nblur(x: np.ndarray, m: np.ndarray, sig: float) -> np.ndarray:
    num = cv2.GaussianBlur(x * m[..., None] if x.ndim == 3 else x * m, (0, 0), sig)
    den = cv2.GaussianBlur(m, (0, 0), sig)
    den = np.maximum(den, 1e-4)
    return num / (den[..., None] if x.ndim == 3 else den)


def _under_eye_field(img: np.ndarray, under: np.ndarray, skin: np.ndarray,
                     face: np.ndarray) -> np.ndarray:
    """Per-channel log correction (ref - level) inside the under-eye mask, low resolution."""
    h, w = img.shape[:2]
    s = min(1.0, UNDER_EYE_FIELD / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))

    def rs(x):
        return cv2.resize(np.asarray(x, np.float32), size, interpolation=cv2.INTER_AREA)

    small, u, sk, f = rs(img), np.clip(rs(under), 0, 1), np.clip(rs(skin), 0, 1), rs(face)
    fs = float(np.sqrt(max((f > 0.5).sum(), 1)))
    lg = np.log(np.maximum(small, 1e-5)).astype(np.float32)
    inner = (u > 0.5).astype(np.float32) * sk
    around = sk * (1 - np.clip(cv2.dilate(u, np.ones((3, 3), np.uint8)) * 2, 0, 1))
    level = _nblur(lg, inner, max(1.0, 0.05 * fs))
    ref = _nblur(lg, around, max(1.5, 0.15 * fs))
    corr = ref - level
    # brighten and neutralise; never darken the under-eye area overall
    lum = corr.mean(axis=2, keepdims=True)
    corr = corr - lum + np.clip(lum, 0, 1.0)
    return np.clip(corr, -0.5, 1.0)


def soften_under_eyes(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                      amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    need = {"under_eyes", "skin", "face"}
    if not masks or not need <= set(masks):
        warnings.warn("under_eye skipped: needs the 'under_eyes', 'skin' and 'face' masks",
                      stacklevel=3)
        return img
    h, w = img.shape[:2]
    reg = _REGION.get()
    field = reg.fields.get("under_eye") if reg is not None else None
    if field is None:
        field = _under_eye_field(img, masks["under_eyes"], masks["skin"], masks["face"])
        if reg is not None and reg.analysis:
            reg.fields["under_eye"] = field
            if reg.wanted <= reg.fields.keys():
                raise AnalysisDone
    corr = np.stack([sample_resized(field[..., k], h, w) for k in range(3)], axis=-1)
    m = np.clip(sample_resized(np.asarray(masks["under_eyes"], np.float32), h, w), 0, 1)
    gain = np.exp(np.float32(UNDER_EYE_MAX * amount) * corr * m[..., None])
    return (img * gain).astype(np.float32, copy=False)


STEP = RetouchStep(
    strengths=("under_eye",), needs=("under_eyes", "skin", "face"),
    apply=lambda img, masks, r: soften_under_eyes(img, masks, r.under_eye),
    field="under_eye")
