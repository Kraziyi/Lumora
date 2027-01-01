"""Fade the nasolabial folds (issue #160).

The fold is a smooth shadow band from the nose wing past the mouth corner. Its smooth
lightness (one gain for all channels, so its colour stays) is lifted toward the cheek beside
it by up to SMILE_MAX of the difference; never darkened, texture and the crease's fine line
kept, as with under_eye.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.single.filters import (
    _REGION,
    AnalysisDone,
    sample_resized,
)
from lumora.single.retouch.step import RetouchStep
from lumora.single.retouch.under_eye import UNDER_EYE_FIELD, _nblur

SMILE_MAX = 1.0


def _fold_field(img: np.ndarray, folds: np.ndarray, skin: np.ndarray,
                face: np.ndarray) -> np.ndarray:
    """Log lift (cheek level - fold level, >= 0) inside the fold mask, low resolution."""
    h, w = img.shape[:2]
    s = min(1.0, UNDER_EYE_FIELD / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))

    def rs(x):
        return cv2.resize(np.asarray(x, np.float32), size, interpolation=cv2.INTER_AREA)

    f, sk, fc = np.clip(rs(folds), 0, 1), np.clip(rs(skin), 0, 1), rs(face)
    fs = float(np.sqrt(max((fc > 0.5).sum(), 1)))
    y = np.log(np.maximum(luminance(rs(img)), 1e-5)).astype(np.float32)
    # the fold's own smooth level, pixel by pixel (pores and the crease line are finer),
    # against the skin level round the fold
    ring = cv2.dilate(f, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(3, int(0.12 * fs) | 1),) * 2))
    around = sk * np.clip(ring - f * 2, 0, 1)
    level = _nblur(y, sk, max(1.0, 0.012 * fs))
    ref = _nblur(y, around, max(1.5, 0.08 * fs))
    return np.clip(ref - level, 0.0, 1.0)


def soften_smile_lines(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                       amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    need = {"smile_lines", "skin", "face"}
    if not masks or not need <= set(masks):
        warnings.warn("smile_lines skipped: needs the 'smile_lines', 'skin' and 'face' "
                      "masks", stacklevel=3)
        return img
    h, w = img.shape[:2]
    reg = _REGION.get()
    field = reg.fields.get("smile_lines") if reg is not None else None
    if field is None:
        field = _fold_field(img, masks["smile_lines"], masks["skin"], masks["face"])
        if reg is not None and reg.analysis:
            reg.fields["smile_lines"] = field
            if reg.wanted <= reg.fields.keys():
                raise AnalysisDone
    corr = sample_resized(field, h, w)
    m = np.clip(sample_resized(np.asarray(masks["smile_lines"], np.float32), h, w), 0, 1)
    m = m * np.clip(sample_resized(np.asarray(masks["skin"], np.float32), h, w), 0, 1)
    gain = np.exp(np.float32(SMILE_MAX * amount) * corr * m)
    return (img * gain[..., None]).astype(np.float32, copy=False)


STEP = RetouchStep(
    strengths=("smile_lines",), needs=("smile_lines", "skin", "face"),
    apply=lambda img, masks, r: soften_smile_lines(img, masks, r.smile_lines),
    field="smile_lines")
