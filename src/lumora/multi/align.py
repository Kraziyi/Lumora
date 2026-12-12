"""Frame alignment shared by HDR, focus stacking, timelapse stabilisation."""

from __future__ import annotations

import cv2
import numpy as np


def _gray8(img: np.ndarray, max_side: int = 1600) -> tuple[np.ndarray, float]:
    y = img.mean(axis=2) if img.ndim == 3 else img
    h, w = y.shape
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        y = cv2.resize(y, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    y = np.clip(y, 0, 1) ** (1 / 2.2)
    return (y * 255).astype(np.uint8), s


def ecc_translation(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    """Estimate a 2x3 affine (translation only) that maps `mov` onto `ref`."""
    r, s = _gray8(ref)
    m, _ = _gray8(mov)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        _, warp = cv2.findTransformECC(r.astype(np.float32), m.astype(np.float32), warp,
                                       cv2.MOTION_TRANSLATION, criteria, None, 5)
    except cv2.error:
        pass
    warp[:, 2] /= s
    return warp


def warp_to(ref_shape: tuple[int, int], img: np.ndarray, warp: np.ndarray) -> np.ndarray:
    h, w = ref_shape
    return cv2.warpAffine(img, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def align_stack(frames: list[np.ndarray], ref_index: int = 0) -> list[np.ndarray]:
    ref = frames[ref_index]
    out = []
    for i, f in enumerate(frames):
        out.append(f if i == ref_index else warp_to(ref.shape[:2], f, ecc_translation(ref, f)))
    return out
