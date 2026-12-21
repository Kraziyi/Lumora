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


def ecc_affine(ref: np.ndarray, mov: np.ndarray,
               max_side: int = 1600) -> tuple[np.ndarray, float]:
    """2x3 affine mapping reference coordinates to `mov` coordinates (use with
    WARP_INVERSE_MAP), and the ECC correlation (1 = perfect, < ~0.8 = unreliable).

    Handles focus breathing (small scale changes) and small shifts/rotations. A translation
    estimate seeds the affine search so larger shifts converge.
    """
    r, s = _gray8(ref, max_side)
    m, _ = _gray8(mov, max_side)
    r32, m32 = r.astype(np.float32), m.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    warp = np.eye(2, 3, dtype=np.float32)
    cc = 0.0
    try:
        _, warp = cv2.findTransformECC(r32, m32, warp, cv2.MOTION_TRANSLATION, criteria,
                                       None, 5)
        cc, warp = cv2.findTransformECC(r32, m32, warp, cv2.MOTION_AFFINE, criteria, None, 5)
    except cv2.error:
        pass
    warp = warp.copy()
    warp[:, 2] /= s
    return warp, float(cc)


def align_affine(frames: list[np.ndarray], ref_index: int = 0,
                 max_side: int = 1600, *, device: str | None = None
                 ) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    """Align every frame onto frames[ref_index] with an affine warp.

    Returns the aligned frames and, per frame, its magnification relative to the reference,
    shift in pixels and ECC correlation.
    """
    import os

    from lumora.accel.device import compute_device

    # Standalone affine round trips were slower than OpenCV at both tested sizes.
    choice = device if device is not None else os.getenv("LUMORA_DEVICE") or "auto"
    backend = "cpu" if choice.strip().lower() == "auto" else compute_device(device)
    ref = frames[ref_index]
    out, info = [], []
    for i, f in enumerate(frames):
        if i == ref_index:
            out.append(f)
            info.append({"scale": 1.0, "dx": 0.0, "dy": 0.0, "correlation": 1.0})
            continue
        warp, cc = ecc_affine(ref, f, max_side)
        moved = None
        if backend != "cpu":
            import torch

            from lumora.accel.focus import affine

            try:
                moved = affine(f, warp, ref.shape[:2], backend)
            except torch.OutOfMemoryError:
                pass
        out.append(warp_to(ref.shape[:2], f, warp) if moved is None else moved)
        info.append({"scale": float(np.sqrt(abs(np.linalg.det(warp[:, :2])))),
                     "dx": float(warp[0, 2]), "dy": float(warp[1, 2]), "correlation": cc})
    return out, info
