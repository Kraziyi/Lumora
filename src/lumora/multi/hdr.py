"""Bracketed exposure merge.

Two modes:
- `fuse`: Mertens exposure fusion -> display-ready, natural look, no tone mapping needed.
- `merge_radiance`: weighted radiance merge using exposure times -> linear HDR for grading.
TODO(phase-2): ghost removal (moving clouds/water) via per-pixel consistency masks.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.multi.align import align_stack


def fuse(frames: list[np.ndarray], align: bool = True) -> np.ndarray:
    """Mertens exposure fusion. Input/output: linear float32 RGB."""
    if align:
        frames = align_stack(frames, ref_index=len(frames) // 2)
    disp = [linear_to_srgb(f).astype(np.float32) for f in frames]
    fused = cv2.createMergeMertens().process(disp)
    return srgb_to_linear(np.clip(fused, 0, 1)).astype(np.float32)


def merge_radiance(frames: list[np.ndarray], exposure_s: list[float],
                   align: bool = True) -> np.ndarray:
    """Hat-weighted average of frame/exposure_time in linear space (RAW-derived input)."""
    if len(frames) != len(exposure_s):
        raise ValueError("one exposure time per frame")
    if align:
        frames = align_stack(frames, ref_index=len(frames) // 2)
    num = np.zeros_like(frames[0], dtype=np.float64)
    den = np.zeros_like(frames[0], dtype=np.float64)
    for f, t in zip(frames, exposure_s, strict=True):
        w = 1.0 - np.abs(2.0 * np.clip(f, 0, 1) - 1.0) ** 4  # trust mid-tones
        num += w * f / t
        den += w
    rad = num / np.maximum(den, 1e-6)
    ref_t = sorted(exposure_s)[len(exposure_s) // 2]
    return (rad * ref_t).astype(np.float32)
