"""Panorama stitching. Phase 2: OpenCV Stitcher; Hugin via lumora.engines for hard cases."""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.image import linear_to_srgb, srgb_to_linear


def stitch(frames: list[np.ndarray]) -> np.ndarray:
    imgs = [(linear_to_srgb(f) * 255).astype(np.uint8) for f in frames]
    status, pano = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch(imgs)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"stitching failed with status {status}")
    return srgb_to_linear(pano.astype(np.float32) / 255.0).astype(np.float32)
