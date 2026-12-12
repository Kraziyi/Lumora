"""Shared image filters (OpenCV-backed, float32)."""

from __future__ import annotations

import cv2
import numpy as np


def gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return x
    return cv2.GaussianBlur(x.astype(np.float32, copy=False), (0, 0), float(sigma),
                            borderType=cv2.BORDER_REFLECT)


def box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Edge-preserving smoothing of `src` guided by single-channel `guide` (He et al.)."""
    radius = max(1, int(radius))
    g = guide.astype(np.float32, copy=False)
    s = src.astype(np.float32, copy=False)
    mean_g = box(g, radius)
    mean_s = box(s, radius)
    cov = box(g * s, radius) - mean_g * mean_s
    var = box(g * g, radius) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_s - a * mean_g
    return box(a, radius) * g + box(b, radius)


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def image_scale(img: np.ndarray) -> float:
    """Length of the image diagonal; spatial radii are expressed as fractions of it."""
    h, w = img.shape[:2]
    return float(np.hypot(h, w))
