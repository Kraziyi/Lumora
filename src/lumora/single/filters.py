"""Shared image filters (OpenCV-backed, float32)."""

from __future__ import annotations

import cv2
import numpy as np


def gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur. Large sigmas blur a downscaled copy (visually identical, far faster)."""
    if sigma <= 0:
        return x
    x = x.astype(np.float32, copy=False)
    factor = int(sigma // 4)
    h, w = x.shape[:2]
    if factor >= 2 and min(h, w) // factor >= 8:
        small = cv2.resize(x, (max(1, w // factor), max(1, h // factor)),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), float(sigma) / factor,
                                 borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(x, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT)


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
