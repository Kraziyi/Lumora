"""Star reduction for night-sky images: separate the star layer (small bright features) from
the smooth sky and subtract part of it, so the Milky Way and nebulae read better. The amount
is a decision (lumora.ai.milky_way)."""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance


def star_layer(img: np.ndarray, fwhm: float = 3.0, k: float = 3.0) -> np.ndarray:
    """Stars only (H x W x 3, >= 0): white top-hat, kept where it rises clearly above noise."""
    r = max(2, int(round(fwhm * 1.5)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    opened = np.dstack([cv2.morphologyEx(img[..., c], cv2.MORPH_OPEN, se) for c in range(3)])
    top = np.clip(img - opened, 0, None)
    t = luminance(top)
    noise = 1.4826 * float(np.median(np.abs(t - np.median(t)))) + 1e-9
    m = (t > k * noise).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)
    return (top * m[..., None]).astype(np.float32)


def reduce_stars(img: np.ndarray, amount: float, fwhm: float = 3.0) -> np.ndarray:
    """Subtract `amount` (0..1) of the star layer."""
    if amount <= 0:
        return img
    return np.clip(img - amount * star_layer(img, fwhm), 0, None).astype(np.float32)
