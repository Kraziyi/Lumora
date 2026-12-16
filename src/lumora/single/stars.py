"""Stars in night-sky images: separate the star layer (small bright features) from the smooth
sky. `reduce_stars` subtracts part of it, so the Milky Way and nebulae read better (the
amount is a decision, lumora.ai.milky_way). `separate_stars` returns both layers, so the
renderer can grade the starless sky and add the stars back with their own controls
(EditParams.stars, issue #65)."""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance


def _radius(fwhm: float) -> int:
    return max(2, int(round(fwhm * 1.5)))


def star_halo(fwhm: float = 3.0) -> int:
    """Pixels of context `star_layer` needs around a tile (opening, dilation, blur)."""
    return 2 * _radius(fwhm) + 6


def _top_hat(img: np.ndarray, fwhm: float) -> np.ndarray:
    r = _radius(fwhm)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    opened = np.dstack([cv2.morphologyEx(img[..., c], cv2.MORPH_OPEN, se) for c in range(3)])
    return np.clip(img - opened, 0, None)


def star_noise(img: np.ndarray, fwhm: float = 3.0) -> float:
    """Noise level of the top-hat luminance (robust sigma), the threshold scale of
    `star_layer`. Measure it once on the whole image so tiles agree."""
    t = luminance(_top_hat(img, fwhm))
    return 1.4826 * float(np.median(np.abs(t - np.median(t)))) + 1e-9


def star_layer(img: np.ndarray, fwhm: float = 3.0, k: float = 3.0,
               noise: float | None = None) -> np.ndarray:
    """Stars only (H x W x 3, >= 0, <= img): white top-hat, kept where it rises clearly
    above noise. noise: from `star_noise` (default: measured on `img`)."""
    top = _top_hat(img, fwhm)
    t = luminance(top)
    if noise is None:
        noise = 1.4826 * float(np.median(np.abs(t - np.median(t)))) + 1e-9
    m = (t > k * noise).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)
    return (top * m[..., None]).astype(np.float32)


def separate_stars(img: np.ndarray, fwhm: float = 3.0, k: float = 3.0,
                   noise: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(starless, stars) with starless + stars == img and both >= 0.

    Classical: the star layer is the thresholded white top-hat (`star_layer`), the
    starless layer is what is left. fwhm: typical star size in pixels.
    """
    img = np.asarray(img, np.float32)
    stars = star_layer(img, fwhm, k, noise)
    return np.maximum(img - stars, 0).astype(np.float32), stars


def reduce_stars(img: np.ndarray, amount: float, fwhm: float = 3.0) -> np.ndarray:
    """Subtract `amount` (0..1) of the star layer."""
    if amount <= 0:
        return img
    return np.clip(img - amount * star_layer(img, fwhm), 0, None).astype(np.float32)
