"""Optional colour-preserving diffusion of bright stars in a sky mask."""

import cv2
import numpy as np

from lumora.accel.sky import attempt, diffuse
from lumora.core.color import luminance
from lumora.single.stars import star_layer


def _blur(image, kernels):
    return sum(weight * cv2.sepFilter2D(image, -1, kernel, kernel)
               for weight, kernel in kernels)


def soft_star_glow(img, *, mask=None, glow_strength=0., small_star_fade=0.,
                   bright_fraction=.004, taper=.05, flux_preserving=True,
                   fwhm=3., device=None):
    """Rank compact components by flux. Distribute light only within the sky."""
    if not glow_strength and not small_star_fade:
        return img
    sky = np.ones(img.shape[:2], np.float32) if mask is None else mask.astype(np.float32)
    stars = star_layer(img, fwhm)
    flux = luminance(stars) * sky
    active = (flux > 0) & (sky > .5)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(active.astype(np.uint8))
    widths, heights = stats[:, 2], stats[:, 3]
    compact = np.maximum(widths, heights) <= 3 * np.minimum(widths, heights)
    compact[0] = False
    ids = np.flatnonzero(compact)
    if not len(ids):
        return img
    totals = np.bincount(labels.ravel(), weights=flux.ravel(), minlength=count)
    ranked = ids[np.argsort(-totals[ids], kind="stable")]
    percentile = np.arange(len(ids)) / len(ids)
    t = np.clip((percentile - bright_fraction) / max(taper, 1e-6), 0, 1)
    weights = np.zeros(count, np.float32)
    weights[ranked] = 1 - t * t * (3 - 2 * t)
    bright = weights[labels]
    faded = stars * (small_star_fade * (compact[labels] - bright))[..., None]
    layer = stars * (glow_strength * bright)[..., None]
    kernels = []
    for weight, scale in ((.5, 1), (.3, 8 / 3), (.2, 20 / 3)):
        sigma = fwhm * scale
        radius = max(1, round(4 * sigma))
        kernel = cv2.getGaussianKernel(2 * radius + 1, sigma, cv2.CV_32F)
        kernels.append((weight, kernel))
    restore = flux_preserving and small_star_fade > 0
    wide = [(1., kernels[-1][1])]
    glow = attempt(device, diffuse, layer, kernels, faded if restore else None)
    if glow is None:
        glow = _blur(layer, kernels)
        if restore:
            glow += _blur(faded, wide)
    return np.where(sky[..., None] > 0, img + (glow - faded) * sky[..., None], img)
