"""Mask "milky_way": the star clouds of the Milky Way, measured in one night photo or a stack.

Heavy finishes of night landscapes lift the bright star clouds and leave the dust lanes and
the sky around them dark. A radial mask cannot do that: it lifts the lanes with the clouds.
This mask follows the light that is there. Stars are taken out on a small copy, the smooth
sky (gradient, light pollution, vignetting) is fitted to the darker part of the sky, and what
stands above it is the band: 1 in the brightest clouds, little in dust lanes (so the band keeps
together when it is lifted), about 0 in plain sky.

A photo without a band gives no mask: it needs a sky full of stars, and what stands out has
to be faint, large and long (not a cloud, a dome of light or the halo of the moon).
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance

SIDE = 768
DEGREE, UPRIGHT = 3, 6  # of the smooth sky, and by height alone
FINE, COARSE, BROAD = 0.004, 0.012, 0.06  # blurs, of the diagonal
WHOLE = 0.2  # share of the mask that is the band without its structure
FAINT, STRONG = 0.08, 1.6  # stops above the plain sky: weaker is noise, stronger is no band
SOFT = 0.75  # below 1: faint parts of the band count more
LONG = 1.4  # length over width at least
ARCH = 0.6  # a curve is used when it fits this much closer than a line
WIDE = 1.8  # times the spread of the bright places: arms beside a dust lane belong to it
STARS = 3000.0  # at least, per million pixels of sky in the small copy; clouds have specks too
MIN_SKY = 0.1  # of the picture


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _count_stars(y: np.ndarray, starless: np.ndarray, use: np.ndarray) -> int:
    top = y - starless
    noise = 1.4826 * float(np.median(np.abs(top[use] - np.median(top[use])))) + 1e-9
    peak = (top > 8 * noise) & (top >= cv2.dilate(top, np.ones((5, 5), np.uint8))) & use
    return int((peak & (top > 0.1 * starless)).sum())


def _above_plain_sky(starless: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Stops above a smooth surface fitted to the darker part of the sky."""
    h, w = starless.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xx / w * 2 - 1, yy / h * 2 - 1
    basis = np.stack([x ** i * y ** j for i in range(DEGREE + 1)
                      for j in range(DEGREE + 1 - i)]
                     # light near the horizon rises steeply, over the whole width
                     + [y ** j * x ** i for j in range(DEGREE + 1, UPRIGHT + 1)
                        for i in range(2)], -1)
    stops = np.log2(np.maximum(starless, 2.0 ** -14))
    keep, rest = use, np.zeros_like(stops)
    step = max(1, int(use.sum()) // 20000)
    for _ in range(12):
        c, *_ = np.linalg.lstsq(basis[keep][::step].astype(np.float64),
                                stops[keep][::step].astype(np.float64), rcond=None)
        rest = stops - (basis @ c).astype(np.float32)
        darker = use & (rest < 0.06)
        if darker.sum() < 0.1 * use.sum():
            break
        keep = darker
    return rest


def _along_band(places: np.ndarray) -> np.ndarray | None:
    """Weight that falls off away from the line (straight or an arch) through PLACES, None
    when they do not lie along one. It leaves out what a gradient leaves in the corners."""
    p = np.argwhere(places).astype(np.float64)
    if len(p) < 50:
        return None
    centre = p.mean(0)
    values, axes = np.linalg.eigh(np.cov((p - centre).T))
    if np.sqrt(values[1] / max(values[0], 1e-9)) < LONG:
        return None
    across, along = ((p - centre) @ axes).T
    scale = np.sqrt(values[1])

    def fit(degree: int) -> tuple[np.ndarray, float]:
        keep = np.ones(len(p), bool)
        for _ in range(4):
            curve = np.polyfit(along[keep] / scale, across[keep], degree)
            off = np.abs(across - np.polyval(curve, along / scale))
            width = float(np.sqrt(np.mean(off[keep] ** 2)))
            keep = off < 2 * width
        return curve, width

    curve, width = fit(1)
    arch, narrower = fit(2)
    if narrower < ARCH * width:
        curve, width = arch, narrower
    grid = np.moveaxis(np.indices(places.shape, dtype=np.float64), 0, -1) - centre
    u, v = np.moveaxis(grid @ axes, -1, 0)
    off = np.abs(u - np.polyval(curve, v / scale))
    return np.exp(-0.5 * (np.maximum(off - WIDE * width, 0) / width) ** 2).astype(np.float32)


def milky_way_mask(img: np.ndarray, sky: np.ndarray) -> np.ndarray | None:
    """Mask of the star clouds in linear `img` at its size, None when there is no band.
    `sky`: the sky mask, same size."""
    h, w = img.shape[:2]
    s = min(1.0, SIDE / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    y = luminance(cv2.resize(np.asarray(img, np.float32), size, interpolation=cv2.INTER_AREA))
    y = np.maximum(y, 0).astype(np.float32)
    inside = cv2.resize(np.asarray(sky, np.float32), size, interpolation=cv2.INTER_AREA)
    use = cv2.erode((inside > 0.98).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if use.mean() < MIN_SKY:
        return None
    starless = cv2.medianBlur(cv2.morphologyEx(y, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), 5)
    if _count_stars(y, starless, use) < STARS * use.sum() / 1e6:
        return None

    rest = _above_plain_sky(starless, use)
    diagonal = float(np.hypot(*y.shape))
    share = use.astype(np.float32)

    def smooth(sigma: float) -> np.ndarray:
        """Blur within the sky, so land does not bleed in."""
        return _blur(rest * share, sigma * diagonal) / np.maximum(
            _blur(share, sigma * diagonal), 1e-3)

    coarse = smooth(COARSE)
    plain = float(np.median(coarse[use & (coarse <= np.median(coarse[use]))]))
    top = float(np.percentile(coarse[use], 98)) - plain
    if not FAINT <= top <= STRONG:
        return None
    near = _along_band(use & (coarse - plain > 0.5 * top))
    if near is None:
        return None
    # faint parts are mostly noise at the fine scale, which would look like smoke once lifted
    share_seen = np.clip((coarse - plain) / top, 0, 1)
    seen = coarse + (smooth(FINE) - coarse) * share_seen - plain
    band = np.clip((seen - 0.05 * top) / (0.95 * top), 0, 1) ** SOFT * near
    # a share of the band as a whole, or a lifted band falls apart into separate clouds
    whole = _blur(band.astype(np.float32), BROAD * diagonal)
    whole = whole / max(float(whole.max()), 1e-6) * near
    band = (1 - WHOLE) * band + WHOLE * whole
    out = cv2.resize(band.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return (np.clip(out, 0, 1) * np.asarray(sky, np.float32)).astype(np.float32)
