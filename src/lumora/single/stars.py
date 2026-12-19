"""Stars in night-sky images: separate the star layer (small bright features) from the smooth
sky. `reduce_stars` subtracts part of it, so the Milky Way and nebulae read better: either
every star loses the same share, or only the faint ones do and the brightest stay as they are
(part of issue #95). The amounts are a decision (lumora.ai.milky_way). `separate_stars`
returns both layers, so the renderer can grade the starless sky and add the stars back with
their own controls (EditParams.stars, issue #65)."""

from __future__ import annotations

from typing import Any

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
               noise: float | None = None, *, device: str | None = None) -> np.ndarray:
    """Stars only (H x W x 3, >= 0, <= img): white top-hat, kept where it rises clearly
    above noise. noise: from `star_noise` (default: measured on `img`)."""
    from lumora.accel.photo import photo_device

    backend = photo_device(device)
    if backend != "cpu" and min(img.shape[:2]) > 3:
        import torch

        from lumora.accel.stars import extract

        try:
            return extract(img, _radius(fwhm), k, noise, backend)
        except torch.OutOfMemoryError:
            pass  # Retry the whole operation with the reference implementation.

    top = _top_hat(img, fwhm)
    t = luminance(top)
    if noise is None:
        noise = 1.4826 * float(np.median(np.abs(t - np.median(t)))) + 1e-9
    m = (t > k * noise).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 0.8)
    return (top * m[..., None]).astype(np.float32)


def separate_stars(img: np.ndarray, fwhm: float = 3.0, k: float = 3.0,
                   noise: float | None = None, *,
                   device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(starless, stars) with starless + stars == img and both >= 0.

    Classical: the star layer is the thresholded white top-hat (`star_layer`), the
    starless layer is what is left. fwhm: typical star size in pixels.
    """
    img = np.asarray(img, np.float32)
    stars = star_layer(img, fwhm, k, noise, device=device)
    return np.maximum(img - stars, 0).astype(np.float32), stars


# Stars are fully faded up to this many times `keep_bright` from the top of the ranking.
TAPER = 10.0
MIN_SNR = 5.0  # a star's peak over the noise of the star layer
MIN_DROP = 0.3  # share of its height a peak loses to a blur of the star size (a star: 0.44)
MIN_RANGE = 2.0  # the transition spans at least this brightness ratio: near-equal stars alike
EDGE = (0.15, 0.5)  # a footprint ends where the star's own light falls to this much noise


def _spread(points: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian of unit height at every point, scaled by the point's value."""
    return cv2.GaussianBlur(points, (0, 0), sigma) * (2 * np.pi * sigma**2)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _sky_between_stars(img: np.ndarray, free: np.ndarray, fwhm: float) -> np.ndarray:
    """The sky level everywhere, averaged from nearby pixels that belong to no star. Where
    there are none within about 4 fwhm (next to large stars) a wider average takes over."""
    h, w = free.shape
    f = free.astype(np.float32)
    lit = img * f[..., None]
    q = max(1, int(round(2 * fwhm)))
    size = (max(1, w // q), max(1, h // q))
    num = cv2.resize(lit, size, interpolation=cv2.INTER_AREA)
    den = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
    num, den = cv2.GaussianBlur(num, (0, 0), 3), cv2.GaussianBlur(den, (0, 0), 3)
    overall = lit.reshape(-1, 3).sum(axis=0, dtype=np.float64) / f.sum(dtype=np.float64)
    wide = (num + 1e-4 * overall.astype(np.float32)) / (den + 1e-4)[..., None]
    wide = cv2.resize(wide, (w, h), interpolation=cv2.INTER_LINEAR)
    weight = cv2.GaussianBlur(f, (0, 0), fwhm)[..., None]
    return (cv2.GaussianBlur(lit, (0, 0), fwhm) + 0.02 * wide) / (weight + 0.02)


def _local_noise(top: np.ndarray, sky: np.ndarray, tile: int) -> tuple[np.ndarray, np.ndarray]:
    """Median and robust noise of the star layer (H x W each), measured per tile: a stack is
    noisier in its corners, and a dense Milky Way has grain that a dark sky has not."""
    h, w = top.shape
    ny, nx = max(1, round(h / tile)), max(1, round(w / tile))

    def measure(v: np.ndarray) -> tuple[float, float]:
        m = float(np.median(v))
        return m, 1.4826 * float(np.median(np.abs(v - m))) + 1e-9

    grid = np.empty((ny, nx, 2), np.float32)
    grid[:] = measure(top[sky])
    for j in range(ny):
        for i in range(nx):
            box = np.s_[j * h // ny:(j + 1) * h // ny, i * w // nx:(i + 1) * w // nx]
            v = top[box][sky[box]]
            if v.size > 0.25 * top[box].size:
                grid[j, i] = measure(v)
    full = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    return full[..., 0], full[..., 1]


def faint_star_layer(img: np.ndarray, fwhm: float = 3.0, keep_bright: float = 0.01,
                     mask: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """The light of the faint stars (H x W x 3, >= 0), to be subtracted in part or in full.

    Stars are peaks of small-scale light that are as sharp as `fwhm` says; wider bumps are
    texture of the sky and stay. They are ranked by peak brightness. The brightest
    `keep_bright` (share of the detected stars, 0..1) are not in the layer at all, stars
    outside the top `TAPER * keep_bright` are in it completely, with a smoothstep in log
    brightness between the two. Where stars overlap, the light is shared out by how bright
    each one is at that pixel.

    The layer is exactly 0 outside the stars' footprints, which grow with brightness, and
    outside `mask` (the sky, H x W, 0..1). Inside a footprint only light above the sky level
    between the stars counts, so removing it leaves no holes. All sizes scale with `fwhm`
    (px). Also returns the footprint mask and counts of stars."""
    h, w = img.shape[:2]
    sky = np.ones((h, w), bool) if mask is None else mask > 0.5
    layer = np.zeros((h, w, 3), np.float32)
    info: dict[str, Any] = {"stars": 0, "kept": 0, "faded": 0,
                            "footprint": np.zeros((h, w), bool)}
    if not sky.any():
        return layer, info
    sigma = fwhm / 2.355
    # peaks of the small-scale light
    r = max(2, int(round(fwhm * 1.5)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    y = luminance(img).astype(np.float32)
    top = np.clip(y - cv2.morphologyEx(y, cv2.MORPH_OPEN, se), 0, None)
    top = cv2.GaussianBlur(top, (0, 0), max(0.3, 0.5 * sigma))
    level, noise = _local_noise(top, sky, max(32, int(round(40 * fwhm))))
    top -= level
    k = 2 * max(1, int(round(0.8 * fwhm))) + 1
    peak = (top == cv2.dilate(top, np.ones((k, k), np.uint8))) & (top > MIN_SNR * noise) & sky
    ys, xs = np.nonzero(peak)
    if not len(ys):
        return layer, info
    bright = top[ys, xs]
    # a bump of the sky itself is wider than a star, so a blur of the star size changes it less
    fine = cv2.GaussianBlur(y, (0, 0), max(0.3, 0.5 * sigma))
    drop = (fine - cv2.GaussianBlur(fine, (0, 0), sigma))[ys, xs]
    sharp = drop > MIN_DROP * bright
    if not sharp.any():
        return layer, info
    keep_bright = float(np.clip(keep_bright, 0, 1))
    taper = min(TAPER * keep_bright, (1 + keep_bright) / 2)
    lo, hi = np.quantile(bright[sharp], [1 - taper, 1 - keep_bright])
    lo = min(lo, hi / MIN_RANGE)
    # A clipped star is wider than the opening, which then sees only its rim. Judge those by
    # their height over a broader sky, so the rim counts as part of a bright star.
    q = max(1, int(round(1.2 * fwhm)))
    small = cv2.resize(y, (max(1, w // q), max(1, h // q)), interpolation=cv2.INTER_AREA)
    broad = cv2.morphologyEx(small, cv2.MORPH_OPEN, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (11, 11)))
    height = y[ys, xs] - cv2.resize(broad, (w, h), interpolation=cv2.INTER_LINEAR)[ys, xs]
    star = sharp | (height >= hi)
    ys, xs, bright, height = ys[star], xs[star], bright[star], height[star]
    bright = np.where(height >= hi, np.maximum(bright, height), bright)
    fade = 1 - _smoothstep(np.log(bright / lo) / float(np.log(hi / lo)))

    every = np.zeros((h, w), np.float32)
    every[ys, xs] = bright
    faint = np.zeros((h, w), np.float32)
    faint[ys, xs] = bright * fade
    core = _spread(every, sigma)
    # a weak wide halo lets a bright star claim the light around it
    share = (_spread(faint, sigma) + 0.05 * _spread(faint, 3 * sigma)) / np.maximum(
        core + 0.05 * _spread(every, 3 * sigma), 1e-12)
    foot = (core > EDGE[0] * noise) & sky
    info = {"stars": len(ys), "kept": int((fade <= 0).sum()), "faded": int((fade >= 1).sum()),
            "footprint": foot}
    free = sky & ~foot
    if not free.any():
        return layer, info
    light = np.clip(img - _sky_between_stars(img, free, fwhm), 0, None)
    gate = _smoothstep((core / noise - EDGE[0]) / (EDGE[1] - EDGE[0]))
    layer[foot] = (light * (gate * share)[..., None])[foot]
    return layer, info


def reduce_stars(img: np.ndarray, amount: float, fwhm: float = 3.0, keep_bright: float = 0.0,
                 mask: np.ndarray | None = None, *, device: str | None = None) -> np.ndarray:
    """Subtract `amount` (0..1) of the star layer. With `keep_bright` > 0 the brightest share
    of the stars is kept as it is and only fainter ones are reduced, inside their own
    footprints (see `faint_star_layer`; `mask` is the sky); 0 treats every star alike."""
    if amount <= 0:
        return img
    if keep_bright > 0:
        return np.clip(img - amount * faint_star_layer(img, fwhm, keep_bright, mask)[0],
                       0, None).astype(np.float32)
    return np.clip(img - amount * star_layer(img, fwhm, device=device), 0, None).astype(np.float32)
