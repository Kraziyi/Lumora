"""Deterministic synthetic test images. Pure NumPy, seeded, identical on every platform.

Use these for TDD property tests and as golden-test inputs. Never depend on real photos in
unit tests (they are not committed).
"""

from __future__ import annotations

import numpy as np


def gradient_sky_scene(h: int = 96, w: int = 128, seed: int = 0) -> np.ndarray:
    """Blue gradient sky over textured warm ground, horizon at mid height."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    sky = np.dstack([0.2 * (1 - y), 0.3 * (1 - y), 0.6 * (1 - y)]) * np.ones((1, w, 1))
    tex = rng.uniform(0.05, 0.4, (h, w, 1)).astype(np.float32)
    ground = np.repeat(tex, 3, axis=2) * np.array([0.8, 0.7, 0.5], np.float32)
    m = (y > 0.5).astype(np.float32)[..., None]
    return (sky * (1 - m) + ground * m).astype(np.float32)


def gray_ramp(h: int = 16, w: int = 256, stops: float = 12.0) -> np.ndarray:
    """Horizontal ramp from -stops/2 to +stops/2 EV around middle grey (0.18)."""
    ev = np.linspace(-stops / 2, stops / 2, w, dtype=np.float32)
    row = 0.18 * np.power(2.0, ev)
    return np.repeat(np.repeat(row[None, :, None], h, axis=0), 3, axis=2).astype(np.float32)


def color_checker(patch: int = 8) -> np.ndarray:
    """4x6 grid of fixed linear colours (approximate ColorChecker-like values)."""
    colors = np.array([
        [0.18, 0.08, 0.05], [0.57, 0.32, 0.23], [0.11, 0.19, 0.33], [0.10, 0.15, 0.05],
        [0.25, 0.22, 0.43], [0.14, 0.51, 0.42], [0.69, 0.20, 0.03], [0.06, 0.10, 0.39],
        [0.55, 0.09, 0.12], [0.10, 0.04, 0.14], [0.35, 0.50, 0.04], [0.77, 0.36, 0.02],
        [0.02, 0.05, 0.28], [0.05, 0.29, 0.07], [0.45, 0.03, 0.04], [0.85, 0.57, 0.01],
        [0.51, 0.08, 0.30], [0.00, 0.23, 0.38], [0.89, 0.89, 0.89], [0.58, 0.58, 0.58],
        [0.36, 0.36, 0.36], [0.19, 0.19, 0.19], [0.09, 0.09, 0.09], [0.03, 0.03, 0.03],
    ], np.float32).reshape(4, 6, 3)
    return np.repeat(np.repeat(colors, patch, axis=0), patch, axis=1)


def star_field(h: int = 128, w: int = 128, n: int = 60, fwhm: float = 2.5,
               sky: float = 0.02, seed: int = 0) -> np.ndarray:
    """Gaussian stars on a flat background with mild noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w), sky, np.float32)
    sigma = fwhm / 2.355
    for _ in range(n):
        cy, cx = rng.uniform(4, h - 4), rng.uniform(4, w - 4)
        amp = rng.uniform(0.05, 0.9)
        img += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
    img += rng.normal(0, 0.002, img.shape).astype(np.float32)
    return np.repeat(np.clip(img, 0, None)[..., None], 3, axis=2).astype(np.float32)
