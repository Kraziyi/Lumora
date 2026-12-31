"""Film simulation: per-stock tone curve + colour + halation, and film grain.

Stocks are original Lumora looks described by parameters (not copies of vendor LUTs); "rvp"
and "rdp" follow the published character of two slide films, not measured samples.
Third-party Hald CLUTs can be loaded too; check each pack's licence before bundling.

Grain and halation belong to the film, not to the pixels: their size is a share of the whole
photo's long side, so a preview looks like the export seen at that size. A look rendered from
a cut of the photo (a face close-up) has to say so with `photo_scale`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from lumora.core.params import FilmParams

# Two kinds of stock. All: about, matrix (3x3, linear RGB, rows sum to 1 for neutral greys).
#   toe + shoulder: soft curve.
#   gamma (one per channel, above 1 = contrast) + mid (where middle grey 0.18 lands) +
#   colour (extra colourfulness, less on what is colourful already): slide film.
STOCKS: dict[str, dict] = {
    "warm-negative": {"about": "warm colour negative: gentle contrast, lifted blacks, creamy "
                               "highlights; people, everyday light",
                      "matrix": [[1.06, -0.03, -0.03], [-0.02, 1.02, 0.0], [-0.02, -0.06, 1.08]],
                      "toe": 0.03, "shoulder": 0.85},
    "cool-slide": {"about": "clean and slightly cool, a little more colour, black stays black",
                   "matrix": [[1.10, -0.08, -0.02], [-0.04, 1.08, -0.04], [0.0, -0.04, 1.04]],
                   "toe": 0.0, "shoulder": 0.95},
    "mono-classic": {"about": "classic black and white",
                     "matrix": [[0.30, 0.59, 0.11]] * 3, "toe": 0.02, "shoulder": 0.9},
    "faded-matte": {"about": "faded print: matte grey blacks, muted colour",
                    "matrix": [[0.96, 0.03, 0.01], [0.02, 0.96, 0.02], [0.03, 0.05, 0.92]],
                    "toe": 0.07, "shoulder": 0.8},
    "night-blue": {"about": "cool blue shadows for night and blue hour",
                   "matrix": [[0.92, 0.04, 0.04], [0.0, 1.0, 0.0], [-0.02, 0.0, 1.12]],
                   "toe": 0.01, "shoulder": 0.92},
    "rvp": {"about": "slide film in the manner of Fujichrome Velvia 50: strong contrast, deep "
                     "shadows with a trace of magenta, very rich greens, reds and blues; "
                     "landscapes in soft light. Hard on skin and on photos that are contrasty "
                     "already (strength 0.5-0.7)",
            "matrix": [[1.03, -0.03, 0.0], [-0.05, 1.05, 0.0], [0.02, -0.05, 1.03]],
            "gamma": [1.42, 1.48, 1.42], "mid": 0.165, "colour": 0.60},
    "rdp": {"about": "slide film in the manner of Fujichrome Provia 100F: neutral greys, "
                     "moderate contrast, clear and slightly cool, natural colour; people, "
                     "cities, daylight",
            "matrix": [[1.02, -0.02, 0.0], [-0.01, 1.02, -0.01], [0.0, -0.02, 1.02]],
            "gamma": [1.20, 1.18, 1.13], "mid": 0.18, "colour": 0.10},
}

HALATION = 0.0025  # radius of the glow, share of the long side (12 px of 4800)
GRAIN_CELLS = 3600  # grains along the long side: 0.01 mm on a 36 mm frame
_SCALE: ContextVar[float | None] = ContextVar("lumora_photo_scale", default=None)


@contextmanager
def photo_scale(long_side: float) -> Iterator[None]:
    """Inside, what is rendered is a cut of a photo with this long side (at the cut's own
    resolution), so film grain and halation get the size they have in the whole photo."""
    token = _SCALE.set(float(long_side))
    try:
        yield
    finally:
        _SCALE.reset(token)


def photo_side(h: int, w: int) -> float:
    """Long side of the whole photo that the array (h x w) being rendered belongs to."""
    from lumora.single.filters import current_region

    r = current_region(h, w)
    return _SCALE.get() or float(max(r.full_h, r.full_w))


def halation_px(h: int, w: int) -> float:
    return HALATION * photo_side(h, w)


def slide(x, s: dict, y, hi, lo, gamma):
    """Slide film on linear RGB `x` (a NumPy array or a tensor, like all arguments).
    y, hi, lo: luminance, largest and smallest channel of each pixel. Greys stay grey at
    middle grey and white; between, `gamma` per channel leaves the film's own tint."""
    more = 1 + s["colour"] * (1 - ((hi - lo) / (hi + 1e-6)).clip(0, 1))
    x = (y + (x - y) * more).clip(0)
    a = 0.18 ** gamma
    c = a * (1 - s["mid"]) / (s["mid"] - a)

    def curve(v):
        v = v ** gamma
        return (1 + c) * v / (v + c)

    # each layer by itself turns orange light into lemon yellow, one curve for all keeps the
    # hue but looks digital: halfway
    return 0.5 * curve(x) + 0.5 * x * (curve(y) / (y + 1e-6))


def _curve(x: np.ndarray, toe: float, shoulder: float) -> np.ndarray:
    x = np.maximum(x, 0)
    y = x / (x + shoulder * (1 - x).clip(0) + 1e-6) if shoulder < 1 else x
    return np.clip(y + toe * (1 - y), 0, None)


def stock_params(name: str) -> dict:
    if name not in STOCKS:
        raise ValueError(f"unknown film stock {name!r}; available: {sorted(STOCKS)}")
    return STOCKS[name]


def apply_film(img: np.ndarray, p: FilmParams) -> np.ndarray:
    """Apply an optional external LUT, then an optional built-in stock with its halation.
    Grain is a step of its own (`add_grain`): it goes on after sharpening."""
    if p.lut:
        from lumora.single.lut import apply_lut, load_lut

        img = apply_lut(img, load_lut(p.lut), p.lut_strength)
    if not p.stock:
        return img
    s = stock_params(p.stock)
    from lumora.core.color import apply_matrix, luminance

    look = apply_matrix(img, np.asarray(s["matrix"], dtype=np.float32))
    if "gamma" in s:
        look = np.maximum(look, 0)
        look = slide(look, s, luminance(look)[..., None], look.max(axis=2, keepdims=True),
                     look.min(axis=2, keepdims=True), np.asarray(s["gamma"], np.float32))
    else:
        look = _curve(look, s["toe"], s["shoulder"])
    if p.halation > 0:
        from lumora.single.filters import gaussian

        bright = np.clip(look - 0.8, 0, None)
        glow = gaussian(bright, halation_px(*img.shape[:2])) * np.array([1.0, 0.35, 0.15],
                                                                       np.float32)
        look = look + p.halation * glow
    return (img + (look - img) * p.strength).astype(np.float32, copy=False)


def _grain_kernel(cell: float) -> np.ndarray:
    """Blur that makes one-pixel noise as coarse as grains `cell` pixels wide and keeps its
    strength: averaged down, it is as strong as `cell` times weaker one-pixel noise."""
    lo, hi = 0.05, cell
    for _ in range(20):
        sigma = (lo + hi) / 2
        r = int(np.ceil(3 * sigma))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        k /= np.sqrt(np.sum(k ** 2))
        lo, hi = (sigma, hi) if k.sum() < cell else (lo, sigma)
    return k.astype(np.float32)[:, None]


def add_grain(img: np.ndarray, p: FilmParams, seed: int = 0) -> np.ndarray:
    """Film grain on the finished tones. Below GRAIN_CELLS pixels several grains share a
    pixel and average out; above, a grain covers several pixels."""
    if p.grain <= 0:
        return img
    from lumora.single.filters import coord_noise

    h, w = img.shape[:2]
    cell = photo_side(h, w) / GRAIN_CELLS  # pixels per grain
    amount = p.grain * p.strength * 0.04
    if cell > 1.05:
        import cv2

        k = _grain_kernel(cell)
        r = len(k) // 2
        noise = cv2.sepFilter2D(coord_noise(h, w, seed, salt=2, pad=r), -1, k, k)[r:-r, r:-r]
    else:
        noise = coord_noise(h, w, seed, salt=2)
        amount *= min(cell, 1.0)
    y = np.maximum(img, 0).mean(axis=2, keepdims=True)
    return (img + np.float32(amount) * noise[..., None] * np.sqrt(y)).astype(np.float32,
                                                                           copy=False)
