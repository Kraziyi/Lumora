"""Film simulation: per-stock tone curve + colour + halation, and film grain.

Stocks are original Lumora looks described by parameters (not copies of vendor LUTs); "rvp" is
fitted to chart colours the maker published, not to a roll.
Third-party Hald CLUTs can be loaded too; check each pack's licence before bundling.

Grain and halation belong to the film, not to the pixels: their size is a share of the whole
photo's long side, so a preview looks like the export seen at that size. A look rendered from
a cut of the photo (a face close-up) has to say so with `photo_scale`.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from pydantic import Field, model_validator

from lumora.core.library import Entry, Library
from lumora.core.params import FilmParams

if TYPE_CHECKING:
    from lumora.single.lut import LUT3D


class Stock(Entry):
    """A film look: a colour matrix on linear RGB, then a soft curve (toe, shoulder); or, with
    `curve`, slide film by its maker's published curve and colour chart."""

    matrix: list[tuple[float, float, float]] | None = Field(None, min_length=3, max_length=3)
    toe: float = Field(0.0, ge=0, le=0.5)
    shoulder: float = Field(1.0, ge=0.1, le=1)
    curve: str | None = Field(None, description=(
        "Film whose published curve sets the contrast (lumora/filmdata/curves.json)"))
    hues: list[tuple[float, float, float]] = Field([], description=(
        "With `curve`: Lab hue in degrees, colourfulness there (1 = as the curve leaves it), "
        "turn of the hue in degrees"))

    @model_validator(mode="after")
    def _one_way(self) -> Stock:
        if (self.matrix is None) == (self.curve is None):
            raise ValueError("give matrix, or curve")
        if self.curve is None and self.hues:
            raise ValueError("hues need curve")
        if self.curve is not None:
            from lumora.filmdata.colour import makers_curve

            if {"toe", "shoulder"} & self.model_fields_set:
                raise ValueError("toe and shoulder go with matrix")
            if makers_curve(self.curve) is None:
                raise ValueError(f"no published curve for {self.curve!r}")
        return self


STOCKS = Library("film_stock", Stock, "film stock")

HALATION = 0.0025  # radius of the glow, share of the long side (12 px of 4800)
SOFT = 0.00036  # blur of film and scanner at softness 1, share of the long side (13 um)

FRAME_UM = 36000.0  # long side of a 35 mm frame
# Every film has grain of its own. Per layer (R, G, B): power = noise at low frequencies
# (density^2 um^2), cloud = radius of the dye clouds (um); layers = how far R-G, G-B and R-B go
# together. "measured": from 16-bit scans of real negatives at 3.6 um per pixel, sky areas,
# dust left out. Numbers only, from the BlueNeg data set, "Copyrighted by Tien-Tsin Wong"
# (docs/licenses.md). "estimated": no such scan at hand, derived as `source` says.
GRAINS: dict[str, dict] = {
    "gold-400": {"about": "Kodak Gold 400 (today UltraMax 400): the clear grain of a fast "
                          "everyday negative", "basis": "measured",
                 "source": "one scan of a 1999 negative",
                 "power": (0.119, 0.116, 0.105), "cloud": (6.0, 6.0, 9.0),
                 "layers": (0.50, 0.68, 0.38)},
    "gold-100": {"about": "Kodak Gold 100: finer, strongest in the red layer",
                 "basis": "measured", "source": "one scan of a 1996 negative",
                 "power": (0.072, 0.032, 0.013), "cloud": (5.0, 5.2, 7.6),
                 "layers": (0.45, 0.52, 0.04)},
    "nph-400": {"about": "Fujicolor NPH 400 of the 1990s, forerunner of Pro 400H: "
                         "portrait negative, green layer strongest",
                "basis": "measured", "source": "one scan of a 1996 negative",
                "power": (0.072, 0.108, 0.051), "cloud": (5.5, 5.1, 5.9),
                "layers": (0.52, 0.70, 0.73)},
    "ektar-100": {"about": "Kodak Ektar 100: very fine, a thin layer seen only at full size",
                  "basis": "estimated",
                  "source": "gold-400 made 0.45 times as strong: Kodak's print grain index is "
                            "46 for UltraMax 400 at 4.4x, 38 / 66 for Ektar at 8.8x / 17.8x "
                            "(data sheets E-7023, E-4046); clouds as in gold-100",
                  "power": (0.024, 0.023, 0.021), "cloud": (5.0, 5.0, 7.5),
                  "layers": (0.50, 0.68, 0.38)},
}
# Change of light per change of density in lab scans, by display level (0..1): belongs to the
# scanner, so it is the same for every film
SCAN_LEVEL = (0.0, 0.10, 0.18, 0.29, 0.45, 0.59, 0.73, 0.83, 0.92, 1.0)
SCAN_GAIN = (7.0, 7.0, 6.2, 6.0, 4.4, 3.1, 2.0, 1.3, 0.7, 0.2)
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


@lru_cache(maxsize=8)
def _table(curve: str, hues: tuple[tuple[float, float, float], ...]) -> LUT3D:
    from lumora.filmdata.colour import chart_numbers, look_table

    table: LUT3D = look_table(chart_numbers(curve, hues))
    return table


def stock_table(s: Stock) -> LUT3D | None:
    """The look as a 3D table, when the stock is given by a published curve."""
    return _table(s.curve, tuple(s.hues)) if s.curve else None


def _curve(x: np.ndarray, toe: float, shoulder: float) -> np.ndarray:
    x = np.maximum(x, 0)
    y = x / (x + shoulder * (1 - x).clip(0) + 1e-6) if shoulder < 1 else x
    return np.clip(y + toe * (1 - y), 0, None)


def apply_film(img: np.ndarray, p: FilmParams) -> np.ndarray:
    """Apply an optional external LUT, the look of a film version, then an optional built-in
    stock with its halation. Grain is a step of its own (`add_grain`), after sharpening."""
    if p.lut:
        from lumora.single.lut import apply_lut, load_lut

        img = apply_lut(img, load_lut(p.lut), p.lut_strength)
    if p.look_film:
        from lumora.filmdata.library import look
        from lumora.single.lut import apply_lut

        img = apply_lut(img, look(p.look_film, p.look_cast), p.strength)
    if not p.stock:
        return img
    s = STOCKS.find(p.stock)
    from lumora.core.color import apply_matrix

    table = stock_table(s)
    if table is not None:
        from lumora.single.lut import apply_lut

        look = apply_lut(img, table, 1.0)
    else:
        look = apply_matrix(img, np.asarray(s.matrix, dtype=np.float32))
        look = _curve(look, s.toe, s.shoulder)
    if p.halation > 0:
        from lumora.single.filters import gaussian

        bright = np.clip(look - 0.8, 0, None)
        glow = gaussian(bright, halation_px(*img.shape[:2])) * np.array([1.0, 0.35, 0.15],
                                                                       np.float32)
        look = look + p.halation * glow
    return (img + (look - img) * p.strength).astype(np.float32, copy=False)


def soften(img: np.ndarray, p: FilmParams) -> np.ndarray:
    """Take off the hard digital edge: film and its scanner blur a little."""
    sigma = p.softness * SOFT * photo_side(*img.shape[:2])
    if sigma < 0.15:
        return img
    import cv2

    return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def _unit_kernel(sigma: float) -> np.ndarray:
    """Gaussian that turns white noise into unit-variance noise."""
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return (k / np.sqrt(np.sum(k ** 2))).astype(np.float32)


def grain_params(name: str) -> dict:
    """`name`: one of GRAINS, or a film or version of the library (`lumora.filmdata.library`)."""
    if name in GRAINS:
        return GRAINS[name]
    from lumora.filmdata import library

    try:
        return library.grain(name)
    except ValueError as e:
        raise ValueError(f"unknown film grain {name!r}: {e}; built in: {sorted(GRAINS)}") from e


def grain_density(h: int, w: int, seed: int, film: str = "gold-400", mono: bool = False
                  ) -> np.ndarray:
    """Density noise of the three film layers (h x w x 3) as a scan of the whole photo at
    this size shows it: a small picture averages the dye clouds, a large one resolves them."""
    import cv2

    from lumora.single.filters import coord_noise

    g = grain_params(film)
    um = FRAME_UM / photo_side(h, w)  # film under one pixel
    pixel = um / np.sqrt(12)  # blur by the pixel's own area
    sizes = [np.hypot(c, pixel) for c in g["cloud"]]
    r = int(np.ceil(3 * max(sizes) / um))
    white = np.stack([coord_noise(h, w, seed, salt=2 + i, pad=r)
                      for i in range(1 if mono else 3)], axis=2)
    if mono:
        white = np.repeat(white, 3, axis=2)
    else:
        rg, gb, rb = g["layers"]
        mix = np.linalg.cholesky([[1, rg, rb], [rg, 1, gb], [rb, gb, 1]])
        white = white @ mix.T.astype(np.float32)
    out = np.empty((h, w, 3), np.float32)
    for i in range(3):
        j = 1 if mono else i  # the green layer carries most of the lightness
        k = _unit_kernel(sizes[j] / um)
        n = cv2.sepFilter2D(white[..., i], -1, k, k, borderType=cv2.BORDER_REFLECT_101)
        out[..., i] = n[r:r + h, r:r + w] * np.float32(
            np.sqrt(g["power"][j] / (4 * np.pi)) / sizes[j])
    return out


def display_change(level: np.ndarray | float) -> np.ndarray:
    """Change of a grey's display value (0..1) per change of density, by its display level."""
    from lumora.core.image import linear_to_srgb, srgb_to_linear

    x = np.linspace(0.02, 0.98, 97)
    lin = np.asarray(srgb_to_linear(x), np.float64)
    slope = np.gradient(np.asarray(linear_to_srgb(lin), np.float64), lin)
    return np.interp(level, x, lin * np.log(10) * np.interp(x, SCAN_LEVEL, SCAN_GAIN) * slope)


def add_grain(img: np.ndarray, p: FilmParams, seed: int = 0) -> np.ndarray:
    """Film grain on the finished tones: noise in the density of the negative, turned into
    light with the contrast a scan has at that brightness (strong in the lower mid tones,
    hardly any in white)."""
    if p.grain <= 0:
        return img
    from lumora.core.color import SRGB_TO_WORK, apply_matrix, luminance, work_to_srgb
    from lumora.core.image import linear_to_srgb, srgb_to_linear

    matrix = STOCKS.find(p.stock).matrix if p.stock else None
    mono = matrix is not None and np.ptp(np.asarray(matrix), axis=0).max() == 0
    noise = np.float32(p.grain) * grain_density(*img.shape[:2], seed, p.grain_film, mono)
    tone = grain_params(p.grain_film).get("tone")
    if tone:  # a library version: as strong in the display values as its own scans show it
        light = np.maximum(work_to_srgb(img), 0)
        shown = linear_to_srgb(np.minimum(light, 1))
        level = shown.mean(2, keepdims=True)
        at, amount = zip(*tone, strict=True)
        d = noise * (display_change(level) * np.interp(level, at, amount)).astype(np.float32)
        scan = srgb_to_linear(np.clip(shown + d, 0, 1)) - np.minimum(light, 1)
    else:
        level = linear_to_srgb(np.clip(luminance(img), 0, 1))
        gain = np.interp(level, SCAN_LEVEL, SCAN_GAIN).astype(np.float32)
        change = np.float32(np.log(10)) * gain[..., None] * noise
        # the layers were measured in a scanner's colours: in the wide working space the same
        # noise would come out far too colourful
        scan = np.maximum(work_to_srgb(img), 0) * np.maximum(change, -1)
    return (img + apply_matrix(scan, SRGB_TO_WORK)).astype(np.float32, copy=False)
