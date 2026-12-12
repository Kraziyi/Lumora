"""In-memory image container.

Every pipeline step works on linear-light float32 RGB in the working space (Rec.2020
primaries, D65; see lumora.core.color), values in [0, 1+] (above 1 is allowed for HDR).
`linear_to_srgb` / `srgb_to_linear` below are only the sRGB *transfer curve*, used by steps
that operate in a perceptual encoding; gamut conversion to sRGB happens at export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Frame:
    """One image plus the metadata the pipelines need."""

    data: np.ndarray  # H x W x 3, float32, linear working space
    path: Path | None = None
    exif: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.data.ndim != 3 or self.data.shape[2] != 3:
            raise ValueError(f"expected HxWx3 array, got {self.data.shape}")
        if self.data.dtype != np.float32:
            self.data = self.data.astype(np.float32)

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape[0], self.data.shape[1]

    def luminance(self) -> np.ndarray:
        """Relative luminance, H x W."""
        from lumora.core.color import luminance

        return luminance(self.data)

    @property
    def exposure_seconds(self) -> float | None:
        return self.exif.get("exposure_time")

    @property
    def iso(self) -> float | None:
        return self.exif.get("iso")

    @property
    def aperture(self) -> float | None:
        return self.exif.get("f_number")

    def exposure_value(self) -> float | None:
        """EV100 of the capture, used for bracket detection and holy-grail ramps."""
        t, n, iso = self.exposure_seconds, self.aperture, self.iso
        if not (t and n and iso):
            return None
        return float(np.log2(n * n / t) - np.log2(iso / 100.0))


_LUT_N = 65536
_LUT_MIN_SIZE = 1 << 16  # below this, exact maths is cheaper than table lookups
_tables: dict[str, np.ndarray] = {}


def _table(name: str) -> np.ndarray:
    if name not in _tables:
        u = np.linspace(0, 1, _LUT_N, dtype=np.float64)
        if name == "encode":  # indexed by sqrt(linear): dense near black where it matters
            x = u * u
            t = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
        else:  # "decode", indexed by the encoded value
            t = np.where(u <= 0.04045, u / 12.92, np.power((u + 0.055) / 1.055, 2.4))
        _tables[name] = t.astype(np.float32)
    return _tables[name]


def _lookup(x: np.ndarray, name: str, sqrt_index: bool) -> np.ndarray:
    v = np.clip(x, 0.0, 1.0, dtype=np.float32)
    if sqrt_index:
        np.sqrt(v, out=v)
    v *= np.float32(_LUT_N - 1)
    v += np.float32(0.5)
    return _table(name)[v.astype(np.uint16)]


def _pow(x: np.ndarray, p: float) -> np.ndarray:
    """x ** p for non-negative x; uses OpenCV's multithreaded pow for image-shaped arrays."""
    if x.dtype == np.float32 and 1 <= x.ndim <= 3 and (x.ndim < 3 or x.shape[2] <= 4):
        import cv2

        return cv2.pow(np.ascontiguousarray(x), p)
    return np.power(x, p)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """sRGB transfer curve (encode), clipped to [0, 1]. Large float32 arrays use a table."""
    x = np.asarray(x)
    if x.dtype == np.float32 and x.size >= _LUT_MIN_SIZE:
        return _lookup(x, "encode", sqrt_index=True)
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * _pow(x, 1 / 2.4) - 0.055)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Inverse sRGB transfer curve (decode), clipped to [0, 1]."""
    x = np.asarray(x)
    if x.dtype == np.float32 and x.size >= _LUT_MIN_SIZE:
        return _lookup(x, "decode", sqrt_index=False)
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, _pow((x + 0.055) / 1.055, 2.4))
