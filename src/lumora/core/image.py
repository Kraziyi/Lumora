"""In-memory image container.

Every pipeline step works on linear-light float32 RGB in [0, 1+] (values above 1 are
allowed for HDR). Conversion to display gamma happens only at export.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Frame:
    """One image plus the metadata the pipelines need."""

    data: np.ndarray  # H x W x 3, float32, linear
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
        """Rec.709 relative luminance, H x W."""
        r, g, b = self.data[..., 0], self.data[..., 1], self.data[..., 2]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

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


def _pow(x: np.ndarray, p: float) -> np.ndarray:
    """x ** p for non-negative x; uses OpenCV's multithreaded pow for image-shaped arrays."""
    if x.dtype == np.float32 and 1 <= x.ndim <= 3 and (x.ndim < 3 or x.shape[2] <= 4):
        import cv2

        return cv2.pow(np.ascontiguousarray(x), p)
    return np.power(x, p)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * _pow(x, 1 / 2.4) - 0.055)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, _pow((x + 0.055) / 1.055, 2.4))
