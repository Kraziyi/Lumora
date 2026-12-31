"""Shared image filters (OpenCV-backed, float32) and the render region.

`Region` tells the steps of a tiled render where the pixels they get sit in the whole
image: radii that scale with the image use the whole image's diagonal, gradients and
vignettes use whole-image coordinates, and smooth global quantities (dehaze airlight and
transmission) come from `fields`, computed once on a downscaled copy. Without a region a
step treats its input as the whole image, as before.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class Region:
    full_h: int
    full_w: int
    y0: int = 0
    x0: int = 0
    fields: dict[str, Any] = field(default_factory=dict)
    analysis: bool = False  # True: compute global fields from this image and keep them
    wanted: frozenset[str] = frozenset()  # analysis: the fields to compute, then stop
    # Reference sampling rectangle for accelerated subtiles (top, bottom, left, right).
    sampling: tuple[int, int, int, int] | None = None
    white: float = 1.0  # luminance of the whitest thing in the picture at this step


class AnalysisDone(Exception):  # noqa: N818 - control flow, not an error
    """Raised in an analysis pass once every wanted field is known."""


_REGION: ContextVar[Region | None] = ContextVar("lumora_region", default=None)


@contextmanager
def region(r: Region | None) -> Iterator[Region | None]:
    token = _REGION.set(r)
    try:
        yield r
    finally:
        _REGION.reset(token)


def current_region(h: int, w: int) -> Region:
    """The active region, or the whole image (h x w) when no tiled render is running."""
    r = _REGION.get()
    return r if r is not None else Region(h, w)


def pixel_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """x, y pixel coordinates (float32) of an h x w array in whole-image coordinates."""
    r = current_region(h, w)
    yy, xx = np.mgrid[r.y0:r.y0 + h, r.x0:r.x0 + w].astype(np.float32, copy=False)
    return xx, yy


def sample_resized(small: np.ndarray, h: int, w: int) -> np.ndarray:
    """The h x w part (at the active region) of SMALL bilinearly resized to the whole image.

    Evaluated per pixel in whole-image coordinates (pixel centres, edge clamped, like
    cv2.resize), so tiles agree with each other wherever they are cut.
    """
    r = current_region(h, w)
    sh, sw = small.shape[:2]
    if (sh, sw) == (r.full_h, r.full_w):
        return small[r.y0:r.y0 + h, r.x0:r.x0 + w]
    sx, sy = sw / r.full_w, sh / r.full_h
    m = np.array([[sx, 0, (r.x0 + 0.5) * sx - 0.5], [0, sy, (r.y0 + 0.5) * sy - 0.5]])
    return cv2.warpAffine(np.ascontiguousarray(small, np.float32), m, (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def coord_noise(h: int, w: int, seed: int, salt: int = 0, pad: int = 0) -> np.ndarray:
    """Standard normal noise that is a function of whole-image pixel coordinates and SEED,
    so every tile draws the same grain for the same pixel. PAD: that many more pixels on
    each side, also beyond the image."""
    r = current_region(h, w)
    yy, xx = np.mgrid[r.y0 - pad:r.y0 + h + pad, r.x0 - pad:r.x0 + w + pad].astype(
        np.uint32, copy=False)

    def mix(v: np.ndarray) -> np.ndarray:  # murmur3 finaliser
        v ^= v >> np.uint32(16)
        v *= np.uint32(0x85EBCA6B)
        v ^= v >> np.uint32(13)
        v *= np.uint32(0xC2B2AE35)
        v ^= v >> np.uint32(16)
        return v

    with np.errstate(over="ignore"):
        k = np.uint32((seed * 0x27D4EB2F + salt * 0x165667B1 + 0x9E3779B9) & 0xFFFFFFFF)
        h1 = mix(xx * np.uint32(0x9E3779B1) ^ mix(yy + k))
        h2 = mix(h1 ^ np.uint32(0x68E31DA4))
    u1 = (h1 >> np.uint32(8)).astype(np.float32) * np.float32(1 / 16777216) + np.float32(
        0.5 / 16777216)
    u2 = (h2 >> np.uint32(8)).astype(np.float32) * np.float32(1 / 16777216)
    return (np.sqrt(-2 * np.log(u1)) * np.cos(np.float32(2 * np.pi) * u2)).astype(np.float32)


def gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur. Large sigmas blur a downscaled copy (visually identical, far faster)."""
    if sigma <= 0:
        return x
    x = x.astype(np.float32, copy=False)
    factor = int(sigma // 4)
    h, w = x.shape[:2]
    if factor >= 2 and min(h, w) // factor >= 8:
        small = cv2.resize(x, (max(1, w // factor), max(1, h // factor)),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), float(sigma) / factor,
                                 borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(x, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT)


def box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Edge-preserving smoothing of `src` guided by single-channel `guide` (He et al.)."""
    radius = max(1, int(radius))
    g = guide.astype(np.float32, copy=False)
    s = src.astype(np.float32, copy=False)
    mean_g = box(g, radius)
    mean_s = box(s, radius)
    cov = box(g * s, radius) - mean_g * mean_s
    var = box(g * g, radius) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_s - a * mean_g
    return box(a, radius) * g + box(b, radius)


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def image_scale(img: np.ndarray) -> float:
    """Length of the (whole) image diagonal; spatial radii are expressed as fractions of it."""
    r = current_region(*img.shape[:2])
    return float(np.hypot(r.full_h, r.full_w))
