"""Take a slight motion blur out of a subject (issue #120).

    kernel = measure_motion(luminance, mask)        # length, direction, how sure
    out = deblur(img, mask, kernel, amount)

A straight, even movement during the exposure copies every edge at both ends of its path, so
the gradients along the movement repeat with the opposite sign after exactly its length: the
lowest point of their autocorrelation gives length and direction. The picture is then
sharpened back with Richardson-Lucy iterations, held smooth by total variation, on luminance
only, so no colour fringes appear. Only a short blur can be undone; a long one has lost its
detail and is refused.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from lumora.core.color import luminance

MIN_LENGTH = 3.0  # px: shorter is indistinguishable from an ordinary soft lens
MAX_LENGTH = 25.0  # px: nothing is left to recover beyond
MIN_SURE = 0.12  # depth of the dip in the autocorrelation; 0.5 is a perfect one
ITERATIONS = 40
RINGING = (0.015, 0.045)  # overshoot from which the strength falls, and reaches zero
SIDE = 1024  # measured on a central part of the subject of at most this size


@dataclass
class Motion:
    length_px: float
    deg: float  # 0..180, counter-clockwise from the image's x axis
    sure: float  # depth of the dip


def _autocorrelation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    fa = np.fft.rfft2(a, (2 * a.shape[0], 2 * a.shape[1]))
    fb = fa if a is b else np.fft.rfft2(b, (2 * a.shape[0], 2 * a.shape[1]))
    return np.fft.irfft2(fa * np.conj(fb))


def measure_motion(y: np.ndarray, mask: np.ndarray | None = None) -> Motion:
    """Length and direction of an even movement in display luminance `y` inside `mask`."""
    from lumora.cull.measure import motion_blur

    m = np.ones_like(y) if mask is None else mask.astype(np.float32)
    ys, xs = np.nonzero(m > 0.5)
    if ys.size < 400:
        return Motion(0.0, 0.0, 0.0)
    cy, cx, k = int(ys.mean()), int(xs.mean()), SIDE // 2
    at = np.s_[max(ys.min(), cy - k):min(ys.max() + 1, cy + k),
               max(xs.min(), cx - k):min(xs.max() + 1, cx + k)]
    y, m = y[at].astype(np.float32), m[at]
    inside = cv2.GaussianBlur(cv2.erode((m > 0.5).astype(np.float32), np.ones((7, 7))), (0, 0), 3)
    d = y - cv2.GaussianBlur(y, (0, 0), 12.0)
    gx = np.zeros_like(d)
    gy = np.zeros_like(d)
    gx[:, 1:] = np.diff(d, axis=1)
    gy[1:] = np.diff(d, axis=0)
    # strong single edges must not outvote the texture
    top = 3 * float(np.sqrt(np.mean(gx[inside > 0.5] ** 2 + gy[inside > 0.5] ** 2)) + 1e-9)
    gx, gy = np.clip(gx, -top, top) * inside, np.clip(gy, -top, top) * inside
    axx, ayy = _autocorrelation(gx, gx), _autocorrelation(gy, gy)
    axy = _autocorrelation(gx, gy)
    axy = 0.5 * (axy + np.roll(axy[::-1, ::-1], (1, 1), (0, 1)))
    lags = np.arange(2.0, 60.0, 0.5, np.float32)
    lags = lags[lags < min(y.shape) / 2]
    if lags.size < 4:
        return Motion(0.0, 0.0, 0.0)
    pad = 62
    maps = [np.roll(a, (pad, pad), (0, 1))[:2 * pad + 1, :2 * pad + 1].astype(np.float32)
            for a in (axx, ayy, axy)]
    # texture has dips of its own, mostly across the movement: look only along it
    along = motion_blur(y, inside)["deg"]
    best = Motion(0.0, 0.0, 0.0)
    for deg in along + np.arange(-21, 22, 3.0):
        c, s = np.cos(np.radians(deg)), -np.sin(np.radians(deg))
        a = c * c * maps[0] + s * s * maps[1] + 2 * c * s * maps[2]
        line = cv2.remap(a, (pad + lags * c).astype(np.float32)[None],
                         (pad + lags * s).astype(np.float32)[None], cv2.INTER_LINEAR)[0]
        line = line / max(float(a[pad, pad]), 1e-12)
        i = int(np.argmin(line))
        if -line[i] > best.sure:
            best = Motion(float(lags[i]), float(deg) % 180.0, float(-line[i]))
    return best


def motion_kernel(length_px: float, deg: float) -> np.ndarray:
    """An even streak of `length_px`, sampled finely so any length and angle works."""
    n = int(np.ceil(length_px / 2)) + 1
    k = np.zeros((2 * n + 1,) * 2, np.float32)
    c, s = np.cos(np.radians(deg)), -np.sin(np.radians(deg))
    for t in np.linspace(-(length_px - 1) / 2, (length_px - 1) / 2, max(3, int(8 * length_px))):
        x, y = n + t * c, n + t * s
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        k[y0:y0 + 2, x0:x0 + 2] += np.outer((1 - fy, fy), (1 - fx, fx)).astype(np.float32)
    return k / k.sum()


def deblur(img: np.ndarray, mask: np.ndarray, length_px: float, deg: float,
           amount: float = 1.0) -> np.ndarray:
    """`img` (linear RGB) with the movement taken out where `mask` is, `amount` of the way."""
    h, w = img.shape[:2]
    if amount <= 0 or length_px < 1.5:
        return img
    if mask.shape != (h, w):
        mask = cv2.resize(np.asarray(mask, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(mask > 0.01)
    if ys.size == 0:
        return img
    pad = int(3 * length_px) + 8
    at = np.s_[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]
    y = np.maximum(luminance(np.ascontiguousarray(img[at])), 0).astype(np.float32) + 1e-4
    sharp = _richardson_lucy(y, motion_kernel(length_px, deg))
    # what overshoots the surroundings is ringing, not detail
    k = np.ones((2 * int(np.ceil(length_px / 2)) + 3,) * 2, np.uint8)
    lo, hi = cv2.erode(y, k), cv2.dilate(y, k)
    on = mask[at] > 0.5
    if on.any():
        over = np.maximum(sharp - hi, 0) + np.maximum(lo - sharp, 0)
        ringing = float(over[on].mean() / max(float((hi - lo)[on].mean()), 1e-9))
        amount *= float(np.clip((RINGING[1] - ringing) / (RINGING[1] - RINGING[0]), 0, 1))
    room = 0.5 * (hi - lo)
    sharp = np.clip(sharp, np.maximum(lo - room, 0.3 * lo), hi + room)
    gain = 1 + (np.clip(sharp / y, 0.2, 5.0) - 1) * (amount * mask[at])
    out = img.copy()
    out[at] = img[at] * gain[..., None]
    return out.astype(np.float32, copy=False)


def _richardson_lucy(y: np.ndarray, k: np.ndarray, tv: float = 0.002) -> np.ndarray:
    """Richardson-Lucy deconvolution with total variation (Dey et al. 2006)."""
    back = k[::-1, ::-1].copy()

    def conv(a, kern):
        return cv2.filter2D(a, -1, kern, borderType=cv2.BORDER_REFLECT)

    x = y.copy()
    for _ in range(ITERATIONS):
        ratio = y / np.maximum(conv(x, k), 1e-6)
        gy, gx = np.gradient(x)
        n = np.sqrt(gx * gx + gy * gy + 1e-8)
        div = np.gradient(gx / n, axis=1) + np.gradient(gy / n, axis=0)
        x = x * conv(ratio, back) / np.maximum(1 - tv * div, 0.5)
    return x.astype(np.float32)
