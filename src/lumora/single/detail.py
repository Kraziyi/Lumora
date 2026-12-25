"""Spatial adjustments: texture, clarity, dehaze, sharpening, noise reduction.

Radii for texture/clarity/dehaze scale with the image diagonal so a preview and the full
resolution render look the same. Sharpening and noise reduction work at pixel scale.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.core.params import DetailParams, PresenceParams
from lumora.single.filters import (
    _REGION,
    gaussian,
    guided_filter,
    image_scale,
    sample_resized,
    smoothstep,
)

_LOG_MID = float(np.log2(0.18))


def _channel_max(img: np.ndarray) -> np.ndarray:
    return np.maximum(np.maximum(img[..., 0], img[..., 1]), img[..., 2])[..., None]


def _channel_min(img: np.ndarray) -> np.ndarray:
    return np.minimum(np.minimum(img[..., 0], img[..., 1]), img[..., 2])


def _apply_log_luma_delta(img: np.ndarray, delta: np.ndarray) -> np.ndarray:
    gain = np.exp2(delta.astype(np.float32, copy=False))[..., None]
    return (img * gain).astype(np.float32, copy=False)


TEXTURE_EDGE = 0.04  # log2 squared: steps well above 0.2 stops are edges, not texture


def texture_radius(diag: float) -> int:
    return max(2, int(0.01 * diag))


def apply_presence(img: np.ndarray, p: PresenceParams, key: str = "global") -> np.ndarray:
    """KEY names this use of dehaze in a tiled render (its global field is kept per key)."""
    out = img
    if p.dehaze:
        out = dehaze(out, p.dehaze, key)
    if p.clarity or p.texture:
        diag = image_scale(out)
        ly = np.log2(np.maximum(luminance(out), 1e-6)).astype(np.float32, copy=False)
        delta = np.zeros_like(ly)
        if p.clarity:
            r = max(2, int(0.015 * diag))
            base = guided_filter(ly, ly, r, eps=0.15)
            mid = np.exp(-((ly - _LOG_MID) ** 2) / (2 * 3.0**2))
            delta += p.clarity * 0.8 * (ly - base) * mid
        if p.texture:
            # edge-aware, so that a dark hut on white sand gets no bright rim: a blur would
            # spread the hut's edge, many times stronger than any texture, over the sand
            base = guided_filter(ly, ly, texture_radius(diag), eps=TEXTURE_EDGE)
            delta += p.texture * 1.2 * gaussian(ly - base, max(0.7, 0.0015 * diag))
        out = _apply_log_luma_delta(out, delta)
    return out


def dehaze_field(disp: np.ndarray, amount: float) -> tuple[np.ndarray, np.ndarray | None]:
    """Airlight and transmission (at <= ~1 MP) of a display-encoded image."""
    h, w = disp.shape[:2]
    k = max(1, int(np.sqrt(h * w / 1.0e6)))
    small = cv2.resize(disp, (w // k, h // k), interpolation=cv2.INTER_AREA) if k > 1 else disp
    diag = float(np.hypot(*small.shape[:2]))
    patch = max(3, int(0.01 * diag)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark = cv2.erode(_channel_min(small), kernel)
    n = max(1, dark.size // 1000)
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    airlight = np.maximum(small.reshape(-1, 3)[idx].mean(axis=0), 0.05).astype(np.float32)
    if amount <= 0:
        return airlight, None
    norm_dark = cv2.erode(_channel_min(small / airlight), kernel)
    t = 1.0 - 0.95 * amount * norm_dark
    gray = small @ np.full(3, 1 / 3, np.float32)
    return airlight, guided_filter(gray, t, radius=4 * patch, eps=1e-3).astype(np.float32)


def dehaze(img: np.ndarray, amount: float, key: str = "global") -> np.ndarray:
    """Dark-channel-prior dehaze (He et al. 2009) with guided-filter transmission.

    Negative amounts blend towards the estimated airlight, adding haze. Airlight and
    transmission are smooth, whole-image quantities: in a tiled render they come from the
    region's fields (computed once on a downscaled copy) and are sampled per tile.
    """
    excess = np.maximum(img - 1.0, 0)
    disp = linear_to_srgb(img).astype(np.float32, copy=False)
    reg = _REGION.get()
    field = reg.fields.get(f"dehaze:{key}") if reg is not None else None
    if field is None:
        field = dehaze_field(disp, amount)
        if reg is not None and reg.analysis:
            reg.fields[f"dehaze:{key}"] = field
            if reg.wanted <= reg.fields.keys():
                from lumora.single.filters import AnalysisDone

                raise AnalysisDone
    airlight, t = field
    if t is not None:
        t = np.clip(sample_resized(t, *disp.shape[:2]), 0.1, 1.0)[..., None]
        out = (disp - airlight) / t + airlight
    else:
        out = disp + (-amount) * 0.6 * (airlight - disp)
    return (srgb_to_linear(np.clip(out, 0, 1)) + excess).astype(np.float32, copy=False)


HALO_LIMIT = 0.07  # local sharpening never draws a visible rim (#120)


def apply_detail(img: np.ndarray, p: DetailParams) -> np.ndarray:
    out = img
    if p.noise_luminance or p.noise_color:
        out = reduce_noise(out, p.noise_luminance, p.noise_color)
    if p.sharpen_amount:
        out = sharpen(out, p.sharpen_amount, p.sharpen_radius, p.sharpen_masking, HALO_LIMIT)
    return out


def _to_display(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    peak = np.maximum(_channel_max(img), 1.0)
    return linear_to_srgb(img / peak).astype(np.float32, copy=False), peak


def _self_guided(x: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter of each channel by itself, all channels at once.

    Coefficients are computed at half resolution when the image is large enough and
    upsampled (fast guided filter), then applied to the full-resolution input.
    """
    from lumora.single.filters import box

    h, w = x.shape[:2]
    s = 2 if min(h, w) >= 64 and r >= 2 else 1
    lo = cv2.resize(x, (w // s, h // s), interpolation=cv2.INTER_AREA) if s > 1 else x
    rr = max(1, r // s)
    mean = box(lo, rr)
    var = box(lo * lo, rr) - mean * mean
    a = var / (var + eps)
    b = mean - a * mean
    a, b = box(a, rr), box(b, rr)
    if s > 1:
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return a * x + b


def reduce_noise(img: np.ndarray, luma: float, chroma: float) -> np.ndarray:
    """Edge-aware luminance smoothing plus chroma blur, in display space. Skipped in the
    analysis pass of a tiled render (it does not move the smooth whole-image fields)."""
    reg = _REGION.get()
    if reg is not None and reg.analysis:
        return img
    disp, peak = _to_display(img)
    yd = luminance(disp)
    col = disp - yd[..., None]
    if luma > 0:
        r = 1 + int(round(3 * luma))
        eps = (0.004 + 0.03 * luma) ** 2
        yd = yd + (guided_filter(yd, yd, r, eps) - yd) * min(1.0, 0.5 + luma)
    if chroma > 0:
        # Self-guided per channel: colour edges (between differently coloured regions of
        # similar brightness) have far more variance than chroma noise, so they survive.
        # Fast guided filter (He & Sun 2015): coefficients at half resolution, applied to
        # the full-resolution chroma, so colour edges stay sharp.
        r = 2 + int(round(6 * chroma))
        eps = (0.01 + 0.04 * chroma) ** 2
        for _ in range(2):
            col = _self_guided(col, r, eps)
    out = srgb_to_linear(np.clip(yd[..., None] + col, 0, 1))
    return (out * peak).astype(np.float32, copy=False)


def sharpen(img: np.ndarray, amount: float, radius: float = 1.0,
            masking: float = 0.0, halo_limit: float | None = None) -> np.ndarray:
    """Unsharp mask on display luminance; `masking` restricts it to edges. halo_limit: how
    far an edge may overshoot its surroundings, as a share of the edge's own height."""
    y = np.maximum(luminance(img), 1e-6)
    yd = linear_to_srgb(np.minimum(y, 1.0)).astype(np.float32, copy=False)
    detail = yd - gaussian(yd, radius)
    if masking > 0:
        smooth = gaussian(yd, 1.0)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        lo = 0.2 * masking
        detail = detail * smoothstep(np.hypot(gx, gy), lo * 0.5, lo + 1e-3)
    new = yd + amount * detail
    if halo_limit is not None:
        k = np.ones((2 * int(np.ceil(1.5 * radius)) + 1,) * 2, np.uint8)
        lo, hi = cv2.erode(yd, k), cv2.dilate(yd, k)
        room = halo_limit * (hi - lo)
        new = np.clip(new, lo - room, hi + room)
    ny = srgb_to_linear(np.clip(new, 0, 1))
    ratio = np.where(y < 1.0, ny / y, 1.0)
    return (img * ratio[..., None]).astype(np.float32, copy=False)
