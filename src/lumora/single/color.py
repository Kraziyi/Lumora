"""Global colour: white balance, saturation/vibrance, HSL, colour grading."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from lumora.core.color import (
    apply_matrix,
    luminance,
    relative_shift_matrix,
    white_balance_matrix,
)
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.core.params import (
    HSL_BANDS,
    ColorGradingParams,
    ColorParams,
    HSLBand,
    HSLParams,
    WhiteBalanceParams,
)
from lumora.single.filters import smoothstep
from lumora.single.gamut import CEILING, KNEE, scale_chroma, soft_knee

DEFAULT_AS_SHOT = (5500.0, 0.0)
HSL_CENTERS = {"red": 0.0, "orange": 30.0, "yellow": 60.0, "green": 120.0, "aqua": 180.0,
               "blue": 240.0, "purple": 270.0, "magenta": 300.0}


def _channel_max(img: np.ndarray) -> np.ndarray:
    return np.maximum(np.maximum(img[..., 0], img[..., 1]), img[..., 2])[..., None]


def as_shot_white(meta: dict[str, Any] | None) -> tuple[float, float]:
    """As-shot (temperature K, tint) recorded by the RAW decoder, or a daylight default."""
    if meta and meta.get("as_shot_temperature_k"):
        return float(meta["as_shot_temperature_k"]), float(meta.get("as_shot_tint", 0.0))
    return DEFAULT_AS_SHOT


def apply_white_balance(img: np.ndarray, p: WhiteBalanceParams,
                        meta: dict[str, Any] | None = None) -> np.ndarray:
    if p.temperature_k is None:
        return img
    m = white_balance_matrix(as_shot_white(meta), (p.temperature_k, p.tint))
    return apply_matrix(img, m)


def apply_color(img: np.ndarray, p: ColorParams) -> np.ndarray:
    """Relative temperature/tint nudge, then saturation and vibrance around luminance, with
    soft gamut compression instead of clipping (lumora.single.gamut)."""
    out = img
    if p.temperature_shift or p.tint_shift:
        out = apply_matrix(out, relative_shift_matrix(p.temperature_shift, p.tint_shift))
    if not (p.saturation or p.vibrance):
        return out
    y = luminance(out)[..., None]
    chroma = out - y
    sat = _channel_max(np.abs(chroma)) / np.maximum(y, 1e-6)
    vib = p.vibrance * (1 - np.clip(sat, 0, 1))
    # chroma scale at constant luminance, rolled off softly near the gamut edge (#63)
    return scale_chroma(y, chroma, 1.0 + p.saturation + vib)


_HUE_BINS = 3600


def _band_weights(hue: np.ndarray, only: set[str] | None = None) -> dict[str, np.ndarray]:
    """Smooth partition of unity over the eight hue bands (hue in degrees)."""
    names = list(HSL_BANDS)
    centers = [HSL_CENTERS[n] for n in names]
    weights = {}
    for i, n in enumerate(names):
        if only is not None and n not in only:
            continue
        prev_c = centers[i - 1] - (360.0 if i == 0 else 0.0)
        next_c = centers[(i + 1) % len(names)] + (360.0 if i == len(names) - 1 else 0.0)
        c = centers[i]
        # distance from c, wrapped into [-180, 180)
        d = (hue - c + 180.0) % 360.0 - 180.0
        rising = smoothstep(d, prev_c - c, 0.0)
        falling = 1.0 - smoothstep(d, 0.0, next_c - c)
        weights[n] = np.where(d < 0, rising, falling).astype(np.float32, copy=False)
    return weights


def hue_tables(p: HSLParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Band weights depend on hue only: tabulate the summed adjustments at 0.1 degree steps.
    grid = np.arange(_HUE_BINS, dtype=np.float32) * np.float32(360.0 / _HUE_BINS)
    active = {b for b in HSL_BANDS if getattr(p, b) != HSLBand()}
    w = _band_weights(grid, active)
    zero = np.zeros_like(grid)
    t_hue = sum((w[b] * np.float32(getattr(p, b).hue * 30.0) for b in active), zero)
    t_sat = sum((w[b] * np.float32(getattr(p, b).saturation) for b in active), zero)
    t_lum = sum((w[b] * np.float32(getattr(p, b).luminance) for b in active), zero)
    return t_hue, t_sat, t_lum


def apply_hsl(img: np.ndarray, p: HSLParams) -> np.ndarray:
    if p.is_identity():
        return img
    peak = np.maximum(_channel_max(img), 1.0)  # keep HDR headroom
    disp = linear_to_srgb(img / peak).astype(np.float32, copy=False)
    hsv = cv2.cvtColor(disp, cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    t_hue, t_sat, t_lum = hue_tables(p)
    idx = (h * np.float32(_HUE_BINS / 360.0)).astype(np.int32) % _HUE_BINS
    if np.any(t_hue):
        hsv[..., 0] = (h + t_hue[idx]) % 360.0
    # more saturation rolls off softly towards 1 instead of clipping (#63)
    s_new = np.maximum(s * (1.0 + t_sat[idx]), 0)
    top = np.maximum(np.float32(CEILING), s)
    knee = np.minimum(np.maximum(np.float32(KNEE), s), top - 1e-3)
    hsv[..., 1] = np.where(s_new > s, np.maximum(soft_knee(s_new, knee, top), s),
                           np.minimum(s_new, 1.0))
    rgb = srgb_to_linear(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)).astype(np.float32, copy=False)
    if np.any(t_lum):
        rgb *= np.exp2(t_lum[idx] * s)[..., None]
    return (rgb * peak).astype(np.float32, copy=False)


def _hue_tint(hue_deg: float) -> np.ndarray:
    """Linear RGB of a fully saturated hue, normalised to luminance 1."""
    hsv = np.array([[[hue_deg, 1.0, 1.0]]], np.float32)
    rgb = srgb_to_linear(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))[0, 0]
    return (rgb / max(float(luminance(rgb[None, None])[0, 0]), 1e-6)).astype(np.float32, copy=False)


def apply_grading(img: np.ndarray, p: ColorGradingParams) -> np.ndarray:
    if p == ColorGradingParams():
        return img
    disp_y = linear_to_srgb(luminance(img))
    pivot = float(np.clip(0.5 - 0.3 * p.balance, 0.1, 0.9))
    ws = 1.0 - smoothstep(disp_y, 0.0, pivot)
    wh = smoothstep(disp_y, pivot, 1.0)
    wm = 1.0 - ws - wh
    out = img
    for wheel, w in ((p.shadows, ws), (p.midtones, wm), (p.highlights, wh)):
        w = w[..., None].astype(np.float32, copy=False)
        if wheel.saturation:
            tint = _hue_tint(wheel.hue_deg)
            out = out * (1.0 + w * wheel.saturation * 0.5 * (tint - 1.0))
        if wheel.luminance:
            out = out * np.power(2.0, w * wheel.luminance * 0.5)
    return out.astype(np.float32, copy=False)
