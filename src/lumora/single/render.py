"""Apply EditParams to a linear image. Pure NumPy so results are deterministic and testable.

This is the only place tonal/color parameters touch pixels.
"""

from __future__ import annotations

import numpy as np

from lumora.core.params import ColorParams, EditParams, ToneParams


def _smooth(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def apply_tone(img: np.ndarray, p: ToneParams) -> np.ndarray:
    out = img * (2.0 ** p.exposure_ev)
    y = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    y = np.maximum(y, 1e-6)
    ly = np.log2(y / 0.18)  # stops from middle grey
    ly = ly * (1.0 + 0.5 * p.contrast)
    ly += p.shadows * 1.5 * (1 - _smooth(ly, -6, 0)) * _smooth(ly, -12, -6)
    ly += p.highlights * 1.0 * _smooth(ly, 0, 2.5)
    ly += p.whites * 0.5 * _smooth(ly, 1.5, 2.5)
    ly += p.blacks * 0.5 * (1 - _smooth(ly, -8, -5))
    ny = 0.18 * np.power(2.0, ly)
    return out * (ny / y)[..., None]


def apply_color(img: np.ndarray, p: ColorParams) -> np.ndarray:
    out = img.copy()
    out[..., 0] *= 1.0 + 0.25 * p.temperature_shift
    out[..., 2] *= 1.0 - 0.25 * p.temperature_shift
    out[..., 1] *= 1.0 - 0.15 * p.tint_shift
    y = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
    chroma = out - y
    sat = np.abs(chroma).max(axis=2, keepdims=True) / np.maximum(y, 1e-6)
    vib = p.vibrance * (1 - np.clip(sat, 0, 1))
    return y + chroma * (1.0 + p.saturation + vib)


def render(img: np.ndarray, params: EditParams,
           masks: dict[str, np.ndarray] | None = None) -> np.ndarray:
    out = apply_color(apply_tone(img, params.tone), params.color)
    for adj in params.local:
        if not masks or adj.mask not in masks:
            continue
        m = masks[adj.mask]
        m = (1 - m) if adj.invert else m
        local = apply_color(apply_tone(out, adj.tone), adj.color)
        out = out + (local - out) * m[..., None]
    if params.film.stock:
        from lumora.single.film import apply_film

        out = apply_film(out, params.film)
    return np.maximum(out, 0).astype(np.float32)
