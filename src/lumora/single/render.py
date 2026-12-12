"""Apply EditParams to a linear image. NumPy + OpenCV only, deterministic and cross-platform.

This is the only place tonal/colour parameters touch pixels. Pipeline order (scene-referred
linear light until the display-space steps):

  1. lens corrections          distortion, lateral CA, lens vignetting
  2. white balance             absolute temperature/tint relative to as-shot
  3. exposure, base look       base look = camera-profile-like curve for RAW files
  4. noise reduction           before anything that amplifies noise
  5. presence                  dehaze, clarity, texture
  6. tone                      contrast, highlights, shadows, whites, blacks
  7. tone curve                point curves in display space
  8. colour                    temperature/tint nudge, saturation, vibrance
  9. HSL, colour grading
 10. local adjustments         parametric or named masks
 11. film look / LUT
 12. sharpening
 13. geometry                  straighten, crop, flip
 14. effects                   post-crop vignette, grain
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from lumora.core.params import EditParams, LocalAdjustment
from lumora.masks.render import rasterize
from lumora.single.base import apply_base
from lumora.single.color import apply_color, apply_grading, apply_hsl, apply_white_balance
from lumora.single.detail import apply_presence, reduce_noise, sharpen
from lumora.single.effects import apply_effects
from lumora.single.filters import gaussian
from lumora.single.lens import apply_geometry, apply_lens, warp_mask_for_lens
from lumora.single.tone import apply_curve, apply_tone

__all__ = ["render", "render_global_color", "apply_tone", "apply_color"]


def _resolve_mask(adj: LocalAdjustment, base: np.ndarray,
                  named: dict[str, np.ndarray] | None) -> np.ndarray | None:
    try:
        m = rasterize(adj.mask, base, named)
    except KeyError as e:
        warnings.warn(f"local adjustment skipped: {e}", stacklevel=3)
        return None
    if adj.feather_px > 0:
        m = gaussian(m, adj.feather_px)
    if adj.invert:
        m = 1.0 - m
    return np.clip(m * adj.amount, 0, 1)


def _apply_local(img: np.ndarray, adj: LocalAdjustment) -> np.ndarray:
    out = apply_presence(img, adj.presence)
    out = apply_tone(out, adj.tone)
    out = apply_curve(out, adj.curve)
    out = apply_color(out, adj.color)
    return apply_hsl(out, adj.hsl)


def render_global_color(img: np.ndarray, params: EditParams,
                        meta: dict[str, Any] | None = None) -> np.ndarray:
    """Only the pointwise colour steps (no spatial filters, masks or geometry).

    Used to bake a look into a 3D LUT.
    """
    out = apply_white_balance(img, params.white_balance, meta)
    out = out * np.float32(2.0 ** params.tone.exposure_ev)
    out = apply_base(out, params.base, meta)
    out = apply_tone(out, params.tone.model_copy(update={"exposure_ev": 0.0}))
    out = apply_curve(out, params.curve)
    out = apply_color(out, params.color)
    out = apply_hsl(out, params.hsl)
    out = apply_grading(out, params.grading)
    if params.film.stock or params.film.lut:
        from lumora.single.film import apply_film

        out = apply_film(out, params.film.model_copy(update={"grain": 0, "halation": 0}))
    return np.maximum(out, 0).astype(np.float32, copy=False)


def render(img: np.ndarray, params: EditParams,
           masks: dict[str, np.ndarray] | None = None,
           meta: dict[str, Any] | None = None, seed: int = 0) -> np.ndarray:
    """Render `params` onto linear float32 `img`.

    masks: named masks (e.g. from AI models) computed on the uncorrected source frame.
    meta:  Frame.exif; supplies the as-shot white balance for RAW files.
    """
    img = np.asarray(img, np.float32)
    p = params
    out = apply_lens(img, p.lens)
    if masks and p.lens != type(p.lens)():
        masks = {k: warp_mask_for_lens(v, p.lens) for k, v in masks.items()}
    out = apply_white_balance(out, p.white_balance, meta)
    out = out * np.float32(2.0 ** p.tone.exposure_ev)
    out = apply_base(out, p.base, meta)
    if p.detail.noise_luminance or p.detail.noise_color:
        out = reduce_noise(out, p.detail.noise_luminance, p.detail.noise_color)
    out = apply_presence(out, p.presence)
    out = apply_tone(out, p.tone.model_copy(update={"exposure_ev": 0.0}))
    out = apply_curve(out, p.curve)
    out = apply_color(out, p.color)
    out = apply_hsl(out, p.hsl)
    out = apply_grading(out, p.grading)

    base = out
    for adj in p.local:
        m = _resolve_mask(adj, base, masks)
        if m is None:
            continue
        local = _apply_local(out, adj)
        out = out + (local - out) * m[..., None]

    if p.film.stock or p.film.lut:
        from lumora.single.film import apply_film

        out = apply_film(out, p.film, seed=seed)
    if p.detail.sharpen_amount:
        out = sharpen(out, p.detail.sharpen_amount, p.detail.sharpen_radius,
                      p.detail.sharpen_masking)
    out = apply_geometry(out, p.geometry)
    out = apply_effects(out, p.effects, seed=seed)
    return np.maximum(out, 0).astype(np.float32, copy=False)
