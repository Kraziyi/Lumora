"""Skin colour tools (issue #156): Selective Color, calibration primaries, skin protection.

- `apply_selective_color`: Photoshop-style ink moves per colour family, on display-encoded
  sRGB values (as retouchers know them). Family weights: a primary family (reds, greens,
  blues) weighs max - mid where its channel is the largest; a secondary family (yellows,
  cyans, magentas) weighs mid - min where its complement is the smallest; whites, blacks
  and neutrals by lightness. Only the change is converted back, so out-of-gamut colours keep
  what sRGB cannot hold.
- `calibration_matrix`: rotates/scales each working-space primary around the neutral axis,
  then rescales the primaries so white stays white.
- `protect_skin`: takes a look's change back off the skin.
"""

from __future__ import annotations

import numpy as np

from lumora.core.color import apply_matrix, srgb_to_work, work_to_srgb
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.core.params import CalibrationParams, SelectiveColorParams
from lumora.single.filters import (
    sample_resized,
    smoothstep,
)

# ---- selective colour ----------------------------------------------------------------------


def _family_weights(v: np.ndarray) -> dict[str, np.ndarray]:
    mx, mn = v.max(axis=2), v.min(axis=2)
    md = v.sum(axis=2) - mx - mn
    imax, imin = v.argmax(axis=2), v.argmin(axis=2)
    prim, sec = mx - md, md - mn
    return {
        "reds": np.where(imax == 0, prim, 0), "greens": np.where(imax == 1, prim, 0),
        "blues": np.where(imax == 2, prim, 0), "cyans": np.where(imin == 0, sec, 0),
        "magentas": np.where(imin == 1, sec, 0), "yellows": np.where(imin == 2, sec, 0),
        "whites": np.clip((mn - 0.5) * 2, 0, 1), "blacks": np.clip((0.5 - mx) * 2, 0, 1),
        "neutrals": np.clip(1 - (np.abs(mx - 0.5) + np.abs(mn - 0.5)), 0, 1),
    }


def apply_selective_color(img: np.ndarray, p: SelectiveColorParams) -> np.ndarray:
    if p.is_identity():
        return img
    srgb = work_to_srgb(np.asarray(img, np.float32), gamut_map=False)
    v = linear_to_srgb(np.clip(srgb, 0, 1)).astype(np.float32)
    ink = 1.0 - v
    d_ink = np.zeros_like(v)
    for fam, w in _family_weights(v).items():
        a = getattr(p, fam)
        if a == type(a)():
            continue
        moves = np.array([a.cyan, a.magenta, a.yellow], np.float32) + np.float32(a.black)
        scale = ink if p.mode == "relative" else 1.0
        d_ink += w[..., None].astype(np.float32) * moves * scale
    v2 = np.clip(v - d_ink, 0, 1)
    delta = srgb_to_work(srgb_to_linear(v2) - srgb_to_linear(v))
    return (img + delta).astype(np.float32, copy=False)


# ---- calibration ---------------------------------------------------------------------------

HUE_DEG = 20.0


def _rotate(v: np.ndarray, deg: float) -> np.ndarray:
    k = np.ones(3) / np.sqrt(3)
    t = np.radians(deg)
    return v * np.cos(t) + np.cross(k, v) * np.sin(t) + k * (k @ v) * (1 - np.cos(t))


def calibration_matrix(p: CalibrationParams) -> np.ndarray:
    cols = []
    for i, name in enumerate(("red", "green", "blue")):
        e = np.eye(3)[i]
        n = np.full(3, 1 / 3)
        dev = _rotate(e - n, HUE_DEG * getattr(p, f"{name}_hue"))
        cols.append(n + (1 + 0.5 * getattr(p, f"{name}_saturation")) * dev)
    m = np.stack(cols, axis=1)
    k = np.linalg.solve(m, np.ones(3))  # white stays white
    return (m * k[None, :]).astype(np.float32)


def apply_calibration(img: np.ndarray, p: CalibrationParams) -> np.ndarray:
    if p.is_identity():
        return img
    return apply_matrix(img, calibration_matrix(p))


# ---- skin protection (#136) ---------------------------------------------------------------

def skin_hue_weight(img: np.ndarray) -> np.ndarray:
    """0..1: how skin-like each pixel's colour is (CIELAB hue 25-80 degrees, moderate
    chroma, not dark), for protection when there is no 'skin' mask."""
    from lumora.core.color import rgb_to_lab

    lab = rgb_to_lab(np.asarray(img, np.float32))
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    w = smoothstep(hue, 15.0, 30.0) * (1.0 - smoothstep(hue, 75.0, 90.0))
    w *= smoothstep(chroma, 5.0, 10.0) * (1.0 - smoothstep(chroma, 45.0, 60.0))
    w *= smoothstep(lab[..., 0], 15.0, 25.0)
    return w.astype(np.float32)


def protect_skin(before: np.ndarray, after: np.ndarray,
                 masks: dict[str, np.ndarray] | None, amount: float) -> np.ndarray:
    """Take `amount` of the change from `before` to `after` back off the skin."""
    if amount <= 0:
        return after
    h, w = after.shape[:2]
    if masks and "skin" in masks:
        m = np.clip(sample_resized(np.asarray(masks["skin"], np.float32), h, w), 0, 1)
    else:
        m = skin_hue_weight(before)
    k = (np.float32(amount) * m)[..., None]
    return (after + (before - after) * k).astype(np.float32, copy=False)
