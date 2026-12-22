"""Base look: scene-linear RAW -> pleasing starting point (like a camera profile's curve).

The base look is deliberately neutral about brightness: it does not push exposure.
How bright an image should be is decided per image by `lumora.single.grading.auto_tone`
(or by the user / agent), never by a blanket default. The `standard` look:

1. applies the file's own baseline exposure (DNG BaselineExposure, default 0);
2. adds a gentle toe (slight contrast around middle grey, which stays where it is);
3. rolls highlights off with an exponential shoulder per channel, so values up to and
   beyond sensor clipping stay below 1.0 and keep gradation (per channel, like film, so
   very bright saturated colours desaturate instead of clipping).

The `camera` look, which every RAW with a usable embedded JPEG starts from, applies the
tone curve and colours the camera itself used (lumora.single.camera_look): deep
blacks, contrast and white highlights, instead of a flat picture an edit has to rebuild. The
curve moves the largest and smallest channel and keeps the hue (the middle one follows), so
bright colours run to white and clipped highlights stay white.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lumora.core.color import LUMA
from lumora.core.params import BaseParams

# (scene, picture) lightness of a typical camera JPEG, for files without one inside
GENERAL_CURVE = [(0.0, 0.0), (0.05, 0.025), (0.1, 0.06), (0.2, 0.165), (0.3, 0.30),
                 (0.4, 0.44), (0.5, 0.575), (0.6, 0.695), (0.7, 0.80), (0.8, 0.885),
                 (0.9, 0.95), (1.0, 1.0)]
ROLL_KNEE = 0.5  # raised exposure: linear value from where white is approached softly
TOE_CONTRAST = 0.08  # extra log-contrast around middle grey
SHOULDER_KNEE = 0.6  # linear value where highlight compression starts
MAX_SHIFT = 0.25  # of a channel, encoded: a fit never runs away on colours it did not see
_MID = 0.18
_LUMA = np.asarray(LUMA, np.float32)


def resolve_profile(p: BaseParams, meta: dict[str, Any] | None) -> str:
    if p.profile != "auto":
        return p.profile
    return "standard" if meta and meta.get("raw") else "linear"


def _shoulder(x: np.ndarray, knee: float) -> np.ndarray:
    """Identity below `knee`, then an exponential approach to 1 with continuous slope."""
    span = 1.0 - knee
    over = np.maximum(x - knee, 0)
    return np.where(x <= knee, x, knee + span * (1.0 - np.exp(-over / span)))


def camera_table(p: BaseParams) -> np.ndarray:
    """The curve over sqrt(linear scene value), giving linear picture values."""
    from lumora.single.tone import _linear_domain_table, pchip

    return _linear_domain_table([pchip(p.curve or GENERAL_CURVE)])


def camera_baseline(p: BaseParams, meta: dict[str, Any] | None) -> float:
    """A fitted curve already holds the file's baseline exposure."""
    if p.baseline_exposure_ev is not None:
        return p.baseline_exposure_ev
    return 0.0 if p.curve else float((meta or {}).get("baseline_exposure_ev", 0.0))


def colour_terms(e: np.ndarray) -> np.ndarray:
    """What the camera's colour change (`BaseParams.shift`) is made of, for a picture encoded
    by square root: colour differences, alone, by lightness and by each other. All are 0 for
    grey, so greys never change, and they fade out towards white: what is burnt out, or nearly,
    has no colour of its own to change. H x W x 9."""
    y = e @ _LUMA
    u, v = e[..., 0] - e[..., 1], e[..., 2] - e[..., 1]
    t = np.stack([u, v, u * y, v * y, u * y * y, v * y * y, u * u, u * v, v * v], axis=-1)
    return t * (1 - _ramp(e.min(axis=-1, keepdims=True), 0.8, 0.97))


def _ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _calm_white(x: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """`x`, the scene `raw` in the camera's colours, brought back to `raw` near white.

    A sensor clips green first. In a glow that runs into white the channels then no longer
    say what colour the light had, and a matrix makes mint green of it. No light is greener
    than both red and blue there."""
    near = _ramp(raw.min(axis=-1, keepdims=True), 0.45, 0.85)
    out = x + near * (raw - x)
    g = out[..., 1]
    out[..., 1] = g - near[..., 0] * np.maximum(g - np.maximum(out[..., 0], out[..., 2]), 0)
    return out


def _no_mint(out: np.ndarray) -> np.ndarray:
    """Pale light in the finished look is not greener than both red and blue either: the
    curve can lift a glow to nearly white that `_calm_white` still took for a colour. Strong
    greens (aurora, sunlit leaves) are left alone."""
    r, g, b = (out[..., i] for i in range(3))
    top = np.maximum(r, b)
    pale = 1 - _ramp((g - np.minimum(r, b)) / np.maximum(g, 1e-6), 0.35, 0.6)
    w = _ramp(g, 0.5, 0.75) * pale
    fixed = out.copy()
    fixed[..., 1] = g - w * np.maximum(g - top, 0)
    return fixed


def _camera(img: np.ndarray, p: BaseParams, ev: float, white: float) -> np.ndarray:
    x = np.maximum(img, 0) * np.float32(2.0 ** ev)
    if p.color:
        from lumora.core.color import apply_matrix

        x = _calm_white(np.maximum(apply_matrix(x, np.asarray(p.color)), 0), x)
    else:
        x = _calm_white(x, x)
    top = (white * 2.0 ** ev - ROLL_KNEE) / (1 - ROLL_KNEE)
    if top > 1 + 1e-6:  # raised exposure: up to `white` fits below 1, softly
        s = np.maximum(x - ROLL_KNEE, 0) / (1 - ROLL_KNEE)
        x = np.where(x > ROLL_KNEE, ROLL_KNEE + (1 - ROLL_KNEE) * s * (1 + s / top ** 2)
                     / (1 + s), x).astype(np.float32)
    lo, hi = x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True)
    table = camera_table(p)

    def curve(v):
        v = np.sqrt(np.clip(v, 0, 1, dtype=np.float32)) * np.float32(len(table) - 1)
        return table[(v + np.float32(0.5)).astype(np.uint16)]

    a, b = curve(lo), curve(hi)
    out = a + (x - lo) / np.maximum(hi - lo, 1e-9) * (b - a)
    if p.per_channel:
        out = out + np.float32(p.per_channel) * (curve(x) - out)
    if p.shift:
        e = np.sqrt(np.clip(out, 0, 1))
        d = colour_terms(e) @ np.asarray(p.shift, np.float32)
        out = np.clip(e + np.clip(d, -MAX_SHIFT, MAX_SHIFT), 0, 1) ** 2
    out = _no_mint(out)
    return out.astype(np.float32, copy=False)


def apply_base(img: np.ndarray, p: BaseParams, meta: dict[str, Any] | None = None,
               white: float = 1.0) -> np.ndarray:
    profile = resolve_profile(p, meta)
    if profile == "linear":
        return img
    if profile == "camera":
        return _camera(img, p, camera_baseline(p, meta), white)
    baseline = p.baseline_exposure_ev
    if baseline is None:
        baseline = float((meta or {}).get("baseline_exposure_ev", 0.0))
    out = np.maximum(img, 0) * np.float32(2.0 ** baseline)
    if TOE_CONTRAST:
        # contrast in log space around middle grey, applied as a luminance ratio
        from lumora.core.color import luminance

        y = np.maximum(luminance(out), 1e-6)
        gain = np.power(y / _MID, TOE_CONTRAST).astype(np.float32)
        out = out * gain[..., None]
    return _shoulder(out, SHOULDER_KNEE).astype(np.float32, copy=False)
