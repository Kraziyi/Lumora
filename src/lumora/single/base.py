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
HUES = 12  # directions of BaseParams.shift_seen
SEEN_FADE = (0.05, 0.2)  # beyond the strongest colour seen: from here to there `shift` ends
CALM_RADIUS = 0.004  # of the image diagonal
CALM_FIELD = "base:calm"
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


def hue_strength(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(strength, hue) of colours encoded by square root: the distance from grey as a share of
    the brightest channel, and the direction, 0..HUES. Dark and bright of one paint agree."""
    m = np.maximum(e.max(axis=-1), 1e-3)
    u, v = (e[..., 0] - e[..., 1]) / m, (e[..., 2] - e[..., 1]) / m
    x, y = u - 0.5 * v, 0.87 * v
    return np.hypot(x, y), np.arctan2(y, x) * (HUES / (2 * np.pi)) % HUES


def _seen(e: np.ndarray, seen: list[float]) -> np.ndarray:
    """1 for colours like those `shift` was fitted on, 0 for others (H x W x 1). For a hue or a
    strength it never saw, the fitted formula is a guess: it turned a red crane olive."""
    strength, hue = hue_strength(e)
    table = np.asarray([*seen, seen[0], seen[0]], np.float32)
    i = hue.astype(np.int32)
    most = table[i] + (hue - i) * (table[i + 1] - table[i])
    return (1 - _ramp(strength - most, *SEEN_FADE))[..., None]


def calm_field(small: np.ndarray, calm: float) -> np.ndarray:
    """How to smooth fine colour, from a small copy of the whole scene-linear picture: H x W x 3
    of (k, red, blue), so that colour c becomes k c + (red, blue).

    A guided filter whose guide is the colour itself: differences well above `calm` are
    things of another colour and stay (k near 1), smaller ones are grain (k near 0)."""
    from lumora.single.filters import box

    r = max(1, round(CALM_RADIUS * float(np.hypot(*small.shape[:2]))))
    c = _colour_of(small)[1]
    mean = box(c, r)
    var = np.maximum(box((c * c).sum(axis=-1), r) - (mean * mean).sum(axis=-1), 0)
    k = (var / (var + np.float32(calm * calm)))[..., None]
    return box(np.concatenate([k, (1 - k) * mean], axis=-1), r).astype(np.float32)


def _colour_of(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lightness, and red and blue as shares of it (0, 0 for grey)."""
    x = np.maximum(x, 0)
    y = np.maximum(x @ _LUMA, 1e-6)[..., None]
    return y, x[..., ::2] / y - 1


def _calm_colour(x: np.ndarray, calm: float) -> np.ndarray:
    from lumora.single.filters import sample_resized
    from lumora.single.light import whole_field

    f = whole_field(CALM_FIELD, x, lambda small: calm_field(small, calm))
    f = sample_resized(f, *x.shape[:2])
    y, c = _colour_of(x)
    return with_colour(y, f[..., :1] * c + f[..., 1:])


def with_colour(y: np.ndarray, c: np.ndarray) -> np.ndarray:
    r, b = y * (1 + c[..., :1]), y * (1 + c[..., 1:])
    g = (y - _LUMA[0] * r - _LUMA[2] * b) / _LUMA[1]
    return np.maximum(np.concatenate([r, g, b], axis=-1), 0).astype(np.float32, copy=False)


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
    if p.calm:
        x = _calm_colour(x, p.calm)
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
        if p.shift_seen:
            d = d * _seen(e, p.shift_seen)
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
