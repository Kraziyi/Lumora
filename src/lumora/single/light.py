"""Shape the light that is in the picture (issue #125): sculpt, haze, rays, glow.

- sculpt: large-scale dodge and burn that follows the existing light. The smoothed
  brightness of a place (edge-aware, about 2 % of the diagonal) is compared with that of its
  wider surroundings; what is brighter is lifted, what is darker is lowered, at most 1 stop.
- haze: air between near and far. Distant land takes the colour of the sky at the skyline.
- rays: beams that start at bright openings and run away from the light source, in the
  colour of the opening. No opening on the line from the source, no beam.
- glow: a bloom around bright areas (Orton effect).

All are smooth, so they are measured once on a small copy of the whole picture and
sampled at full size: every tile, the preview and the full picture agree. Sculpt keeps
edges at full size by storing the guided filter's coefficients, not its result.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from lumora.core.color import luminance, relative_shift_matrix
from lumora.core.image import linear_to_srgb
from lumora.core.params import LightParams, LightRays
from lumora.masks.render import rasterize
from lumora.single.filters import (
    _REGION,
    AnalysisDone,
    box,
    gaussian,
    sample_resized,
    smoothstep,
)

FIELD_SIDE = 768
SCULPT_EV = 1.0  # stops at most, either way
SCULPT_NEAR, SCULPT_WIDE = 0.012, 0.09  # of the diagonal
SCULPT_EPS = 0.05  # stops^2: variance below it is smoothed away
WIDE_SIDE = 192
LEVELS = np.arange(-9, 2, dtype=np.float32)  # stops of brightness, one slice each
ALIKE = 1.3  # stops: this different still counts as the same thing
SCULPT_GAIN = 1.6
RAY_GAIN = 5.0
VEIL = 0.35  # share of the even haze between beams that stays
HAZE = 0.7  # share of a beam that has the colour of the air around it
FAINT_DEPTH = 1.5  # how much deeper the colour of the faintest part of a beam is
HAZE_MOST = 0.6  # share of the air's colour in the farthest land at most
HAZE_FALL = 2.0  # how fast air clears towards the camera
GLOW_IN_SHADE = 0.1  # share of the glow that reaches deep shade
ROOM_USED = 0.5  # share of the distance to white sculpt may use up
FLOOR = 2.0 ** -9  # deeper black than this is noise, not shade


def light_fields(p: LightParams) -> set[str]:
    """Names of the whole-image fields this edit needs."""
    out = {"light:near", "light:wide"} if p.sculpt else set()
    out |= {f"light:rays{i}" for i, r in enumerate(p.rays) if r.strength}
    if p.haze:
        out.add("light:air")
    return out | ({"light:glow"} if p.glow else set())


def shrink(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = FIELD_SIDE / max(h, w)
    x = np.maximum(img, 0).astype(np.float32)
    if s >= 1:
        return x
    return cv2.resize(x, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def whole_field(name: str, img: np.ndarray, make, whole: bool = False) -> np.ndarray:
    """The named whole-image field: from the analysis pass, or made from a small
    copy of IMG now (`whole`: MAKE has what it needs already)."""
    reg = _REGION.get()
    if reg is not None and name in reg.fields:
        return reg.fields[name]
    f = make(None if whole else shrink(img)).astype(np.float32)
    if reg is not None and reg.analysis:
        reg.fields[name] = f
        if reg.wanted <= reg.fields.keys():
            raise AnalysisDone
    return f


def _stops(img: np.ndarray) -> np.ndarray:
    return np.log2(np.maximum(luminance(img), FLOOR)).astype(np.float32)


def _guided_coefficients(g: np.ndarray, radius: int, eps: float
                         ) -> tuple[np.ndarray, np.ndarray]:
    m = box(g, radius)
    var = np.maximum(box(g * g, radius) - m * m, 0)
    a = var / (var + eps)
    return box(a, radius), box(m - a * m, radius)


def _near_field(small: np.ndarray) -> np.ndarray:
    y = _stops(small)
    r = max(1, round(SCULPT_NEAR * float(np.hypot(*y.shape))))
    return np.dstack([*_guided_coefficients(y, r, SCULPT_EPS), y])


def _wide_field(near: np.ndarray) -> np.ndarray:
    """Average brightness of the surroundings that belong to the same thing: one slice per
    stop of brightness, in which places of about that brightness count. Land is not compared
    with the sky above it, so no rim appears along the skyline."""
    s = WIDE_SIDE / max(near.shape)
    if s < 1:
        near = cv2.resize(near, (max(1, round(near.shape[1] * s)),
                                 max(1, round(near.shape[0] * s))),
                          interpolation=cv2.INTER_AREA)
    sigma = SCULPT_WIDE * float(np.hypot(*near.shape))
    out = []
    for level in LEVELS:
        w = np.exp(-0.5 * ((near - level) / ALIKE) ** 2) + 1e-4
        out.append(gaussian(w * near, sigma) / gaussian(w, sigma))
    return np.dstack(out)


def _sculpt(img: np.ndarray, amount: float) -> np.ndarray:
    h, w = img.shape[:2]
    f = whole_field("light:near", img, _near_field)
    wide = whole_field("light:wide", img, lambda _: _wide_field(f[..., 0] * f[..., 2] + f[..., 1]),
                       whole=True)
    c = sample_resized(f[..., :2], h, w)
    near = c[..., 0] * _stops(img) + c[..., 1]
    at = np.clip(near - LEVELS[0], 0, len(LEVELS) - 1.001)
    k = at.astype(np.int32)
    around = np.zeros((h, w), np.float32)
    for i in range(len(LEVELS)):
        share = np.where(k == i, 1 - (at - k), 0) + np.where(k == i - 1, at - k, 0)
        if share.any():
            around += share * sample_resized(np.ascontiguousarray(wide[..., i]), h, w)
    ev = SCULPT_EV * amount * np.tanh(SCULPT_GAIN * (near - around))
    # lifting fades out towards white, so nothing new clips
    top = img.max(axis=-1)
    room = 1 - smoothstep(top, 0.5, 1.0)
    # and never takes more than ROOM_USED of the way there: snow keeps its shapes
    most = np.log2(1 + ROOM_USED * np.maximum(1 - top, 0) / np.maximum(top, FLOOR))
    ev = np.where(ev > 0, np.minimum(ev * room, most), ev)
    return img * np.exp2(ev)[..., None]


def _tint(rgb: np.ndarray, warmth: float) -> np.ndarray:
    if not warmth:
        return rgb
    m = np.asarray(relative_shift_matrix(warmth, 0.0), np.float32)
    return np.maximum(rgb @ m.T, 0)


def _bright(small: np.ndarray, threshold: float) -> np.ndarray:
    """The part of the picture brighter than a display brightness, clipped at white."""
    y = linear_to_srgb(np.clip(luminance(small), 0, 1))
    hi = min(1.0, threshold + 0.25)
    return np.minimum(small, 1.0) * smoothstep(y, threshold, hi)[..., None]


def _ray_field(small: np.ndarray, r: LightRays) -> np.ndarray:
    h, w = small.shape[:2]
    diag = float(np.hypot(h, w))
    centre = (r.x * w, r.y * h)
    src = gaussian(_bright(small, r.threshold), 0.002 * diag)
    far = max(np.hypot(cx - centre[0], cy - centre[1])
              for cx in (0, w) for cy in (0, h))
    n_r = int(np.ceil(far)) + 1
    n_a = int(np.clip(2 * np.pi * far, 720, 4096))
    flags = cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS
    # rows are angles, columns distances from the source
    polar = cv2.warpPolar(src, (n_r, n_a), centre, far, flags)
    step = float(np.exp(-1.0 / max(1.0, 0.4 * r.length * diag)))
    acc = np.empty_like(polar)
    run = np.zeros((n_a, 3), np.float32)
    for i in range(n_r):  # light that passed an opening closer to the source
        acc[:, i] = run
        run = run * step + polar[:, i] * (1 - step)
    # what all directions share is haze, not a beam
    arc = n_a // 12
    even = cv2.blur(np.concatenate([acc[-arc:], acc, acc[:arc]]),
                    (1, 2 * arc + 1))[arc:-arc]
    acc = np.maximum(acc - (1 - VEIL) * even, 0)
    if r.aim_deg is not None:
        off = np.abs((np.arange(n_a) * 360.0 / n_a - r.aim_deg + 180) % 360 - 180)
        half = r.spread_deg / 2
        acc *= (1 - smoothstep(off, 0.2 * half, 1.2 * half)).astype(np.float32)[:, None, None]
    # beams widen with distance: soft across the angle, seamless over 360 degrees
    pad = max(4, n_a // 60)
    wrapped = np.concatenate([acc[-pad:], acc, acc[:pad]])
    acc = cv2.GaussianBlur(wrapped, (0, 0), sigmaX=1.0,
                           sigmaY=n_a / 720)[pad:-pad]
    out = cv2.warpPolar(acc, (w, h), centre, far, flags | cv2.WARP_INVERSE_MAP)
    out = np.maximum(out, 0) * (1 - _cover(small, r.threshold))[..., None]
    out = (1 - HAZE) * out + HAZE * luminance(out)[..., None] * _haze(small, 0.05 * diag)
    return _tint(_deepen_faint(out), r.warmth)


def _deepen_faint(light: np.ndarray) -> np.ndarray:
    """The same light with more colour where it is faint. Thin warm light over cool shade adds
    up to grey, which reads as dirt at the edges of a beam; white light stays white."""
    y = np.maximum(luminance(light), 1e-6)[..., None]
    faint = 1 - np.sqrt(np.clip(y / max(float(np.percentile(y, 99.5)), 1e-6), 0, 1))
    colour = np.maximum(light / y, 0.02) ** (1 + FAINT_DEPTH * faint)
    return colour * (y / np.maximum(luminance(colour), 1e-6)[..., None])


def _haze(small: np.ndarray, sigma: float) -> np.ndarray:
    """Colour (luminance 1) of the lit air around each place. An opening is mostly burnt out
    and near white; the beam it throws shows in the haze's own colour."""
    y = np.clip(luminance(small), 0, 1)[..., None]
    lit = gaussian(np.minimum(small, 1.0) * y * (1 - y), sigma) + 1e-6
    return lit / np.maximum(luminance(lit), 1e-6)[..., None]


def _cover(small: np.ndarray, threshold: float) -> np.ndarray:
    """1 where the picture is itself an opening: a beam in front of it cannot be seen."""
    y = linear_to_srgb(np.clip(luminance(small), 0, 1))
    return smoothstep(y, threshold, min(1.0, threshold + 0.25))


def _glow_field(small: np.ndarray, p: LightParams) -> np.ndarray:
    s = p.glow_radius * float(np.hypot(*small.shape[:2]))
    b = _bright(small, p.glow_threshold)
    return _tint(0.65 * gaussian(b, s) + 0.35 * gaussian(b, 2.5 * s), p.glow_warmth)


def _screen(img: np.ndarray, add: np.ndarray) -> np.ndarray:
    """Add light the way a second exposure would, without passing white."""
    return img + np.minimum(add, 1.0) * np.maximum(1.0 - img, 0)


def _air_field(small: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Colour of the air at the horizon: the sky just above the land (1 x 1 x 3)."""
    h, w = small.shape[:2]
    sky = cv2.resize(sky, (w, h), interpolation=cv2.INTER_AREA)
    near_land = sky * gaussian(1 - sky, 0.03 * float(np.hypot(h, w)))
    near_land *= sky > 0.9
    total = float(near_land.sum())
    if total < 1e-3:  # no skyline: no air to take a colour from
        return np.zeros((1, 1, 3), np.float32)
    lit = np.minimum(small, 1.0) * near_land[..., None]
    return (lit.sum(axis=(0, 1)) / total)[None, None]


def _haze_over(img: np.ndarray, amount: float, masks: dict[str, np.ndarray]) -> np.ndarray:
    sky, depth = (rasterize(n, img, masks) for n in ("sky", "depth"))
    air = whole_field("light:air", img, lambda s: _air_field(s, sky))
    if not air.any():
        return img
    t = HAZE_MOST * amount * depth ** HAZE_FALL * (1 - sky)
    return img + t[..., None] * (air - img)


def apply_light(img: np.ndarray, p: LightParams,
                masks: dict[str, np.ndarray] | None = None) -> np.ndarray:
    if p.is_identity():
        return img
    h, w = img.shape[:2]
    base = img
    if p.sculpt:
        img = _sculpt(img, p.sculpt)
    if p.haze:
        try:
            img = _haze_over(img, p.haze, masks or {})
        except KeyError as e:
            warnings.warn(f"haze skipped: {e}", stacklevel=3)
    for i, r in enumerate(p.rays):
        if r.strength:
            f = whole_field(f"light:rays{i}", img, lambda s, r=r: _ray_field(s, r))
            add = RAY_GAIN * r.strength * sample_resized(f, h, w)
            if r.mask is not None:
                try:
                    add = add * rasterize(r.mask, base, masks)[..., None]
                except KeyError as e:
                    warnings.warn(f"light rays skipped: {e}", stacklevel=3)
                    continue
            img = _screen(img, add)
    if p.glow:
        f = whole_field("light:glow", img, lambda s: _glow_field(s, p))
        # shade next to the light keeps its depth and colour: yellow bloom over blue-grey
        # cloud would only make grey-green fog
        y = linear_to_srgb(np.clip(luminance(img), 0, 1))
        keep = GLOW_IN_SHADE + (1 - GLOW_IN_SHADE) * smoothstep(y, 0.12, 0.5)
        img = _screen(img, p.glow * keep[..., None] * sample_resized(f, h, w))
    return img.astype(np.float32, copy=False)
