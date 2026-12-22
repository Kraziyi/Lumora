"""Keep a bird's own colours and its white feathers through a grade (issue #121).

`protect_feathers` works inside the 'bird' mask. The colour looks (temperature and tint
nudges, HSL, grading, film, local colour) may turn the hue of a feather by at most
MAX_HUE_DEG and may not tint grey and white ones; white balance, exposure and tone are not
touched. Highlights roll off just below white, so bright feathers keep their detail.
"""

from __future__ import annotations

import numpy as np

from lumora.core.color import lab_to_rgb, rgb_to_lab
from lumora.single.filters import sample_resized

MAX_HUE_DEG = 10.0
GREY = 6.0  # chroma below which a feather has no hue of its own, only a tint to avoid
KNEE = 0.9  # linear; what is brighter is rolled off towards CEILING
CEILING = 0.985


def protect_feathers(before: np.ndarray, after: np.ndarray, masks: dict[str, np.ndarray] | None,
                     amount: float, hue: bool = True) -> np.ndarray:
    """`after` with the hues of `before` (within the limit) and rolled-off highlights where
    the bird is. hue=False (black-and-white) only handles the highlights."""
    if amount <= 0 or not masks or "bird" not in masks:
        return after
    h, w = after.shape[:2]
    m = np.clip(sample_resized(np.asarray(masks["bird"], np.float32), h, w), 0, 1)
    if not m.any():
        return after
    ys, xs = np.nonzero(m > 0)
    at = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    old, new = np.ascontiguousarray(before[at]), np.ascontiguousarray(after[at])
    fixed = _limit_hue(old, new) if hue else new
    fixed = _roll_off(fixed)
    out = after.copy()
    out[at] = new + (fixed - new) * (np.float32(amount) * m[at])[..., None]
    return out


def _limit_hue(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    peak = np.maximum(after.max(axis=2, keepdims=True), 1.0)
    a, b = rgb_to_lab(np.clip(before, 0, 1)), rgb_to_lab(np.clip(after / peak, 0, 1))
    c0, c1 = np.hypot(a[..., 1], a[..., 2]), np.hypot(b[..., 1], b[..., 2])
    h0, h1 = np.arctan2(a[..., 2], a[..., 1]), np.arctan2(b[..., 2], b[..., 1])
    turn = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
    top = np.radians(MAX_HUE_DEG)
    h2 = h0 + np.clip(turn, -top, top)
    # a grey feather's hue is noise: let it keep the new hue, but hardly any more colour
    grey = np.clip(2 - c0 / GREY, 0, 1)
    c2 = np.where(grey > 0, np.minimum(c1, c0 + 1.0 + 40 * (1 - grey)), c1)
    aa = (1 - grey) * c2 * np.cos(h2) + grey * c2 * np.cos(h1)
    bb = (1 - grey) * c2 * np.sin(h2) + grey * c2 * np.sin(h1)
    changed = (np.abs(turn) > top) | (c2 < c1 - 1e-3)
    lab = np.stack([b[..., 0], aa, bb], axis=-1).astype(np.float32)
    fixed = np.maximum(lab_to_rgb(lab), 0) * peak
    return np.where(changed[..., None], fixed, after).astype(np.float32)


def _roll_off(img: np.ndarray) -> np.ndarray:
    top = img.max(axis=2, keepdims=True)
    room = CEILING - KNEE
    soft = KNEE + room * (1 - np.exp(-(np.maximum(top, KNEE) - KNEE) / room))
    return np.where(top > KNEE, img * (soft / np.maximum(top, 1e-6)), img).astype(np.float32)
