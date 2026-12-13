"""Film simulation: per-stock tone curve + color matrix + grain + halation.

Stocks are original Lumora looks described by parameters (not copies of vendor LUTs).
Third-party Hald CLUTs can be loaded too; check each pack's licence before bundling.
"""

from __future__ import annotations

import numpy as np

from lumora.core.params import FilmParams

STOCKS: dict[str, dict] = {
    # id: {matrix (3x3, linear RGB), toe, shoulder}
    "warm-negative": {"matrix": [[1.06, -0.03, -0.03], [-0.02, 1.02, 0.0], [-0.02, -0.06, 1.08]],
                      "toe": 0.03, "shoulder": 0.85},
    "cool-slide": {"matrix": [[1.10, -0.08, -0.02], [-0.04, 1.08, -0.04], [0.0, -0.04, 1.04]],
                   "toe": 0.0, "shoulder": 0.95},
    "mono-classic": {"matrix": [[0.30, 0.59, 0.11]] * 3, "toe": 0.02, "shoulder": 0.9},
    "faded-matte": {"matrix": [[0.96, 0.03, 0.01], [0.02, 0.96, 0.02], [0.03, 0.05, 0.92]],
                    "toe": 0.07, "shoulder": 0.8},
    "night-blue": {"matrix": [[0.92, 0.04, 0.04], [0.0, 1.0, 0.0], [-0.02, 0.0, 1.12]],
                   "toe": 0.01, "shoulder": 0.92},
}


def _curve(x: np.ndarray, toe: float, shoulder: float) -> np.ndarray:
    x = np.maximum(x, 0)
    y = x / (x + shoulder * (1 - x).clip(0) + 1e-6) if shoulder < 1 else x
    return np.clip(y + toe * (1 - y), 0, None)


def apply_film(img: np.ndarray, p: FilmParams, seed: int = 0) -> np.ndarray:
    """Apply an optional external LUT, then an optional built-in stock."""
    if p.lut:
        from lumora.single.lut import apply_lut, load_lut

        img = apply_lut(img, load_lut(p.lut), p.lut_strength)
    if not p.stock:
        return img
    if p.stock not in STOCKS:
        raise ValueError(f"unknown film stock {p.stock!r}; available: {sorted(STOCKS)}")
    s = STOCKS[p.stock]
    from lumora.core.color import apply_matrix

    look = apply_matrix(img, np.asarray(s["matrix"], dtype=np.float32))
    look = _curve(look, s["toe"], s["shoulder"])
    if p.halation > 0:
        from lumora.single.filters import gaussian

        bright = np.clip(look - 0.8, 0, None)
        glow = gaussian(bright, 12) * np.array([1.0, 0.35, 0.15], np.float32)
        look = look + p.halation * glow
    if p.grain > 0:
        from lumora.single.filters import coord_noise

        y = look.mean(axis=2, keepdims=True)
        noise = coord_noise(*y.shape[:2], seed, salt=2)[..., None]
        look = look + p.grain * 0.04 * noise * np.sqrt(y)
    return (img + (look - img) * p.strength).astype(np.float32, copy=False)
