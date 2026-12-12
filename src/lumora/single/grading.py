"""AI base grading: propose EditParams for an image.

Phase 1 ships `auto_base` (statistics-based). Phase 3 replaces it with a learned model
trained on the owner's before/after pairs (image-adaptive 3D LUT or parameter regression),
plus genre-specific presets (milky way, blue hour, snow, forest...).
"""

from __future__ import annotations

import numpy as np

from lumora.core.params import ColorParams, EditParams, ToneParams


def auto_base(img: np.ndarray, target_mid: float = 0.18) -> EditParams:
    y = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    med = float(np.median(y))
    ev = float(np.clip(np.log2(target_mid / max(med, 1e-5)), -3, 3))
    hi = float(np.percentile(y * 2**ev, 99.5))
    highlights = float(np.clip(-(hi - 0.95) * 2, -1, 0))
    means = img.reshape(-1, 3).mean(axis=0)
    temp = float(np.clip((means[2] - means[0]) / max(means.mean(), 1e-6), -1, 1)) * 0.5
    return EditParams(tone=ToneParams(exposure_ev=ev, highlights=highlights),
                      color=ColorParams(temperature_shift=temp))


class GradingModel:
    """Interface for learned graders (phase 3). Implementations must be local (MPS/MLX/Core ML)."""

    def predict(self, img: np.ndarray, genre: str | None = None) -> EditParams:
        raise NotImplementedError
