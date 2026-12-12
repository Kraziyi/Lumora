from __future__ import annotations

from typing import Protocol

import numpy as np


class MaskModel(Protocol):
    name: str

    def predict(self, img: np.ndarray) -> np.ndarray:
        """Return H x W float32 in [0,1]."""
        ...


def luminance_range(img: np.ndarray, lo: float, hi: float, soft: float = 0.05) -> np.ndarray:
    y = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    a = np.clip((y - lo + soft) / (2 * soft), 0, 1)
    b = np.clip((hi + soft - y) / (2 * soft), 0, 1)
    return (a * b).astype(np.float32)


def sky_heuristic(img: np.ndarray) -> np.ndarray:
    """Very rough sky mask: brighter/bluer upper region. Placeholder until BiRefNet lands."""
    h, w, _ = img.shape
    rows = np.linspace(1, 0, h, dtype=np.float32)[:, None]
    blue = img[..., 2] / np.maximum(img.sum(axis=2), 1e-6)
    return np.clip(rows * 0.7 + blue * 0.9 - 0.3, 0, 1).astype(np.float32)
