"""Star trails (lighten blend) and comet-style fading trails; meteor composites in phase 2."""

from __future__ import annotations

import numpy as np


def lighten(frames: list[np.ndarray]) -> np.ndarray:
    return np.max(np.stack(frames), axis=0).astype(np.float32)


def comet_trails(frames: list[np.ndarray], decay: float = 0.97) -> list[np.ndarray]:
    """Cumulative trails with fade, one output per input frame (for timelapse)."""
    acc = np.zeros_like(frames[0])
    out = []
    for f in frames:
        acc = np.maximum(acc * decay, f)
        out.append(acc.copy())
    return out
