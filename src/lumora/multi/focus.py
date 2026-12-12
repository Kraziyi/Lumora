"""Focus stacking.

`stack_laplacian` is a pure-NumPy/OpenCV fallback. For production quality, call the
`focus-stack` CLI (MIT, github.com/PetteriAimonen/focus-stack) or enfuse via
lumora.engines.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.multi.align import align_stack


def stack_laplacian(frames: list[np.ndarray], align: bool = True, blur: int = 5) -> np.ndarray:
    if align:
        frames = align_stack(frames, ref_index=0)
    sharp = []
    for f in frames:
        y = f.mean(axis=2).astype(np.float32)
        lap = np.abs(cv2.Laplacian(y, cv2.CV_32F, ksize=3))
        sharp.append(cv2.GaussianBlur(lap, (0, 0), blur))
    idx = np.argmax(np.stack(sharp), axis=0)
    stack = np.stack(frames)
    h, w = idx.shape
    return stack[idx, np.arange(h)[:, None], np.arange(w)[None, :]].astype(np.float32)
