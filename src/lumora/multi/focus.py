"""Focus stacking.

`stack_pyramid` (default): affine alignment (handles focus breathing), a per-pixel focus
measure, smoothed winner-take-all weights and Laplacian-pyramid blending, which avoids the
seams and halos of hard per-pixel selection. `stack_laplacian` is the older hard-selection
fallback. For production-heavy stacks the `focus-stack` CLI (MIT,
github.com/PetteriAimonen/focus-stack) can be called through lumora.engines.

Which frames to use and which frame frames the result are decisions (lumora.ai.focus).
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.multi.align import align_affine, align_stack

GAMMA = 2.2  # blend in a perceptual encoding to avoid dark halos


def focus_energy(frames: list[np.ndarray], sigma: float = 2.0) -> np.ndarray:
    """Local sharpness per frame: smoothed squared Laplacian of encoded luminance. N x H x W."""
    out = []
    for f in frames:
        y = np.sqrt(np.clip(luminance(f), 0, None)).astype(np.float32)
        lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3)
        out.append(cv2.GaussianBlur(lap * lap, (0, 0), sigma))
    return np.stack(out)


def focus_map(frames: list[np.ndarray], sigma: float = 2.0) -> np.ndarray:
    """Index of the sharpest frame per pixel (H x W, int)."""
    return np.argmax(focus_energy(frames, sigma), axis=0)


def _pyr_levels(h: int, w: int, levels: int | None) -> int:
    if levels is not None:
        return levels
    return max(1, int(np.log2(max(min(h, w), 2) / 8)))


def _gauss_pyr(img: np.ndarray, n: int) -> list[np.ndarray]:
    pyr = [img]
    for _ in range(n):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _lap_pyr(img: np.ndarray, n: int) -> list[np.ndarray]:
    g = _gauss_pyr(img, n)
    out = []
    for a, b in zip(g, g[1:], strict=False):
        up = cv2.pyrUp(b, dstsize=(a.shape[1], a.shape[0]))
        out.append(a - up)
    out.append(g[-1])
    return out


def blend_pyramid(frames: list[np.ndarray], weights: np.ndarray,
                  levels: int | None = None) -> np.ndarray:
    """Laplacian-pyramid blend of frames (N x H x W x 3) with per-pixel weights (N x H x W,
    summing to 1)."""
    h, w = frames[0].shape[:2]
    n = _pyr_levels(h, w, levels)
    acc: list[np.ndarray] | None = None
    for f, wt in zip(frames, weights, strict=True):
        lp = _lap_pyr(f.astype(np.float32), n)
        gp = _gauss_pyr(wt.astype(np.float32), n)
        terms = [lv * g[..., None] for lv, g in zip(lp, gp, strict=True)]
        acc = terms if acc is None else [a + t for a, t in zip(acc, terms, strict=True)]
    assert acc is not None
    out = acc[-1]
    for lv in reversed(acc[:-1]):
        out = cv2.pyrUp(out, dstsize=(lv.shape[1], lv.shape[0])) + lv
    return out


def stack_pyramid(frames: list[np.ndarray], align: bool = True, ref_index: int = 0,
                  sigma: float = 2.0, smooth: float = 1.5,
                  levels: int | None = None) -> np.ndarray:
    """Focus-stack `frames` (linear float32) onto frames[ref_index]."""
    if align:
        frames, _ = align_affine(frames, ref_index)
    idx = focus_map(frames, sigma)
    weights = np.stack([(idx == i).astype(np.float32) for i in range(len(frames))])
    if smooth > 0:
        weights = np.stack([cv2.GaussianBlur(w, (0, 0), smooth) for w in weights])
    weights /= np.maximum(weights.sum(axis=0, keepdims=True), 1e-6)
    enc = [np.power(np.clip(f, 0, None), 1 / GAMMA).astype(np.float32) for f in frames]
    out = blend_pyramid(enc, weights, levels)
    return np.power(np.clip(out, 0, None), GAMMA).astype(np.float32)


def stack_laplacian(frames: list[np.ndarray], align: bool = True, blur: int = 5) -> np.ndarray:
    """Hard per-pixel selection of the sharpest frame (older fallback; may show seams)."""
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
