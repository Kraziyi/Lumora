"""Astro stacking with separate sky and foreground.

Phase-0 reference: github.com/Wang-Zhiping/geminids-2025-processing (MIT).
Sky: register on stars (astroalign), sigma-clipped mean. Foreground: plain mean or median
of unregistered frames. Blend with a sky mask (lumora.masks.sky).
For heavy datasets, delegate to Siril (lumora.engines.siril).
"""

from __future__ import annotations

import numpy as np


def sigma_clip_mean(stack: np.ndarray, kappa: float = 2.5, iters: int = 3) -> np.ndarray:
    """Per-pixel kappa-sigma clipped mean over axis 0. stack: N x H x W x C."""
    data = stack.astype(np.float32)
    mask = np.ones(data.shape, dtype=bool)
    for _ in range(iters):
        cnt = np.maximum(mask.sum(axis=0), 1)
        mean = np.where(mask, data, 0).sum(axis=0) / cnt
        var = np.where(mask, (data - mean) ** 2, 0).sum(axis=0) / cnt
        std = np.sqrt(var)
        new = np.abs(data - mean) <= kappa * std + 1e-12
        if (new == mask).all():
            break
        mask = new
    cnt = np.maximum(mask.sum(axis=0), 1)
    return (np.where(mask, data, 0).sum(axis=0) / cnt).astype(np.float32)


def register_stars(frames: list[np.ndarray], ref_index: int = 0) -> list[np.ndarray]:
    """Register frames on stars with astroalign (`lumora[astro]`)."""
    import astroalign as aa

    ref = frames[ref_index]
    ref_l = ref.mean(axis=2)
    out = []
    for i, f in enumerate(frames):
        if i == ref_index:
            out.append(f)
            continue
        tf, _ = aa.find_transform(f.mean(axis=2), ref_l)
        out.append(np.dstack([aa.apply_transform(tf, f[..., c], ref_l)[0] for c in range(3)]))
    return out


def stack_sky_and_ground(frames: list[np.ndarray], sky_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Return {'sky', 'ground', 'composite'}; sky_mask is H x W in [0,1] (1 = sky)."""
    sky = sigma_clip_mean(np.stack(register_stars(frames)))
    ground = np.median(np.stack(frames), axis=0).astype(np.float32)
    m = sky_mask[..., None]
    return {"sky": sky, "ground": ground, "composite": sky * m + ground * (1 - m)}
