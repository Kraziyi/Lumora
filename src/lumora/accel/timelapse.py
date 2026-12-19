"""Torch timelapse kernels. Motion estimation and temporal smoothing stay on the host."""

from __future__ import annotations

import math

import numpy as np
import torch

from lumora.accel.stack import _median
from lumora.accel.warp import continuous_interpolation


def brightness(frames, mask, backend):
    selected = backend.tensor(mask > 0.5).bool() if mask is not None else None
    medians = []
    for f in frames:
        x = backend.upload(f)
        y = (x[..., 0] + x[..., 1] + x[..., 2]) / 3
        samples = y[selected] if selected is not None else y.flatten()
        medians.append(_median(samples).clone() if samples.numel() else y.new_tensor(float("nan")))
    return torch.stack(medians).cpu().numpy().astype(np.float64)


def _indices(length, delta, target, continuous):
    offset = -float(np.float32(delta))
    if not continuous:
        offset = ((round(offset * 1024) + 16) >> 5) / 32
    base = math.floor(offset)
    # OpenCV's reflected translation rounds each source coordinate to float32.
    coords = torch.arange(length, device=target, dtype=torch.float32)
    fraction = ((coords + offset) - (coords + base)).clamp(0, 1)
    idx = torch.arange(length + 1, device=target) + base
    idx = idx.remainder(2 * length)
    return torch.minimum(idx, 2 * length - 1 - idx), fraction


def shift(img, delta, backend):
    return shift_tensor(img, delta, backend).cpu().numpy()


def shift_tensor(img, delta, backend):
    """Subpixel translations with BORDER_REFLECT, using separable 1-D index arrays."""
    h, w = img.shape[:2]
    continuous = continuous_interpolation()
    ix, fx = _indices(w, delta[0], backend.target, continuous)
    iy, fy = _indices(h, delta[1], backend.target, continuous)
    x = backend.upload(img)
    out = torch.empty_like(x)
    for start in range(0, h, 512):
        rows = iy[start:start + 513]
        v = x.index_select(0, rows)
        wy = fy[start:start + 512, None, None]
        v = v[:-1] * (1 - wy) + v[1:] * wy
        v = v.index_select(1, ix)
        out[start:start + 512] = v[:, :-1] * (1 - fx[:, None]) + v[:, 1:] * fx[:, None]
    return out
