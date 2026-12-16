"""Per-pixel frame combination on a PyTorch device (CUDA, Apple MPS, ROCm, XPU or CPU).

The GPU counterpart of `lumora.multi.astro_stack._combine_block`: same methods, same
inputs (an N x rows x ... float32 block), float32 output. It matches the CPU path within a
tested tolerance, not bit for bit:

- `mean` and `median` differ only by float32 summation order.
- `sigma_clip` keeps its statistics in float32 (consumer GPUs run float64 at 1/32 to 1/64
  speed; Apple GPUs have none), so a sample that lies exactly on the kappa * sigma
  boundary can be kept on one path and rejected on the other.

torch is optional (`lumora[ml]`); nothing here is imported unless a device is requested.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def resolve_device(device: str | None) -> str:
    """'auto' -> the best available torch device ('cuda', 'mps' or 'cpu'); None -> 'cpu'
    meaning the NumPy path. Explicit names are returned unchanged."""
    if device is None:
        return "cpu"
    if device == "auto":
        from lumora.accel.device import torch_device

        return torch_device()
    return device


def _median(x: Any) -> Any:
    """NumPy's median along dim 0: the mean of the two middle values for even N."""
    import torch

    n = x.shape[0]
    s = torch.sort(x, dim=0).values
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) * 0.5


def _sigma_clip(x: Any, kappa: float, iters: int = 3) -> Any:
    import torch

    mask = torch.ones_like(x, dtype=torch.bool)
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    for _ in range(iters):
        cnt = mask.sum(0).clamp_(min=1).to(x.dtype)
        mean = torch.where(mask, x, zero).sum(0) / cnt
        diff = x - mean
        var = torch.where(mask, diff * diff, zero).sum(0) / cnt
        new = diff.abs_() <= kappa * var.sqrt_() + 1e-12
        if torch.equal(new, mask):
            break
        mask = new
    cnt = mask.sum(0).clamp_(min=1).to(x.dtype)
    return torch.where(mask, x, zero).sum(0) / cnt


def combine_block(block: np.ndarray, method: str, kappa: float, device: str) -> np.ndarray:
    """Combine an N x rows x ... float16/float32 block on `device` in float32; returns a
    float32 NumPy array."""
    import torch

    # float16 blocks (compact sequences) are copied as float16 and widened on the device
    x = torch.from_numpy(np.ascontiguousarray(block))
    if block.dtype not in (np.float16, np.float32):
        x = x.float()
    if device != "cpu":
        x = x.pin_memory().to(device, non_blocking=True) if device == "cuda" else x.to(device)
    x = x.float()
    with torch.no_grad():
        if method == "sigma_clip":
            out = _sigma_clip(x, kappa)
        elif method == "median":
            out = _median(x)
        elif method == "mean":
            out = x.mean(0)
        else:
            raise ValueError(f"unknown stacking method {method!r}")
    return out.to("cpu").numpy().astype(np.float32, copy=False)
