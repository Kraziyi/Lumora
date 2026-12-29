"""Per-pixel frame combination on a PyTorch device (CUDA, Apple MPS, ROCm, XPU or CPU).

The GPU counterpart of `lumora.multi.astro_stack._combine_block`: same methods, same
inputs (an N x rows x ... float32 block), float32 output. It matches the CPU path within a
tested tolerance, not bit for bit:

- `mean` and `median` differ only by float32 summation order.
- `sigma_clip` keeps its statistics in float32 (consumer GPUs run float64 at 1/32 to 1/64
  speed; Apple GPUs have none), so a sample that lies exactly on the kappa * sigma
  boundary can be kept on one path and rejected on the other.

`warp_rows` and `downscale_area` move the sky stack's alignment to the device too: frames
(float16 or float32) are copied as they are and widened there, then warped with bilinear
sampling and reflected borders like `cv2.warpAffine(..., BORDER_REFLECT)`. OpenCV rounds
sample positions to 1/32 px, the device does not, so the two differ by a small fraction of
the local gradient.

Device names are torch's ('cuda', 'mps', ...), plus 'torch-cpu': the torch code on the
CPU, for parity checks without a GPU.

torch is optional (`lumora[ml]`); nothing here is imported unless a device is requested.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def resolve_device(device: str | None) -> str:
    """The device to stack on: see `lumora.accel.device.compute_device` (None -> the
    LUMORA_DEVICE / "auto" default)."""
    from lumora.accel import device as dv

    return dv.compute_device(device)


def torch_name(device: str) -> str:
    return "cpu" if device == "torch-cpu" else device


def strip_mb(device: str) -> float:
    """How much of the frames to hold on `device` at once. Apple GPUs work in the computer's
    own memory, so what a strip needs there is missing for the frames themselves."""
    return 64.0 if device == "mps" else 256.0


def release(device: str) -> None:
    """Give memory that torch keeps for later back to the computer. Only Apple GPUs need it:
    there a kept buffer of one 100 MP frame takes 1.2 GB from everything else."""
    if device == "mps":
        import torch

        torch.mps.empty_cache()


def to_device(a: np.ndarray, device: str) -> Any:
    """NumPy array -> float32 tensor on `device`, copied in its own dtype (float16 stays
    float16 on the way) and widened there."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(a))
    if a.dtype not in (np.float16, np.float32):
        x = x.float()
    dev = torch_name(device)
    if dev != "cpu":
        x = x.pin_memory().to(dev, non_blocking=True) if dev == "cuda" else x.to(dev)
    return x.float()


def warp_rows(src: np.ndarray, warp: np.ndarray, out_h: int, out_w: int,
              device: str) -> Any:
    """`cv2.warpAffine(src, warp, (out_w, out_h), INTER_LINEAR | WARP_INVERSE_MAP,
    BORDER_REFLECT)` on `device`: an out_h x out_w x C float32 tensor. `warp` maps output
    pixel coordinates to `src` coordinates."""
    import torch
    import torch.nn.functional as F

    x = to_device(src, device)
    if x.ndim == 2:
        x = x[..., None]
    hs, ws = x.shape[:2]
    dev = x.device
    ys = torch.arange(out_h, device=dev, dtype=torch.float32)[:, None]
    xs = torch.arange(out_w, device=dev, dtype=torch.float32)[None, :]
    m = [float(v) for v in np.asarray(warp, np.float64).ravel()]
    sx = m[0] * xs + m[1] * ys + m[2]
    sy = m[3] * xs + m[4] * ys + m[5]
    # align_corners=False reflects about -0.5 and size - 0.5: OpenCV's BORDER_REFLECT
    grid = torch.stack(((2 * sx + 1) / ws - 1, (2 * sy + 1) / hs - 1), dim=-1)[None]
    with torch.no_grad():
        out = F.grid_sample(x.permute(2, 0, 1)[None], grid, mode="bilinear",
                            padding_mode="reflection", align_corners=False)
    out = out[0].permute(1, 2, 0)
    return out if src.ndim == 3 else out[..., 0]


def remap_rows(src: np.ndarray, mx: np.ndarray, my: np.ndarray, inside: np.ndarray,
               other: Any, device: str) -> Any:
    """`cv2.remap(src, mx, my, INTER_LINEAR)` on `device` where `inside`, else `other` (a
    tensor of the output's shape): the wide-angle warp of `lumora.multi.skywarp`."""
    import torch
    import torch.nn.functional as F

    x = to_device(src, device)
    hs, ws = x.shape[:2]
    # align_corners=True: -1 and 1 are the centres of the first and last pixel
    grid = torch.stack((to_device(mx, device) * (2 / max(ws - 1, 1)) - 1,
                        to_device(my, device) * (2 / max(hs - 1, 1)) - 1), dim=-1)[None]
    with torch.no_grad():
        out = F.grid_sample(x.permute(2, 0, 1)[None], grid, mode="bilinear",
                            padding_mode="border", align_corners=True)[0].permute(1, 2, 0)
        return torch.where(to_device(inside.astype(np.float32), device)[..., None] > 0.5,
                           out, other)


def downscale_area(img: np.ndarray, size: tuple[int, int], device: str) -> np.ndarray:
    """Area downscale to size = (width, height) on `device` (like cv2.INTER_AREA); returns
    a float32 NumPy array. Saves converting a float16 frame on the CPU."""
    import torch
    import torch.nn.functional as F

    x = to_device(img, device)
    chw = x.permute(2, 0, 1)[None] if x.ndim == 3 else x[None, None]
    with torch.no_grad():
        out = F.interpolate(chw, size=(size[1], size[0]), mode="area")[0]
    out = out.permute(1, 2, 0) if x.ndim == 3 else out[0]
    return out.to("cpu").numpy().astype(np.float32, copy=False)


def _sorted_median(x: Any) -> Any:
    """One CUDA sort gives both middle values with no second selection pass."""
    values = x.sort().values
    i = x.numel() // 2
    return values[i].clone() if x.numel() % 2 else (values[i - 1] + values[i]) / 2


def _flat_median(x: Any) -> Any:
    import torch

    if x.is_cuda:
        try:
            return _sorted_median(x)
        except torch.cuda.OutOfMemoryError:
            # Sorting allocates an index array. Keep selection for low-memory cards.
            pass
    n = x.numel()
    hi = torch.kthvalue(x, n // 2 + 1).values
    return hi if n % 2 else (torch.kthvalue(x, n // 2).values + hi) / 2


def median_exact(a: np.ndarray, device: str) -> float:
    """Median of a float32 array, averaging the middle pair as NumPy does."""
    import torch

    with torch.no_grad():
        return float(_flat_median(to_device(a.ravel(), device)))


def mad_sigma(a: np.ndarray, device: str) -> float:
    """1.4826 x median(|a - median(a)|) on the selected device."""
    import torch

    x = to_device(a.ravel(), device)
    with torch.no_grad():
        m = _flat_median(x)
        return 1.4826 * float(_flat_median((x - m).abs_()))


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


def combine_block(block: Any, method: str, kappa: float, device: str) -> np.ndarray:
    """Combine an N x rows x ... block (float16/float32 NumPy array, or a tensor already on
    the device) in float32; returns a float32 NumPy array."""
    import torch

    x = to_device(block, device) if isinstance(block, np.ndarray) else block.float()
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
