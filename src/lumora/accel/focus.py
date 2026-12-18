"""Streaming Laplacian focus blend. Keep the discrete focus winner on CPU."""

import numpy as np

from lumora.accel.pyramid import _down, _expand
from lumora.accel.stack import torch_name


def stack(frames, weights, levels, gamma, device):
    import torch

    dev = torch_name(device)
    acc = []
    for frame, weight in zip(frames, weights, strict=True):
        rgb = torch.as_tensor(np.ascontiguousarray(frame), dtype=torch.float32, device=dev)
        rgb = rgb.clamp_min(0).pow(1 / gamma)
        w = torch.as_tensor(weight, device=dev)
        for level in range(levels + 1):
            if level < levels:
                small = _down(_down(rgb, 1), 0)
                band = rgb - _expand(small, rgb)
                rgb = small
            else:
                band = rgb
            term = band * w[..., None]
            if level == len(acc):
                acc.append(term)
            else:
                acc[level] += term
            if level < levels:
                w = _down(_down(w, 1), 0)

    out = acc.pop()
    while acc:
        parent = acc.pop()
        out = _expand(out, parent) + parent
    return out.clamp_min_(0).pow_(gamma).cpu().numpy()


def affine(frame, matrix, shape, device):
    """Tile inverse affine warps with OpenCV's reflected borders."""
    import torch

    from lumora.accel.remap import continuous, sample

    dev = torch_name(device)
    h, w = shape
    x = torch.as_tensor(np.ascontiguousarray(frame), device=dev)
    dtype = torch.float32 if dev == "mps" else torch.float64
    cols = torch.arange(w, dtype=dtype, device=dev)
    linear = continuous()
    out = np.empty((h, w, 3), np.float32)

    def coord(row, abc):
        a, b, c = map(float, abc)
        if linear:
            # OpenCV forms the row offset in float32 before adding the x term.
            return (a * cols + (b * row.float() + c).to(dtype)).float()
        left = (a * cols * 1024).round()
        base = ((b * row + c) * 1024).round()
        return ((left + base + 16) / 32).floor().float() / 32

    for start in range(0, h, 256):
        end = min(start + 256, h)
        y = torch.arange(start, end, device=dev, dtype=dtype)[:, None]
        out[start:end] = sample(x, coord(y, matrix[0]), coord(y, matrix[1]), True).cpu().numpy()
    return out
