"""Streaming Laplacian focus blend. Keep the discrete focus winner on CPU."""

import numpy as np

from lumora.accel.stack import torch_name


def _down(x, axis):
    import torch

    x = x.transpose(0, axis)
    n = len(x)
    if n == 1:
        return x.transpose(0, axis)
    # OpenCV BORDER_REFLECT_101, including two-pixel pyramid levels.
    pos = torch.arange(-2, n + 2, device=x.device) % (2 * n - 2)
    padded = x.index_select(0, torch.minimum(pos, 2 * n - 2 - pos))
    return ((padded[:n:2] + padded[4:n+4:2] +
             (padded[1:n+1:2] + padded[3:n+3:2]) * 4 + x[::2] * 6) / 16).transpose(0, axis)


def _up(x, axis, length):
    import torch

    x = x.transpose(0, axis)
    # Reflect the zero-inserted signal, then crop to the parent's size.
    right = torch.cat((x[1:], x[-1:]))
    left = torch.cat((right[:1], x[:-1]))
    even = (left + 6 * x + right) / 8
    odd = (x + right) / 2
    return torch.stack((even, odd), 1).flatten(0, 1)[:length].transpose(0, axis)


def _expand(x, parent):
    return _up(_up(x, 1, parent.shape[1]), 0, parent.shape[0])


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
