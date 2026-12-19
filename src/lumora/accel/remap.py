"""Bilinear sampling in pixel coordinates without normalised-grid rounding."""

import cv2
import numpy as np


def continuous():
    ramp = np.tile(np.arange(16, dtype=np.float32), (16, 1))
    return cv2.remap(ramp, ramp + 0.01, ramp, cv2.INTER_LINEAR)[8, 8] > 8


def sample(x, sx, sy, reflect):
    import torch

    def indices(u, size):
        i = u.floor().long()
        a = (u - i.float())[..., None]

        def border(j):
            if reflect:
                r = j.remainder(size * 2)
                return torch.minimum(r, size * 2 - 1 - r)
            # Constant-border input has a one-pixel ring. Offset integer
            # indices, not float coordinates, to preserve subpixel weights.
            return (j + 1).clamp(0, size - 1)

        return border(i), border(i + 1), a

    left, r, fx = indices(sx, x.shape[1])
    t, b, fy = indices(sy, x.shape[0])
    top = torch.lerp(x[t, left], x[t, r], fx)
    bottom = torch.lerp(x[b, left], x[b, r], fx)
    return torch.lerp(top, bottom, fy)
