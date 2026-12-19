"""White top-hat and soft star mask with OpenCV-compatible elliptical footprints."""

import cv2
import numpy as np

from lumora.accel.stack import torch_name
from lumora.core.color import luminance


def _dilate(x, widths):
    import torch
    import torch.nn.functional as fn

    # Each footprint row is a centred horizontal interval. Reuse equal widths.
    radius = len(widths) // 2
    result = torch.full_like(x, -torch.inf)
    for width in sorted(set(widths)):
        run = fn.max_pool2d(x, (1, width), 1, (0, width // 2)) if width > 1 else x
        for i, size in enumerate(widths):
            offset = i - radius
            if size != width or abs(offset) >= x.shape[1]:
                continue
            dst = result[:, max(0, -offset):x.shape[1] - max(0, offset)]
            src = run[:, max(0, offset):x.shape[1] - max(0, -offset)]
            torch.maximum(dst, src, out=dst)
    return result


def _median(x):
    # Sorting avoids CUDA's slow scalar kthvalue reduction on full-size frames.
    values = x.flatten().sort().values
    n = values.numel()
    return (values[(n - 1) // 2] + values[n // 2]) / 2


def extract(img, radius, k, noise, device):
    import torch
    import torch.nn.functional as fn

    diameter = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    widths = kernel.sum(axis=1).tolist()
    x = torch.as_tensor(np.ascontiguousarray(img), device=torch_name(device),
                        dtype=torch.float32).permute(2, 0, 1).contiguous()
    opened = _dilate(-_dilate(-x, widths), widths)
    top = (x - opened).clamp_min_(0).permute(1, 2, 0)
    y = luminance(top)
    if noise is None:
        noise = 1.4826 * float(_median((y - _median(y)).abs())) + 1e-9
    mask = fn.max_pool2d((y > k * noise).float()[None, None], 3, 1, 1)
    g = cv2.getGaussianKernel(7, 0.8)
    blur = torch.as_tensor(g @ g.T, device=x.device, dtype=x.dtype)
    mask = fn.conv2d(fn.pad(mask, (3, 3, 3, 3), mode="reflect"), blur[None, None])
    return (top * mask[0, 0, :, :, None]).contiguous().cpu().numpy()
