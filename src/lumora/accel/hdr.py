"""Strip-based radiance merge with bounded device scratch space."""

import cv2
import numpy as np

from lumora.accel.stack import torch_name
from lumora.core.color import luminance
from lumora.multi.hdr import CLIP_END, CLIP_START, GHOST_TOL, HI, LO

STRIP_PIXELS = 500_000


def _motion(frame, ref_y, exposure, ref_time):
    import torch
    import torch.nn.functional as fn

    pred = (ref_y / ref_time * exposure).clamp(0, 1)
    act = luminance(frame).clamp(0, 1)
    diff = (act - pred).abs() / torch.maximum(pred, act).clamp_min(2 * LO)
    raw = ((ref_y > LO) & (ref_y < HI) & (diff > GHOST_TOL)).float()[None, None]
    # OpenCV anchors a 2x2 kernel at (1, 1), ignoring missing pixels.
    eroded = -fn.max_pool2d(fn.pad(-raw, (1, 0, 1, 0), value=-1), 2, 1)
    opened = fn.max_pool2d(fn.pad(eroded, (1, 0, 1, 0)), 2, 1)
    # Circular dilation as the union of horizontal runs.
    h = frame.shape[0]
    rows = fn.pad(opened, (0, 0, 3, 3))
    grown = torch.zeros_like(opened)
    for i, width in enumerate((1, 5, 7, 7, 7, 5, 1)):
        run = fn.max_pool2d(rows[:, :, i:i + h], (1, width), 1, (0, width // 2))
        torch.maximum(grown, run, out=grown)
    # Use the reference feathering kernel: even a one-ulp difference near
    # 1 can overwhelm the residual weight of a nearly clipped reference.
    soft = cv2.GaussianBlur(grown[0, 0].cpu().numpy(), (0, 0), 1.0)
    return torch.as_tensor(soft, device=frame.device).clamp_(0, 1)


def merge(frames, exposures, ref, deghost, device):
    import torch

    dev = torch_name(device)
    h, w = frames[0].shape[:2]
    span = torch.tensor(CLIP_END - CLIP_START, dtype=torch.float32, device=dev)
    out = np.empty(frames[0].shape, np.float32)
    halo = 9 if deghost else 0
    rows = max(32, STRIP_PIXELS // w)
    for start in range(0, h, rows):
        stop = min(h, start + rows)
        a, b = max(0, start - halo), min(h, stop + halo)

        def load(i, a=a, b=b):
            return torch.as_tensor(np.ascontiguousarray(frames[i][a:b]),
                                   device=dev, dtype=torch.float32)

        src = ref if deghost else int(np.argmin(exposures))
        base = load(src)
        ref_y = luminance(base) if deghost else None
        dtype = torch.float32 if dev == "mps" else torch.float64
        num = torch.zeros_like(base, dtype=dtype)
        den = torch.zeros_like(base[..., 0], dtype=dtype)
        for i, t in enumerate(exposures):
            f = base if i == src else load(i)
            x = ((f.amax(2) - CLIP_START) / span).clamp_(0, 1)
            weight = (1 - x * x * (3 - 2 * x)) * t
            if deghost and i != ref:
                weight *= 1 - _motion(f, ref_y, t, exposures[ref])
            num += weight[..., None] * (f / t)
            den += weight
        rad = torch.where((den < 1e-6)[..., None], base / exposures[src],
                          num / den.clamp_min(1e-12)[..., None])
        out[start:stop] = (rad[start - a:stop - a] * exposures[ref]).float().cpu().numpy()
    return out
