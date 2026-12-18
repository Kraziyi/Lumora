"""Bounded-memory star trails. Only the current sky, ground and running maxima live on GPU."""

from __future__ import annotations

import cv2
import numpy as np

from lumora.accel.stack import _median, to_device


def _continuous_interpolation():
    # Some OpenCV builds interpolate float RGB continuously, others round to 1/32.
    ramp = np.tile(np.arange(16, dtype=np.float32), (16, 1))
    warp = np.float32([[1, 0, -0.01], [0, 1, 0]])
    return cv2.warpAffine(ramp, warp, (16, 16), borderMode=cv2.BORDER_REPLICATE)[8, 8] > 8


def _sample(src, x0, x1, y0, y1, ax, ay):
    return ((src[y0, x0] * (1 - ax) + src[y0, x1] * ax) * (1 - ay)
            + (src[y1, x0] * (1 - ax) + src[y1, x1] * ax) * ay)


def _warp_strips(frame, mask, warp):
    """Forward affine warp with replicated borders, matching OpenCV INTER_LINEAR.

    The sky stack's warp_rows uses reflected borders and continuous coordinates.
    Older OpenCV rounds the x and y terms separately on a 1/1024 grid before
    quantising to 1/32 pixel. Generate the two small axis tables on the host.
    """
    import torch

    h, w = mask.shape
    inv = cv2.invertAffineTransform(warp.astype(np.float64))
    x = np.arange(w)
    y = np.arange(h)

    continuous = _continuous_interpolation()

    def axis(a, b, c):
        if continuous:
            # Keep sub-pixel precision at large x/y. MPS lacks float64.
            target = "cpu" if frame.device.type == "mps" else frame.device
            return torch.as_tensor(a * x, device=target), torch.as_tensor(b * y + c, device=target)
        dx = np.rint(a * x * 1024).astype(np.int32)
        dy = np.rint((b * y + c) * 1024).astype(np.int32) + 16
        return torch.as_tensor(dx, device=frame.device), torch.as_tensor(dy, device=frame.device)

    xx, xy = axis(*inv[0])
    yx, yy = axis(*inv[1])
    for start in range(0, h, 128):
        rows = slice(start, start + 128)
        u, v = xx + xy[rows, None], yx + yy[rows, None]
        if not continuous:
            u, v = (u >> 5).float() / 32, (v >> 5).float() / 32
        u.clamp_(0, w - 1)
        v.clamp_(0, h - 1)
        x0, y0 = u.int(), v.int()
        fx, fy = (u - x0).float().to(frame.device), (v - y0).float().to(frame.device)
        x0, y0 = x0.to(frame.device), y0.to(frame.device)
        x1, y1 = (x0 + 1).clamp_max_(w - 1), (y0 + 1).clamp_max_(h - 1)
        shifted = _sample(mask, x0, x1, y0, y1, fx, fy)
        keep = torch.minimum(mask[rows], shifted)[..., None]
        moved = _sample(frame, x0, x1, y0, y1, fx[..., None], fy[..., None])
        yield rows, moved * keep + frame[rows] * (1 - keep)


def _level(frame, sky):
    import torch

    pixels = frame[sky]
    if not len(pixels):
        return frame.new_zeros(3)
    return torch.stack([_median(c.contiguous()).clone() for c in pixels.unbind(1)])


def blend(frames, samples, warps, mask, gap_steps, level, fade, ground, on_frame, device):
    import torch

    from lumora.multi.astro_stack import register_sky
    from lumora.multi.startrail import interpolate_warp

    n = len(frames)
    m = to_device(mask, device)
    sky = m > 0.5
    mm = m[..., None]

    def load(i):
        return samples[i] if i in samples else frames[i]

    def sample_level(f):
        result = _level(to_device(f, device), sky)
        # The reference takes sample medians in the original dtype.
        return result.half().float() if f.dtype == np.float16 else result

    reference = (_median(torch.stack([sample_level(f) for f in samples.values()]))
                 if level or fade else 0.0)
    gnd = None
    if isinstance(ground, int) and not isinstance(ground, bool):
        if not 0 <= ground < n:
            raise ValueError(f"ground frame {ground} out of range")
        gnd = to_device(load(ground), device)
    elif ground == "median":
        gnd = m.new_empty((*mask.shape, 3))
        half = all(f.dtype == np.float16 for f in samples.values())
        for start in range(0, len(mask), 128):
            rows = slice(start, start + 128)
            block = np.stack([f[rows] for f in samples.values()])
            med = _median(to_device(block, device))
            gnd[rows] = med.half() if half else med
    elif ground != "lighten":
        raise ValueError(f"unknown ground source {ground!r}")

    def composite(acc, base):
        return (acc * mm + base * (1 - mm)).cpu().numpy()

    acc = None
    current = load(0)
    for i in range(n):
        following = load(i + 1) if i + 1 < n else None
        frame = to_device(current, device)
        if level:
            frame = frame - (_level(frame, sky) - reference)
        if ground == "lighten":
            gnd = frame if gnd is None else torch.maximum(gnd, frame)
        weight = 1 - fade * (1 - i / (n - 1)) if n > 1 else 1.0
        value = reference + (frame - reference) * weight if weight != 1 else frame
        if acc is None:
            # Gap updates are in-place and must not modify the first input or ground.
            acc = value.clone() if gap_steps else value
        else:
            acc = torch.maximum(acc, value)
        if gap_steps and following is not None:
            step = (warps[i] if warps is not None else
                    register_sky(current.astype(np.float32, copy=False),
                                 following.astype(np.float32, copy=False), mask))
            for k in range(1, gap_steps + 1):
                warp = interpolate_warp(step, k / (gap_steps + 1))
                for rows, moved in _warp_strips(frame, m, warp):
                    if weight != 1:
                        moved = reference + (moved - reference) * weight
                    torch.maximum(acc[rows], moved, out=acc[rows])
        if on_frame is not None:
            on_frame(i, composite(acc, gnd))
        current = following
    return {"sky": acc.cpu().numpy(), "ground": gnd.cpu().numpy(),
            "composite": composite(acc, gnd)}
