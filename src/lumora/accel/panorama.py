"""Projected panorama resampling, exposure correction and multiband blending."""

import numpy as np
import torch
import torch.nn.functional as fn

from lumora.accel.pyramid import _down, _expand
from lumora.accel.remap import continuous, sample
from lumora.accel.stack import torch_name
from lumora.multi import panorama as pano


def project(img, mx, my, device):
    # Rotation warpers have nonlinear maps, not an affine warp_rows transform.
    dev = torch_name(device)
    x = fn.pad(torch.as_tensor(img, device=dev), (0, 0, 1, 1, 1, 1))
    out = np.empty((*mx.shape, 3), np.float32)
    linear = continuous()
    for start in range(0, len(mx), 256):
        sl = slice(start, start + 256)
        sx, sy = (torch.as_tensor(m[sl], device=dev) for m in (mx, my))
        if not linear:
            sx, sy = (sx * 32).round() / 32, (sy * 32).round() / 32
        # A zero ring reproduces BORDER_CONSTANT even along the canvas edges.
        out[sl] = sample(x, sx, sy, False).cpu().numpy()
    return out


def _reduce(x):
    return _down(_down(x, 1), 0)


def _fill(image, valid):
    levels = [(image * valid[..., None], valid)]
    while min(levels[-1][1].shape) > 2:
        im, wt = levels[-1]
        levels.append((_reduce(im), _reduce(wt)))
    im, wt = levels.pop()
    filled = im / wt.clamp_min(1e-6)[..., None]
    while levels:
        im, wt = levels.pop()
        up = fn.interpolate(filled.permute(2, 0, 1)[None], size=wt.shape,
                            mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        own = im / wt.clamp_min(1e-6)[..., None]
        filled = torch.lerp(up, own, (wt * 4).clamp(0, 1)[..., None])
    return torch.where(valid[..., None] > 0, image, filled)


def stitch(frames, model, projection, exposure, seams, scale, device, skies=None):
    fs = [frames[i] for i in model.kept]
    corners, imgs, masks = pano._warp_all(fs, model, projection, scale, device=device)
    sk = [skies[i] for i in model.kept] if skies is not None else None
    gains, ground = np.ones(len(imgs), np.float32), None
    if exposure and len(imgs) > 1:
        gains, ground, maps = pano.frame_gains(fs, model, projection, scale, corners, imgs,
                                               masks, sk)
        if ground is not None:
            imgs = [im * g for im, g in zip(imgs, maps, strict=True)]
    blend = (pano._seam_masks(fs, model, projection, masks, corners, skies=sk)
             if seams and len(imgs) > 1 else masks)
    x0, y0, w, h = pano._canvas(corners, imgs)
    levels = int(np.clip(np.ceil(np.log2(max(1., np.sqrt(w * h) * .05))) - 1, 1, 10))
    dev = torch_name(device)
    cover = torch.zeros((h, w), device=dev)
    num, den = [], []

    def place(arr, x, y):
        canvas = torch.zeros((h, w) + arr.shape[2:], device=dev)
        canvas[y:y + arr.shape[0], x:x + arr.shape[1]] = torch.as_tensor(arr, device=dev)
        return canvas

    for i, (cx, cy) in enumerate(corners):
        x, y = cx - x0, cy - y0
        valid = place(masks[i] > 0, x, y)
        torch.maximum(cover, valid, out=cover)
        rgb = _fill(place(imgs[i], x, y).mul_(
            1.0 if ground is not None else float(gains[i])), valid)
        weight = place(blend[i] > 0, x, y)
        for k in range(levels + 1):
            if k < levels:
                small = _reduce(rgb)
                rgb -= _expand(small, rgb)
            rgb *= weight[..., None]
            if k == len(num):
                num.append(rgb)
                den.append(weight)
            else:
                num[k] += rgb
                den[k] += weight
            if k < levels:
                rgb, weight = small, _reduce(weight)

    out = None
    while num:
        band = num.pop()
        band /= den.pop().clamp_min_(1e-6)[..., None]
        out = band if out is None else _expand(out, band) + band
    out.clamp_min_(0).mul_(cover[..., None])
    return {"panorama": out.cpu().numpy(), "mask": cover.cpu().numpy(), "gains": gains,
            "ground_gains": ground}
