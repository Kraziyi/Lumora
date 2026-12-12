"""Lens corrections (distortion, lateral CA, vignetting) and geometry (straighten, crop).

Lens corrections run first in the pipeline; geometry runs after local adjustments, so
parametric masks are always defined on the lens-corrected, uncropped frame.
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.params import GeometryParams, LensParams

_DISTORTION_K = 0.15  # |k1| at distortion = +-1
_CA_SCALE = 0.003  # relative radial scale at ca = +-1


def _radius_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Pixel offsets from the centre and the half-diagonal used to normalise them."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32, copy=False)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    return xx - cx, yy - cy, float(np.hypot(w / 2.0, h / 2.0))


def _remap(channel: np.ndarray, dx: np.ndarray, dy: np.ndarray, scale: np.ndarray) -> np.ndarray:
    h, w = channel.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    map_x = (dx * scale + cx).astype(np.float32, copy=False)
    map_y = (dy * scale + cy).astype(np.float32, copy=False)
    return cv2.remap(channel, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def lens_maps(h: int, w: int, p: LensParams):
    """Per-channel radial sampling scales for distortion + CA, or None when identity."""
    if not (p.distortion or p.ca_red or p.ca_blue):
        return None
    dx, dy, half_diag = _radius_grid(h, w)
    r2 = (dx * dx + dy * dy) / (half_diag * half_diag)
    k1 = -_DISTORTION_K * p.distortion
    zoom = 1.0 / (1.0 + k1) if k1 > 0 else 1.0  # keep corners inside the source
    base = (1.0 + k1 * r2 * zoom * zoom) * zoom
    scales = [base * (1.0 + _CA_SCALE * p.ca_red), base, base * (1.0 + _CA_SCALE * p.ca_blue)]
    if p.ca_red > 0 or p.ca_blue > 0:
        grow = 1.0 + _CA_SCALE * max(p.ca_red, p.ca_blue, 0.0)
        scales = [s / grow for s in scales]
    return dx, dy, scales


def apply_lens(img: np.ndarray, p: LensParams) -> np.ndarray:
    out = img
    if p.vignetting:
        h, w = img.shape[:2]
        dx, dy, half_diag = _radius_grid(h, w)
        r2 = (dx * dx + dy * dy) / (half_diag * half_diag)
        out = out * np.power(2.0, p.vignetting * r2)[..., None].astype(np.float32, copy=False)
    maps = lens_maps(*img.shape[:2], p)
    if maps is None:
        return out
    dx, dy, scales = maps
    if not (p.ca_red or p.ca_blue):  # one remap for all channels
        return _remap(np.ascontiguousarray(out, np.float32), dx, dy, scales[1])
    return np.dstack([_remap(np.ascontiguousarray(out[..., c]), dx, dy, scales[c])
                      for c in range(3)]).astype(np.float32, copy=False)


def warp_mask_for_lens(mask: np.ndarray, p: LensParams) -> np.ndarray:
    """Apply the same geometric correction to a mask computed on the uncorrected image."""
    maps = lens_maps(*mask.shape[:2], p)
    if maps is None:
        return mask
    dx, dy, scales = maps
    return _remap(mask.astype(np.float32, copy=False), dx, dy, scales[1])


def apply_geometry(img: np.ndarray, p: GeometryParams) -> np.ndarray:
    out = img
    if p.rotate_deg:
        h, w = out.shape[:2]
        t = np.radians(abs(p.rotate_deg))
        zoom = np.cos(t) + max(w / h, h / w) * np.sin(t)  # fill the frame, no empty corners
        m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), p.rotate_deg, zoom)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
    if p.crop is not None:
        h, w = out.shape[:2]
        x, y, cw, ch = p.crop
        x0, y0 = int(round(np.clip(x, 0, 1) * w)), int(round(np.clip(y, 0, 1) * h))
        x1 = int(round(np.clip(x + cw, 0, 1) * w))
        y1 = int(round(np.clip(y + ch, 0, 1) * h))
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            out = out[y0:y1, x0:x1]
    if p.flip_h:
        out = out[:, ::-1]
    return np.ascontiguousarray(out, dtype=np.float32)
