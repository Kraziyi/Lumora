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


def lens_rect(src: np.ndarray, p: LensParams, y0: int, y1: int, x0: int,
              x1: int) -> np.ndarray:
    """Rows y0:y1, columns x0:x1 of `apply_lens(src, p)`, computed from the source pixels
    that rect needs (a tile of a tiled render). Same sampling as the whole-image call."""
    h, w = src.shape[:2]
    maps = None
    if p.distortion or p.ca_red or p.ca_blue:
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32, copy=False)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        dx, dy, half_diag = xx - cx, yy - cy, float(np.hypot(w / 2.0, h / 2.0))
        r2 = (dx * dx + dy * dy) / (half_diag * half_diag)
        k1 = -_DISTORTION_K * p.distortion
        zoom = 1.0 / (1.0 + k1) if k1 > 0 else 1.0
        base = (1.0 + k1 * r2 * zoom * zoom) * zoom
        scales = [base * (1.0 + _CA_SCALE * p.ca_red), base, base * (1.0 + _CA_SCALE * p.ca_blue)]
        if p.ca_red > 0 or p.ca_blue > 0:
            grow = 1.0 + _CA_SCALE * max(p.ca_red, p.ca_blue, 0.0)
            scales = [sc / grow for sc in scales]
        maps = [((dx * sc + cx).astype(np.float32), (dy * sc + cy).astype(np.float32))
                for sc in (scales if (p.ca_red or p.ca_blue) else [scales[1]])]
        lo_x = min(float(m[0].min()) for m in maps)
        hi_x = max(float(m[0].max()) for m in maps)
        lo_y = min(float(m[1].min()) for m in maps)
        hi_y = max(float(m[1].max()) for m in maps)
        sy0, sy1 = max(0, int(np.floor(lo_y)) - 2), min(h, int(np.ceil(hi_y)) + 3)
        sx0, sx1 = max(0, int(np.floor(lo_x)) - 2), min(w, int(np.ceil(hi_x)) + 3)
        # samples outside the image reach its border, where reflection is the same as
        # for the whole image
    else:
        sy0, sy1, sx0, sx1 = y0, y1, x0, x1
    sub = src[sy0:sy1, sx0:sx1].astype(np.float32)
    if p.vignetting:
        yy, xx = np.mgrid[sy0:sy1, sx0:sx1].astype(np.float32, copy=False)
        ddx, ddy = xx - (w - 1) / 2.0, yy - (h - 1) / 2.0
        r2v = (ddx * ddx + ddy * ddy) / float(np.hypot(w / 2.0, h / 2.0)) ** 2
        sub *= np.power(2.0, p.vignetting * r2v)[..., None].astype(np.float32, copy=False)
    if maps is None:
        return sub
    out = [cv2.remap(np.ascontiguousarray(sub if len(maps) == 1 else sub[..., c]),
                     mx - sx0, my - sy0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
           for c, (mx, my) in enumerate(maps)]
    return out[0] if len(out) == 1 else np.dstack(out).astype(np.float32, copy=False)


def source_points(pts: np.ndarray, p: GeometryParams | None, w: int, h: int) -> np.ndarray:
    """Where points (N x 2, 0..1) of the picture after `apply_geometry` lie in the w x h
    source, 0..1 as well."""
    pts = np.asarray(pts, np.float64).copy()
    if p is None or not len(pts):
        return pts
    if p.flip_h:
        pts[:, 0] = 1 - pts[:, 0]
    if p.crop is not None:
        x, y, cw, ch = p.crop
        pts = pts * (cw, ch) + (x, y)
    if p.rotate_deg:
        t = np.radians(abs(p.rotate_deg))
        zoom = np.cos(t) + max(w / h, h / w) * np.sin(t)
        m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), p.rotate_deg, zoom)
        inv = cv2.invertAffineTransform(m)
        pts = (pts * (w, h) @ inv[:, :2].T + inv[:, 2]) / (w, h)
    return pts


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
