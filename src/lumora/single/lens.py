"""Lens corrections (distortion, lateral CA, vignetting) and geometry (straighten,
perspective, crop).

Lens corrections run first in the pipeline; geometry runs after local adjustments, so
parametric masks are always defined on the lens-corrected, uncropped frame.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from lumora.core.params import GeometryParams, LensParams

_DISTORTION_K = 0.15  # |k1| at distortion = +-1
_CA_SCALE = 0.003  # relative radial scale at ca = +-1
_PERSPECTIVE_K = 0.6  # change of scale from the centre to a corner at perspective = +-1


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


def _poly(coef: tuple[float, ...], r: np.ndarray) -> np.ndarray:
    out = np.full_like(r, coef[-1])
    for c in reversed(coef[:-1]):
        out = out * r + np.float32(c)
    return out


@lru_cache(maxsize=32)
def _fill_zoom(channels: tuple[tuple[float, ...], ...], h: int, w: int) -> float:
    """The scale at which a profile's corrected picture just fills the frame."""
    half = np.hypot(w / 2.0, h / 2.0)
    r = np.linspace(min(w, h) / 2.0 / half, 1.0, 64)

    def fits(z: float) -> bool:
        return all((z * _poly(c, z * r) <= 1.0).all() for c in channels)

    lo, hi = 0.5, 1.5
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return lo


def _warps(p: LensParams) -> bool:
    return bool(p.distortion or p.ca_red or p.ca_blue or p.profile)


def _scales(r2: np.ndarray, h: int, w: int, p: LensParams) -> list[np.ndarray]:
    """Source radius / output radius per channel, at squared radii `r2`."""
    k1 = -_DISTORTION_K * p.distortion
    zoom = 1.0 / (1.0 + k1) if k1 > 0 else 1.0  # keep corners inside the source
    base = (1.0 + k1 * r2 * zoom * zoom) * zoom
    if p.profile:
        channels = (p.profile.red, p.profile.green, p.profile.blue)
        z = np.float32(_fill_zoom(channels, h, w))
        r = np.sqrt(r2) * base * z
        base = base * z
        red, green, blue = (base * _poly(c, r) for c in channels)
    else:
        red = green = blue = base
    scales = [red * (1.0 + _CA_SCALE * p.ca_red), green, blue * (1.0 + _CA_SCALE * p.ca_blue)]
    if p.ca_red > 0 or p.ca_blue > 0:
        grow = 1.0 + _CA_SCALE * max(p.ca_red, p.ca_blue, 0.0)
        scales = [s / grow for s in scales]
    return scales


def _one_map(p: LensParams) -> bool:
    """All channels move together."""
    return not (p.ca_red or p.ca_blue) and (
        p.profile is None or p.profile.red == p.profile.green == p.profile.blue)


def lens_maps(h: int, w: int, p: LensParams):
    """Per-channel radial sampling scales for distortion + CA, or None when identity."""
    if not _warps(p):
        return None
    dx, dy, half_diag = _radius_grid(h, w)
    return dx, dy, _scales((dx * dx + dy * dy) / (half_diag * half_diag), h, w, p)


def _brightens(p: LensParams) -> bool:
    return bool(p.vignetting or (p.profile and any(p.profile.vignetting_ev)))


def _falloff_gain(r2: np.ndarray, p: LensParams) -> np.ndarray:
    ev = p.vignetting * r2
    if p.profile:
        ev = ev + _poly(p.profile.vignetting_ev, np.sqrt(r2))
    return np.power(2.0, ev)[..., None].astype(np.float32, copy=False)


def apply_lens(img: np.ndarray, p: LensParams) -> np.ndarray:
    out = img
    if _brightens(p):
        dx, dy, half_diag = _radius_grid(*img.shape[:2])
        out = out * _falloff_gain((dx * dx + dy * dy) / (half_diag * half_diag), p)
    maps = lens_maps(*img.shape[:2], p)
    if maps is None:
        return out
    dx, dy, scales = maps
    if _one_map(p):  # one remap for all channels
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


def without_optics(p: LensParams) -> LensParams:
    """What is left to do on a part of a picture that `apply_lens` already corrected as a
    whole: colour fringes. The radial corrections only make sense on the whole frame."""
    return p.model_copy(update={"profile": None, "distortion": 0.0, "vignetting": 0.0,
                                "ca_red": 0.0, "ca_blue": 0.0})


def lens_rect(src: np.ndarray, p: LensParams, y0: int, y1: int, x0: int,
              x1: int) -> np.ndarray:
    """Rows y0:y1, columns x0:x1 of `apply_lens(src, p)`, computed from the source pixels
    that rect needs (a tile of a tiled render). Same sampling as the whole-image call."""
    h, w = src.shape[:2]
    maps = None
    if _warps(p):
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32, copy=False)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        dx, dy, half_diag = xx - cx, yy - cy, float(np.hypot(w / 2.0, h / 2.0))
        scales = _scales((dx * dx + dy * dy) / (half_diag * half_diag), h, w, p)
        maps = [((dx * sc + cx).astype(np.float32), (dy * sc + cy).astype(np.float32))
                for sc in ([scales[1]] if _one_map(p) else scales)]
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
    if _brightens(p):
        yy, xx = np.mgrid[sy0:sy1, sx0:sx1].astype(np.float32, copy=False)
        ddx, ddy = xx - (w - 1) / 2.0, yy - (h - 1) / 2.0
        sub *= _falloff_gain((ddx * ddx + ddy * ddy) / float(np.hypot(w / 2.0, h / 2.0)) ** 2, p)
    if maps is None:
        return sub
    out = [cv2.remap(np.ascontiguousarray(sub if len(maps) == 1 else sub[..., c]),
                     mx - sx0, my - sy0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
           for c, (mx, my) in enumerate(maps)]
    return out[0] if len(out) == 1 else np.dstack(out).astype(np.float32, copy=False)


def geometry_matrix(p: GeometryParams, w: int, h: int) -> np.ndarray:
    """3 x 3 matrix from source pixels to the straightened frame (before crop and flip).

    Rotation about the centre, then perspective, zoomed so the frame stays filled."""
    m = np.eye(3)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    if p.rotate_deg:
        t = np.radians(abs(p.rotate_deg))
        zoom = np.cos(t) + max(w / h, h / w) * np.sin(t)  # fill the frame, no empty corners
        if p.perspective_v or p.perspective_h:
            zoom = 1.0
        m[:2] = cv2.getRotationMatrix2D((cx, cy), p.rotate_deg, zoom)
    if not (p.perspective_v or p.perspective_h):
        return m
    k = _PERSPECTIVE_K / np.hypot(w / 2.0, h / 2.0)
    keystone = np.array([[1, 0, 0], [0, 1, 0], [k * p.perspective_h, k * p.perspective_v, 1.0]])
    centre = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    m = keystone @ centre @ m  # source -> centred frame
    back = np.linalg.inv(m)
    corners = np.array([[sx * cx, sy * cy, 1.0] for sx in (-1, 1) for sy in (-1, 1)]).T

    def filled(z: float) -> bool:
        q = back @ (corners * [[1 / z], [1 / z], [1.0]])
        x, y = q[0] / q[2], q[1] / q[2]
        return bool((q[2] > 0).all() and (x >= -1e-6).all() and (y >= -1e-6).all()
                    and (x <= w - 1 + 1e-6).all() and (y <= h - 1 + 1e-6).all())

    lo, hi = 0.0, 1.0
    while not filled(hi):
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if mid > 0 and filled(mid) else (mid, hi)
    return np.array([[hi, 0, cx], [0, hi, cy], [0, 0, 1.0]]) @ m


def map_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """N x 2 pixel positions through a 3 x 3 matrix."""
    q = np.asarray(pts, np.float64) @ m[:, :2].T + m[:, 2]
    return q[:, :2] / q[:, 2:]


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
    if p.rotate_deg or p.perspective_v or p.perspective_h:
        pts = map_points(np.linalg.inv(geometry_matrix(p, w, h)), pts * (w, h)) / (w, h)
    return pts


def shown_points(pts: np.ndarray, p: GeometryParams | None, w: int, h: int) -> np.ndarray:
    """Where points (N x 2, 0..1) of the w x h source lie in the picture after
    `apply_geometry`; outside 0..1 when it cuts them off. The inverse of `source_points`."""
    pts = np.asarray(pts, np.float64).copy()
    if p is None or not len(pts):
        return pts
    if p.rotate_deg or p.perspective_v or p.perspective_h:
        pts = map_points(geometry_matrix(p, w, h), pts * (w, h)) / (w, h)
    if p.crop is not None:
        x, y, cw, ch = p.crop
        pts = (pts - (x, y)) / (cw, ch)
    if p.flip_h:
        pts[:, 0] = 1 - pts[:, 0]
    return pts


def apply_geometry(img: np.ndarray, p: GeometryParams) -> np.ndarray:
    out = img
    if p.perspective_v or p.perspective_h:
        h, w = out.shape[:2]
        out = cv2.warpPerspective(out, geometry_matrix(p, w, h), (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT)
    elif p.rotate_deg:
        h, w = out.shape[:2]
        m = geometry_matrix(p, w, h)[:2]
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
