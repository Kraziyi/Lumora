"""Rasterise parametric masks (`lumora.masks.spec`) to H x W float32 arrays in [0, 1]."""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.color import luminance, rgb_to_lab, srgb_to_work, work_to_srgb
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.masks.spec import (
    BrushMask,
    ChannelMask,
    ColorRangeMask,
    DepthRangeMask,
    LinearGradientMask,
    LuminanceRangeMask,
    MaskSpec,
    NamedMask,
    RadialGradientMask,
)
from lumora.single.filters import (
    current_region,
    gaussian,
    pixel_grid,
    sample_resized,
    smoothstep,
)


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Whole-image pixel coordinates of this h x w part, and the whole image's size."""
    xx, yy = pixel_grid(h, w)
    r = current_region(h, w)
    return xx, yy, r.full_h, r.full_w


def linear_gradient(h: int, w: int, s: LinearGradientMask) -> np.ndarray:
    xx, yy, h, w = _grid(h, w)
    x0, y0, x1, y1 = s.x0 * w, s.y0 * h, s.x1 * w, s.y1 * h
    dx, dy = x1 - x0, y1 - y0
    n2 = max(dx * dx + dy * dy, 1e-6)
    t = ((xx - x0) * dx + (yy - y0) * dy) / n2
    return (1.0 - smoothstep(t, 0.0, 1.0)).astype(np.float32, copy=False)


def radial_gradient(h: int, w: int, s: RadialGradientMask) -> np.ndarray:
    xx, yy, h, w = _grid(h, w)
    px, py = xx - s.cx * w, yy - s.cy * h
    a = np.radians(s.angle_deg)
    u = px * np.cos(a) + py * np.sin(a)
    v = -px * np.sin(a) + py * np.cos(a)
    d = np.sqrt((u / (s.rx * w)) ** 2 + (v / (s.ry * w)) ** 2)
    inner = 1.0 - max(s.feather, 1e-3)
    return (1.0 - smoothstep(d, inner, 1.0)).astype(np.float32, copy=False)


def luminance_range(img: np.ndarray, s: LuminanceRangeMask) -> np.ndarray:
    y = linear_to_srgb(luminance(img))
    f = max(s.feather, 1e-4)
    lo = smoothstep(y, s.lo - f, s.lo) if s.lo > 0 else np.ones_like(y)
    hi = 1.0 - smoothstep(y, s.hi, s.hi + f) if s.hi < 1 else np.ones_like(y)
    return (lo * hi).astype(np.float32, copy=False)


def color_range(img: np.ndarray, s: ColorRangeMask) -> np.ndarray:
    lab = rgb_to_lab(img)
    picked = srgb_to_work(srgb_to_linear(np.asarray(s.samples, np.float32))[None])
    targets = rgb_to_lab(picked)[0]
    out = np.zeros(img.shape[:2], np.float32)
    for t in targets:
        d = lab - t
        if s.ignore_lightness:
            dist = np.hypot(d[..., 1], d[..., 2])
        else:
            dist = np.sqrt((d * d).sum(axis=2))
        m = 1.0 - smoothstep(dist, s.tolerance, s.tolerance + max(s.feather, 1e-3))
        out = np.maximum(out, m)
    return out


def brush(h: int, w: int, s: BrushMask) -> np.ndarray:
    reg = current_region(h, w)
    fh, fw = reg.full_h, reg.full_w
    canvas = np.zeros((h, w), np.float32)
    for st in s.strokes:
        r = max(1.0, st.size * fw)
        core = max(1, int(round(r * (1.0 - 0.5 * st.feather))))
        layer = np.zeros((h, w), np.float32)
        pts = [(int(round(x * fw)) - reg.x0, int(round(y * fh)) - reg.y0)
               for x, y in st.points]
        for p in pts:
            cv2.circle(layer, p, core, 1.0, -1, cv2.LINE_AA)
        for p0, p1 in zip(pts, pts[1:], strict=False):
            cv2.line(layer, p0, p1, 1.0, 2 * core, cv2.LINE_AA)
        if st.feather > 0:
            layer = gaussian(layer, st.feather * r * 0.5)
        layer = np.clip(layer, 0, 1) * st.flow
        canvas = canvas * (1 - layer) if st.erase else 1 - (1 - canvas) * (1 - layer)
    return canvas


def _named(name: str, h: int, w: int, named: dict[str, np.ndarray] | None) -> np.ndarray:
    if not named or name not in named:
        raise KeyError(f"mask {name!r} was not provided")
    m = named[name].astype(np.float32, copy=False)
    if m.ndim == 3:
        m = m[..., 0]
    return np.clip(sample_resized(m, h, w), 0, 1)


def depth_range(h: int, w: int, s: DepthRangeMask,
                named: dict[str, np.ndarray] | None) -> np.ndarray:
    d = _named("depth", h, w, named)
    f = max(s.feather, 1e-4)
    lo = smoothstep(d, s.lo - f, s.lo) if s.lo > 0 else np.ones_like(d)
    hi = 1.0 - smoothstep(d, s.hi, s.hi + f) if s.hi < 1 else np.ones_like(d)
    return (lo * hi).astype(np.float32, copy=False)


def _channel_values(img: np.ndarray, ch: str, cache: dict) -> np.ndarray:
    if ch in ("lab_a", "lab_b"):
        if "lab" not in cache:
            cache["lab"] = rgb_to_lab(img)
        return cache["lab"][..., 1 if ch == "lab_a" else 2] / 100.0
    if ch == "luminance":
        return linear_to_srgb(np.clip(luminance(img), 0, 1))
    if "srgb" not in cache:
        cache["srgb"] = linear_to_srgb(np.clip(work_to_srgb(img, gamut_map=False), 0, 1))
    return cache["srgb"][..., ("red", "green", "blue").index(ch)]


def channel_range(img: np.ndarray, s: ChannelMask) -> np.ndarray:
    cache: dict = {}
    v = _channel_values(img, s.channel, cache)
    if s.minus:
        v = v - _channel_values(img, s.minus, cache)
    f = max(s.feather, 1e-4)
    lo = smoothstep(v, s.lo - f, s.lo) if s.lo > -1 else np.ones_like(v)
    hi = 1.0 - smoothstep(v, s.hi, s.hi + f) if s.hi < 1 else np.ones_like(v)
    return (lo * hi).astype(np.float32, copy=False)


def grow_px(spec: MaskSpec | str, full_w: int) -> int:
    """Pixels a mask's grow/contract and smoothing reach (the render halo it needs)."""
    if isinstance(spec, str):
        return 0
    return _px(spec.grow, full_w) + int(np.ceil(4 * spec.smooth * full_w))


def _px(share: float, full_w: int) -> int:
    return int(round(abs(share) * full_w))


def _grow(m: np.ndarray, px: int, expand: bool) -> np.ndarray:
    if px <= 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    op = cv2.dilate if expand else cv2.erode
    return op(m, k, borderType=cv2.BORDER_REPLICATE)


def named_in(spec: MaskSpec | str) -> set[str]:
    """Names of the named masks a mask needs ("depth" for a depth range)."""
    if isinstance(spec, str):
        return {spec}
    out = set()
    for c in spec.components:
        if isinstance(c.shape, NamedMask):
            out.add(c.shape.name)
        elif isinstance(c.shape, DepthRangeMask):
            out.add("depth")
    return out


def rasterize_shape(shape, img: np.ndarray,
                    named: dict[str, np.ndarray] | None = None) -> np.ndarray:
    h, w = img.shape[:2]
    if isinstance(shape, LinearGradientMask):
        return linear_gradient(h, w, shape)
    if isinstance(shape, RadialGradientMask):
        return radial_gradient(h, w, shape)
    if isinstance(shape, LuminanceRangeMask):
        return luminance_range(img, shape)
    if isinstance(shape, ColorRangeMask):
        return color_range(img, shape)
    if isinstance(shape, BrushMask):
        return brush(h, w, shape)
    if isinstance(shape, NamedMask):
        return _named(shape.name, h, w, named)
    if isinstance(shape, DepthRangeMask):
        return depth_range(h, w, shape, named)
    if isinstance(shape, ChannelMask):
        return channel_range(img, shape)
    raise TypeError(f"unknown mask shape {type(shape).__name__}")


def rasterize(spec: MaskSpec | str, img: np.ndarray,
              named: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Evaluate a mask against `img` (needed for luminance/colour ranges)."""
    h, w = img.shape[:2]
    if isinstance(spec, str):
        return _named(spec, h, w, named)
    acc = np.zeros((h, w), np.float32)
    if spec.smooth:
        # each pixel's noise would decide for itself near a range's limit
        img = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0),
                               max(0.3, spec.smooth * current_region(h, w).full_w))
    for i, comp in enumerate(spec.components):
        m = rasterize_shape(comp.shape, img, named)
        if comp.invert:
            m = 1.0 - m
        m = m * comp.opacity
        if i == 0 or comp.op == "add":
            acc = np.maximum(acc, m)
        elif comp.op == "subtract":
            acc = acc * (1.0 - m)
        else:  # intersect
            acc = acc * m
    if spec.grow:
        acc = _grow(acc, _px(spec.grow, current_region(h, w).full_w), spec.grow > 0)
    if spec.levels is not None:
        black, white, gamma = spec.levels
        acc = np.clip((acc - black) / max(white - black, 1e-6), 0, 1) ** max(gamma, 1e-3)
    if spec.invert:
        acc = 1.0 - acc
    return (acc * spec.density).astype(np.float32, copy=False)
