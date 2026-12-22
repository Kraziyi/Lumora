"""Colour science helpers: working space <-> XYZ / Lab / sRGB, Planckian whites, adaptation.

The working space of `Frame.data` is linear-light Rec.2020 (ITU-R BT.2020 primaries, D65
white), unbounded float32. It is wide enough to hold the colours cameras record (deep blue
skies, saturated sunsets) without clipping; conversion to sRGB, with gamut mapping, happens
only at export.
"""

from __future__ import annotations

import numpy as np

SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
REC2020_TO_XYZ = np.array([
    [0.6369580, 0.1446169, 0.1688810],
    [0.2627002, 0.6779981, 0.0593017],
    [0.0000000, 0.0280727, 1.0609851],
], dtype=np.float64)

# Working space (what every pipeline stage sees).
RGB_TO_XYZ = REC2020_TO_XYZ
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)
SRGB_TO_WORK = XYZ_TO_RGB @ SRGB_TO_XYZ
WORK_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ) @ RGB_TO_XYZ

BRADFORD = np.array([
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
], dtype=np.float64)

D65_XY = (0.3127, 0.3290)
LUMA = RGB_TO_XYZ[1].astype(np.float32)  # relative luminance weights of the working space

# Reference point for relative temperature/tint nudges: the Planckian white closest to D65.
_REF_K = 6504.0
# Lightroom-like tint units -> Duv of the light. As in Lightroom, a higher tint makes the
# picture more magenta, because it says that the light was greener (above the Planckian
# locus), just as a higher temperature says the light was bluer and warms the picture.
_TINT_TO_DUV = 1.0 / 3000.0


def luminance(img: np.ndarray) -> np.ndarray:
    """Relative luminance (CIE Y) of a linear working-space image, H x W."""
    wr, wg, wb = (float(v) for v in LUMA)
    return img[..., 0] * wr + img[..., 1] * wg + img[..., 2] * wb


def srgb_to_work(img: np.ndarray) -> np.ndarray:
    """Linear sRGB -> linear working space."""
    return apply_matrix(np.asarray(img, np.float32), SRGB_TO_WORK)


def work_to_srgb(img: np.ndarray, gamut_map: bool = True) -> np.ndarray:
    """Linear working space -> linear sRGB.

    With gamut_map, colours outside sRGB are desaturated towards their own luminance just
    enough to bring every channel to >= 0, which keeps hue far better than clipping
    (a deep blue sky stays blue instead of turning cyan).
    """
    out = apply_matrix(np.asarray(img, np.float32), WORK_TO_SRGB)
    if not gamut_map:
        return out
    lo = np.minimum(np.minimum(out[..., 0], out[..., 1]), out[..., 2])
    bad = lo < 0
    if np.any(bad):
        y = np.maximum(luminance_srgb(out), 0)
        t = np.where(bad, y / np.maximum(y - lo, 1e-12), 1.0)[..., None]
        out = np.where(bad[..., None], y[..., None] + (out - y[..., None]) * t, out)
    return np.maximum(out, 0).astype(np.float32, copy=False)


def work_to_space(img: np.ndarray, to_xyz: np.ndarray) -> np.ndarray:
    """Linear working space -> linear RGB with other D65 primaries (columns of `to_xyz`),
    out-of-gamut colours desaturated as in `work_to_srgb`."""
    out = apply_matrix(np.asarray(img, np.float32), np.linalg.inv(to_xyz) @ RGB_TO_XYZ)
    lo = out.min(-1)
    bad = lo < 0
    if np.any(bad):
        wr, wg, wb = (float(v) for v in to_xyz[1])
        y = np.maximum(out[..., 0] * wr + out[..., 1] * wg + out[..., 2] * wb, 0)
        t = np.where(bad, y / np.maximum(y - lo, 1e-12), 1.0)[..., None]
        out = np.where(bad[..., None], y[..., None] + (out - y[..., None]) * t, out)
    return np.maximum(out, 0).astype(np.float32, copy=False)


def primaries_to_xyz(r: tuple[float, float], g: tuple[float, float], b: tuple[float, float],
                     white: tuple[float, float] = D65_XY) -> np.ndarray:
    """RGB -> XYZ matrix of a colour space from the chromaticities of its primaries."""
    cols = np.stack([xy_to_xyz(*c) for c in (r, g, b)], axis=1)
    return cols * np.linalg.solve(cols, xy_to_xyz(*white))


def luminance_srgb(img: np.ndarray) -> np.ndarray:
    return img[..., 0] * 0.2126729 + img[..., 1] * 0.7151522 + img[..., 2] * 0.0721750


# ---- chromaticity ---------------------------------------------------------------------

def kelvin_to_xy(k: float) -> tuple[float, float]:
    """CIE 1931 xy of a Planckian radiator (Kim et al. cubic spline, 1667-25000 K)."""
    t = float(np.clip(k, 1667.0, 25000.0))
    if t <= 4000:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    return x, y


def xy_to_uv(x: float, y: float) -> tuple[float, float]:
    """CIE 1960 UCS."""
    d = -2 * x + 12 * y + 3
    return 4 * x / d, 6 * y / d


def uv_to_xy(u: float, v: float) -> tuple[float, float]:
    d = 2 * u - 8 * v + 4
    return 3 * u / d, 2 * v / d


def _locus_normal(k: float) -> tuple[float, float]:
    """Unit normal to the Planckian locus in uv, pointing to +Duv (towards green)."""
    u0, v0 = xy_to_uv(*kelvin_to_xy(k * 0.99))
    u1, v1 = xy_to_uv(*kelvin_to_xy(k * 1.01))
    tu, tv = u1 - u0, v1 - v0
    n = np.array([-tv, tu])
    if n[1] < 0:
        n = -n
    return tuple(n / np.linalg.norm(n))


def white_xy(k: float, tint: float = 0.0) -> tuple[float, float]:
    """xy of the light with this colour temperature and Lightroom-like tint (+: greener
    light, so the balanced picture turns magenta)."""
    u, v = xy_to_uv(*kelvin_to_xy(k))
    nu, nv = _locus_normal(k)
    duv = tint * _TINT_TO_DUV
    return uv_to_xy(u + duv * nu, v + duv * nv)


_GRID_K = 1e6 / np.linspace(1e6 / 25000, 1e6 / 1667, 2000)
_GRID_UV = np.array([xy_to_uv(*kelvin_to_xy(k)) for k in _GRID_K])


def xy_to_temperature_tint(x: float, y: float) -> tuple[float, float]:
    """Inverse of `white_xy`: nearest Planckian temperature and signed tint."""
    u, v = xy_to_uv(x, y)
    d = np.hypot(_GRID_UV[:, 0] - u, _GRID_UV[:, 1] - v)
    i = int(np.argmin(d))
    k = float(_GRID_K[i])
    nu, nv = _locus_normal(k)
    pu, pv = _GRID_UV[i]
    duv = (u - pu) * nu + (v - pv) * nv
    return k, float(duv / _TINT_TO_DUV)


def xy_to_xyz(x: float, y: float) -> np.ndarray:
    return np.array([x / y, 1.0, (1 - x - y) / y])


# ---- chromatic adaptation -------------------------------------------------------------

def bradford_rgb(src_xy: tuple[float, float], dst_xy: tuple[float, float]) -> np.ndarray:
    """3x3 matrix in linear sRGB adapting colours seen under `src` white to `dst` white."""
    s = BRADFORD @ xy_to_xyz(*src_xy)
    d = BRADFORD @ xy_to_xyz(*dst_xy)
    cat = np.linalg.inv(BRADFORD) @ np.diag(d / s) @ BRADFORD
    return XYZ_TO_RGB @ cat @ RGB_TO_XYZ


def white_balance_matrix(as_shot: tuple[float, float], target: tuple[float, float]) -> np.ndarray:
    """Matrix that re-balances an as-shot-balanced image for a different scene illuminant.

    The decoder mapped the as-shot white to D65. A surface that is neutral under the
    `target` illuminant therefore currently shows as `target` seen through that mapping;
    undo the as-shot adaptation, then adapt from `target` to D65.
    """
    w_as = white_xy(*as_shot)
    w_t = white_xy(*target)
    return bradford_rgb(w_t, D65_XY) @ bradford_rgb(D65_XY, w_as)


def relative_shift_matrix(temperature_shift: float, tint_shift: float) -> np.ndarray:
    """Creative warm/cool and green/magenta nudge. +1 temperature is about -2500 K."""
    if temperature_shift == 0 and tint_shift == 0:
        return np.eye(3)
    ref = white_xy(_REF_K)
    dst_k = 1e6 / (1e6 / _REF_K + 100.0 * temperature_shift)
    dst = white_xy(dst_k, -60.0 * tint_shift)  # greys take the colour of `dst`
    return bradford_rgb(ref, dst)


def apply_matrix(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Multiply every pixel (last axis) by 3x3 matrix `m`."""
    x = np.asarray(img, np.float32)
    return (x.reshape(-1, 3) @ m.T.astype(np.float32)).reshape(x.shape)


# ---- Lab ------------------------------------------------------------------------------

def rgb_to_lab(img: np.ndarray) -> np.ndarray:
    """Linear working space -> CIELAB (D65)."""
    xyz = apply_matrix(np.maximum(img, 0), RGB_TO_XYZ)
    wn = xy_to_xyz(*D65_XY).astype(np.float32)
    f = xyz / wn
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(f > eps, np.cbrt(f), (kappa * f + 16) / 116)
    lab = np.empty_like(f)
    lab[..., 0] = 116 * f[..., 1] - 16
    lab[..., 1] = 500 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200 * (f[..., 1] - f[..., 2])
    return lab


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB (D65) -> linear working space; colours outside of it get negative values."""
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 6 / 29, f ** 3, (116 * f - 16) / (24389 / 27))
    return apply_matrix(xyz * xy_to_xyz(*D65_XY).astype(np.float32), XYZ_TO_RGB)
