"""Alignment of two frames on an area that does not move, checked by how well it fits.

Whole-frame ECC (multi/align.py) compares brightness everywhere, so moving stars, a lamp that
lights one frame or a person in one frame pull it off. Here small patches inside a mask are
matched one by one on detail whose local brightness and contrast are divided out, and one
shift + rotation + scale is fitted to them. Patches are split into two halves and each half
is tested against the fit of the other, so the reported residual is not the fit's own.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from lumora.core.color import luminance

WORK_SIDES = (512, 2048)  # long side when searching for the move, and when measuring it
SEARCH = 24  # px at working size around the current estimate
MIN_PEAK = 0.3  # correlation a patch needs
MIN_PEAK_RATIO = 1.2  # ... and how far it must stand above the next best position
MIN_PATCHES = 8
MIN_AGREE = 0.6  # share of the patches that must lie within 1 px (working size) of the fit


@dataclass(frozen=True)
class PatchAlignment:
    """`warp`: 2x3, reference coordinates -> frame coordinates (as ecc_affine). Distances are
    in pixels of the full image; a patch agrees when it lies within 1 px at working size."""

    warp: np.ndarray
    ok: bool
    reason: str = ""
    residual_px: float = float("nan")  # median miss of patches the fit did not use
    agree_pct: float = 0.0
    patches: int = 0  # patches with a clear match

    @property
    def scale(self) -> float:
        return float(np.sqrt(abs(np.linalg.det(self.warp[:, :2]))))


def _detail(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Band-passed luminance divided by its local strength: the same texture gives the same
    values under different light, exposure and moderate defocus."""
    y = luminance(img)
    if y.shape != size:
        y = cv2.resize(y, size[::-1], interpolation=cv2.INTER_AREA)
    y = np.sqrt(np.clip(y, 0, None)).astype(np.float32)
    band = cv2.GaussianBlur(y, (0, 0), 1.5) - cv2.GaussianBlur(y, (0, 0), 6)
    strength = np.sqrt(cv2.GaussianBlur(band * band, (0, 0), 12))
    return band / (strength + 0.5 * float(np.median(strength)) + 1e-5)


def _vertex(a: float, b: float, c: float) -> float:
    """Sub-pixel position of the peak through three neighbouring values."""
    d = a - 2 * b + c
    return 0.0 if d >= 0 else 0.5 * (a - c) / d


def _match(ref: np.ndarray, mov: np.ndarray, mask: np.ndarray, warp: np.ndarray, size: int,
           step: int, search: int) -> np.ndarray:
    """Patches with a clear match, one row each: x, y in ref, x, y in mov, checkerboard half.
    `warp` is the current estimate; matches are searched +-`search` px around it."""
    h, w = ref.shape
    near = cv2.warpAffine(mov, warp.astype(np.float32), (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    near = cv2.copyMakeBorder(near, *[search] * 4, cv2.BORDER_CONSTANT, value=0)
    half = size // 2
    rows = []
    for i, y0 in enumerate(range(0, h - size + 1, step)):
        for j, x0 in enumerate(range(0, w - size + 1, step)):
            if mask[y0:y0 + size, x0:x0 + size].min() < 0.5:
                continue
            patch = ref[y0:y0 + size, x0:x0 + size]
            if float(patch.std()) < 1e-3:
                continue
            c = cv2.matchTemplate(near[y0:y0 + size + 2 * search, x0:x0 + size + 2 * search],
                                  patch, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (px, py) = cv2.minMaxLoc(c)
            if peak < MIN_PEAK or not (0 < px < 2 * search and 0 < py < 2 * search):
                continue
            x = x0 + half + px - search + _vertex(*c[py, px - 1:px + 2])
            y = y0 + half + py - search + _vertex(*c[py - 1:py + 2, px])
            c[max(py - 4, 0):py + 5, max(px - 4, 0):px + 5] = -1
            if peak < MIN_PEAK_RATIO * float(c.max()):
                continue
            rows.append((x0 + half, y0 + half, *(warp @ (x, y, 1.0)), (i + j) % 2))
    return np.array(rows, np.float64).reshape(-1, 5)


def _fit(p: np.ndarray) -> np.ndarray:
    """Shift + rotation + scale through matched points, outliers weighted down."""
    x, y, u, v = p[:, :4].T
    one, zero = np.ones_like(x), np.zeros_like(x)
    a = np.concatenate([np.stack([x, -y, one, zero], 1), np.stack([y, x, zero, one], 1)])
    b = np.concatenate([u, v])
    miss = np.hypot(u - x - np.median(u - x), v - y - np.median(v - y))
    m = np.eye(2, 3)
    for _ in range(30):
        s = max(2 * 1.48 * float(np.median(miss)), 0.1)
        wt = np.tile(1 / (1 + (miss / s) ** 2), 2)  # sqrt of the Geman-McClure weight
        (c, d, tx, ty), *_ = np.linalg.lstsq(a * wt[:, None], b * wt, rcond=None)
        m = np.array([[c, -d, tx], [d, c, ty]])
        miss = _miss(m, p)
    return m


def _miss(warp: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = p[:, :2] @ warp[:, :2].T + warp[:, 2]
    return np.hypot(q[:, 0] - p[:, 2], q[:, 1] - p[:, 3])


def _resized(warp: np.ndarray, f: float) -> np.ndarray:
    """The same warp for images `f` times as large (pixel centres at integer + 0.5)."""
    out = warp.copy()
    c = np.array([0.5, 0.5])
    turned = warp[:, :2] @ c
    out[:, 2] = f * (warp[:, 2] + c - turned) - c + turned
    return out


def align_patches(ref: np.ndarray, mov: np.ndarray, mask: np.ndarray) -> PatchAlignment:
    """Align `mov` onto `ref` using only the white area of `mask` (H x W, 0..1)."""
    h, w = ref.shape[:2]
    warp, at = np.eye(2, 3), 1.0  # `at`: the size the warp is for, relative to the full image
    p = np.zeros((0, 5))
    for level, side in enumerate(WORK_SIDES):
        s = min(1.0, side / max(h, w))
        size = (max(1, round(h * s)), max(1, round(w * s)))
        r, m = _detail(ref, size), _detail(mov, size)
        area = cv2.resize(mask.astype(np.float32), size[::-1], interpolation=cv2.INTER_AREA)
        patch = max(16, min(64, min(size) // 8) // 2 * 2)
        warp, at = _resized(warp, s / at), s
        coarse = level == 0
        # Coarse: overlapping patches. Fine: separate patches, twice. The search stays wide to
        # the end: patches that moved differently must be found and counted against the fit,
        # not drop out of it.
        for step in ((patch // 2,) if coarse else (patch, patch)):
            p = _match(r, m, area, warp, patch, step, SEARCH)
            if len(p) < MIN_PATCHES:
                return PatchAlignment(_resized(warp, 1 / at), False, patches=len(p),
                                      reason=f"only {len(p)} patches in the area match "
                                             f"(at least {MIN_PATCHES} needed)")
            warp = _fit(p)
    halves = [p[p[:, 4] == k] for k in (0, 1)]
    if min(map(len, halves)) < MIN_PATCHES // 2:
        return PatchAlignment(_resized(warp, 1 / at), False, patches=len(p),
                              reason=f"the {len(p)} matching patches are too few to check the fit")
    miss = np.concatenate([_miss(_fit(a), b) for a, b in (halves, halves[::-1])])
    residual, agree = float(np.median(miss)) / at, float((miss < 1).mean())
    ok = agree >= MIN_AGREE
    reason = "" if ok else (
        f"only {100 * agree:.0f} % of {len(p)} patches agree on one move, median miss "
        f"{residual:.1f} px (the camera moved, or the area contains things that did)")
    return PatchAlignment(_resized(warp, 1 / at), ok, reason, round(residual, 3),
                          round(100 * agree, 1), len(p))
