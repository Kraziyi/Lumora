"""Image-quality metrics for comparing a Lumora render with a reference rendering.

All inputs are display-referred sRGB float32 in [0, 1], H x W x 3. References (Lightroom
exports, darktable renders) may be cropped, straightened or resized relative to our render,
so `align` first maps our render into the reference frame with a similarity transform.
Pure NumPy + OpenCV, deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK_SIDE = 1024


def resize_long(img: np.ndarray, side: int = WORK_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    s = side / max(h, w)
    if abs(s - 1) < 1e-6:
        return img
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def srgb_to_lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)


def _gray_u8(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)


@dataclass
class Alignment:
    image: np.ndarray  # ours, warped into the reference frame
    valid: np.ndarray  # bool H x W, pixels covered by our render
    method: str  # "resize", "similarity" or "none"
    inliers: int = 0


def align(ours: np.ndarray, ref: np.ndarray) -> Alignment:
    """Map `ours` onto `ref`'s pixel grid.

    ORB features + RANSAC similarity transform (rotation, uniform scale, translation),
    which covers crops, also crops that keep the aspect ratio, and straightening. When
    matching fails (featureless frames such as a sun or moon on black) and the aspect
    ratios agree within 1%, falls back to a plain resize; otherwise to method "none".
    """
    rh, rw = ref.shape[:2]
    oh, ow = ours.shape[:2]
    al = _align_features(ours, ref)
    if al.method == "none" and abs(ow / oh - rw / rh) / (rw / rh) < 0.01:
        return Alignment(cv2.resize(ours, (rw, rh), interpolation=cv2.INTER_AREA),
                         np.ones((rh, rw), bool), "resize")
    return al


def _align_features(ours: np.ndarray, ref: np.ndarray) -> Alignment:
    rh, rw = ref.shape[:2]
    oh, ow = ours.shape[:2]
    orb = cv2.ORB_create(4000)
    ko, do = orb.detectAndCompute(_gray_u8(ours), None)
    kr, dr = orb.detectAndCompute(_gray_u8(ref), None)
    if do is None or dr is None or len(ko) < 10 or len(kr) < 10:
        return Alignment(ours, np.zeros((rh, rw), bool), "none")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(do, dr)
    if len(matches) < 10:
        return Alignment(ours, np.zeros((rh, rw), bool), "none")
    src = np.float32([ko[m.queryIdx].pt for m in matches])
    dst = np.float32([kr[m.trainIdx].pt for m in matches])
    m, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                         ransacReprojThreshold=3.0, maxIters=5000)
    n = int(inl.sum()) if inl is not None else 0
    if m is None or n < 12:
        return Alignment(ours, np.zeros((rh, rw), bool), "none", n)
    warped = cv2.warpAffine(ours, m, (rw, rh), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cover = cv2.warpAffine(np.ones((oh, ow), np.uint8), m, (rw, rh),
                           flags=cv2.INTER_NEAREST, borderValue=0)
    valid = cv2.erode(cover, np.ones((5, 5), np.uint8)).astype(bool)
    return Alignment(warped, valid, "similarity", n)


def ssim_luma(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Mean SSIM on L*/100 with an 11px Gaussian window (Wang et al. 2004 constants)."""
    x = srgb_to_lab(a)[..., 0].astype(np.float64) / 100
    y = srgb_to_lab(b)[..., 0].astype(np.float64) / 100
    c1, c2 = 0.01**2, 0.03**2

    def blur(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    mx, my = blur(x), blur(y)
    sxx = blur(x * x) - mx * mx
    syy = blur(y * y) - my * my
    sxy = blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(s[valid].mean() if valid is not None else s.mean())


def _wasserstein_1d(a: np.ndarray, b: np.ndarray, lo: float, hi: float, bins: int = 256) -> float:
    ha, edges = np.histogram(a, bins, (lo, hi))
    hb, _ = np.histogram(b, bins, (lo, hi))
    ca = np.cumsum(ha) / max(ha.sum(), 1)
    cb = np.cumsum(hb) / max(hb.sum(), 1)
    return float(np.abs(ca - cb).sum() * (edges[1] - edges[0]))


def stats(img: np.ndarray) -> dict[str, float]:
    """No-reference statistics of a display-referred image."""
    lab = srgb_to_lab(img)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    return {
        "mean_L": float(lab[..., 0].mean()),
        "p01_L": float(np.percentile(lab[..., 0], 1)),
        "p99_L": float(np.percentile(lab[..., 0], 99)),
        "mean_chroma": float(chroma.mean()),
        "clipped_pct": float((img >= 0.999).any(-1).mean() * 100),
        "crushed_pct": float((lab[..., 0] < 1.0).mean() * 100),
    }


def compare(ours: np.ndarray, ref: np.ndarray) -> dict[str, float | str | int]:
    """Full-reference metrics of `ours` against `ref` (both display sRGB, any size)."""
    ours = resize_long(ours)
    ref = resize_long(ref)
    al = align(ours, ref)
    lo, lr = srgb_to_lab(ours), srgb_to_lab(ref)
    out: dict[str, float | str | int] = {
        "align": al.method,
        "align_inliers": al.inliers,
        # Distribution distances need no alignment.
        "hist_L_emd": _wasserstein_1d(lo[..., 0], lr[..., 0], 0, 100),
        "hist_a_emd": _wasserstein_1d(lo[..., 1], lr[..., 1], -128, 128),
        "hist_b_emd": _wasserstein_1d(lo[..., 2], lr[..., 2], -128, 128),
        "mean_L_diff": float(lo[..., 0].mean() - lr[..., 0].mean()),
        "mean_chroma_diff": float(np.hypot(lo[..., 1], lo[..., 2]).mean()
                                  - np.hypot(lr[..., 1], lr[..., 2]).mean()),
    }
    if al.method != "none" and al.valid.mean() > 0.2:
        la = srgb_to_lab(al.image)
        de = np.linalg.norm(la - lr, axis=-1)[al.valid]
        out.update({
            "coverage": float(al.valid.mean()),
            "deltaE76_mean": float(de.mean()),
            "deltaE76_p95": float(np.percentile(de, 95)),
            "ssim_L": ssim_luma(al.image, ref, al.valid),
        })
    return out


def side_by_side(images: list[np.ndarray], height: int = 720) -> np.ndarray:
    tiles = []
    for im in images:
        h, w = im.shape[:2]
        tiles.append(cv2.resize(np.clip(im, 0, 1), (max(1, round(w * height / h)), height),
                                interpolation=cv2.INTER_AREA))
    gap = np.ones((height, 8, 3), np.float32)
    parts = [tiles[0]]
    for t in tiles[1:]:
        parts += [gap, t]
    return np.hstack(parts)
