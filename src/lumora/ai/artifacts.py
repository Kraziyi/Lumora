"""Damage an edit can do, measured against the picture it started from (issue #32).

Both pictures are sRGB display values (0..1) of the same framing. What the edit did on
purpose, a new brightness for each old brightness, is estimated first and taken out; what is
left near edges and in smooth areas is damage:

- `halo`: a bright rim on the bright side of edges and a dark one on the dark side
  (clarity, dehaze, or a mask that misses the skyline), in display levels (0..255);
- `banding_pct`: share of smooth areas crossed by visible steps;
- `noise_gain`: how many times grainier smooth areas became;
- `cast`: how far near-neutral tones moved in CIELAB (a, b), for the AI to judge.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

SIDE = 1024
_EDGE = 0.12  # lightness step (0..1) that counts as a strong edge
_MIN_EDGE_PX = 200


def _light(d: np.ndarray) -> np.ndarray:
    return (d @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.float32)


def _purposeful(a: np.ndarray, b: np.ndarray, bins: int = 48) -> np.ndarray:
    """`b` predicted from `a` by one tone curve, fitted for each part of the picture (local
    adjustments differ between sky and land)."""
    h, w = a.shape
    idx = np.clip((a * bins).astype(int), 0, bins - 1)
    out, total = np.zeros_like(a), np.zeros_like(a)
    n = 3
    for i in range(n):  # overlapping horizontal bands: sky, middle, land
        cy = (i + 0.5) / n
        wy = np.clip(1 - np.abs((np.arange(h, dtype=np.float32) + 0.5) / h - cy) * n, 0, 1)
        if i == 0:
            wy[: int(cy * h)] = 1
        if i == n - 1:
            wy[int(cy * h):] = 1
        rows = wy > 0
        k = idx[rows].ravel()
        ww = np.repeat(wy[rows], w)
        cnt = np.bincount(k, ww, bins)
        mean = np.bincount(k, ww * b[rows].ravel(), bins)
        have = cnt > 0.0005 * h * w / n
        if not have.any():
            have = cnt > 0
        centres = (np.arange(bins) + 0.5) / bins
        curve = np.interp(a, centres[have], (mean[have] / cnt[have])).astype(np.float32)
        out += curve * wy[:, None]
        total += wy[:, None]
    return out / np.maximum(total, 1e-6)


def halo_map(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rim strength per pixel, where strong edges are close). Positive rims only."""
    a, b = _light(before), _light(after)
    diag = float(np.hypot(*a.shape))
    r = max(2, int(round(0.004 * diag)))
    left = b - _purposeful(a, b)
    left -= cv2.GaussianBlur(left, (0, 0), 6 * r)  # slow differences are local grading
    soft = cv2.GaussianBlur(a, (0, 0), r / 2)
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    hi, lo = cv2.dilate(soft, k), cv2.erode(soft, k)
    near = (hi - lo) > _EDGE
    side = np.where(soft > (hi + lo) / 2, 1.0, -1.0).astype(np.float32)
    flat = np.abs(a - soft) < 0.03  # not on the edge itself
    rim = cv2.GaussianBlur(left, (0, 0), r / 2) * side
    return np.where(near & flat, np.maximum(rim, 0), 0), near & flat


def _smooth(a: np.ndarray) -> np.ndarray:
    """Areas without detail, such as sky."""
    g = cv2.GaussianBlur(a, (0, 0), 2.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(g, cv2.CV_32F, 0, 1,
                                                                    scale=1 / 8)
    calm = (np.hypot(gx, gy) < 0.004).astype(np.uint8)
    return cv2.erode(calm, np.ones((15, 15), np.uint8)) > 0


def _steps(y: np.ndarray, calm: np.ndarray) -> float:
    """Share (%) of smooth pixels at a contour: flat on both sides, a jump between."""
    if calm.sum() < 2000:
        return 0.0
    out = 0.0
    q = np.round(y * 255) / 255
    for img, c in ((q, calm), (q.T, calm.T)):
        run = cv2.blur(np.ascontiguousarray(img, np.float32), (1, 5))  # along the contour
        jump = np.abs(run[:, 6:] - run[:, :-6])
        flat = (np.abs(run[:, 2:-4] - run[:, :-6]) < 0.2 / 255) & (
            np.abs(run[:, 6:] - run[:, 4:-2]) < 0.2 / 255)
        out += float(((jump > 1.6 / 255) & flat & c[:, 3:-3]).sum()) / float(calm.sum())
    return 100 * out


def _grain(y: np.ndarray, calm: np.ndarray) -> float:
    d = y - cv2.GaussianBlur(y, (0, 0), 1.0)
    return float(np.median(np.abs(d[calm]))) * 1.4826 * 255


def artifact_metrics(before: np.ndarray, after: np.ndarray) -> dict[str, Any]:
    """Measure `after` against `before` (same size). Empty when the sizes differ."""
    if before.shape != after.shape:
        return {}
    from lumora.core.color import rgb_to_lab, srgb_to_work
    from lumora.core.image import srgb_to_linear

    before, after = (np.clip(np.asarray(x, np.float32), 0, 1) for x in (before, after))
    a, b = _light(before), _light(after)
    m: dict[str, Any] = {}
    rim, near = halo_map(before, after)
    if near.sum() >= _MIN_EDGE_PX:
        m["halo"] = round(float(np.percentile(rim[near], 90)) * 255, 1)
    calm = _smooth(a)
    if calm.sum() >= 2000:
        m["banding_pct"] = round(max(0.0, _steps(b, calm) - _steps(a, calm)), 2)
        slope = max(0.3, float(np.median(np.abs(b[calm]) / np.maximum(a[calm], 0.02))))
        m["noise_gain"] = round((_grain(b, calm) + 0.3) / (_grain(a, calm) * min(slope, 3) + 0.3),
                                2)
    la, lb = (rgb_to_lab(srgb_to_work(srgb_to_linear(x))) for x in (before, after))
    neutral = (np.hypot(la[..., 1], la[..., 2]) < 6) & (la[..., 0] > 20) & (la[..., 0] < 95)
    if neutral.mean() > 0.02:
        m["cast"] = [round(float(np.median(lb[..., i][neutral] - la[..., i][neutral])), 1)
                     for i in (1, 2)]
    return m
