"""Several frames of one view made into one picture (issue #129).

- `combine`: the mean (flowing water and clouds, like one long exposure), the maximum (light
  trails) or the median (passers-by disappear) of frames taken one after another;
- `paste_area`: an area from another frame or combination, joined with a Laplacian pyramid
  that reaches only a few pixels to either side of the edge.

Only frames of the same view: `align_to` refuses a frame that does not match the base.
Everything is linear light; a frame that has not moved is used untouched.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np

from lumora.multi.align import _gray8, warp_to

Combine = Literal["mean", "max", "median"]
MIN_MATCH = 0.25  # of the outlines; noise and other light lower it, another view is near 0
MAX_MOVE = 0.15  # of the long side
STILL_PX = 0.35  # smaller movement than this is not worth resampling the frame for
TILES = 12  # along the long side, to tell a moved camera from moving things
STANDS = 0.08  # share of the tiles that must fit better unmoved to say the camera stood still
STRIP = 128  # rows at a time for the median


class DifferentView(ValueError):
    """A frame does not show the same view as the base."""


def align_to(base: np.ndarray, frame: np.ndarray, name: str = "frame"
             ) -> tuple[np.ndarray, dict[str, float]]:
    """`frame` moved onto `base`, and how far it was off. Edges are compared, not
    brightness: the light may be another, the outlines of the scene stay."""
    mov = np.asarray(frame, np.float32)
    warp, info = same_view(base, mov, name)
    return (warp_to(base.shape[:2], mov, warp) if info["moved_px"] else mov), info


def same_view(base: np.ndarray, frame: np.ndarray, name: str = "frame"
              ) -> tuple[np.ndarray, dict[str, float]]:
    """2x3 shift and rotation from `base` to `frame` pixels; DifferentView when the two
    were not taken from the same position."""
    if frame.shape != base.shape:
        raise DifferentView(f"{name} has another size than the base frame")
    a, s = _edges(base)
    b, _ = _edges(frame)
    # stars turn with the sky: only what is left without them tells whether the camera moved
    p, q = _edges(base, dots=False)[0], _edges(frame, dots=False)[0]
    warp = _motion(p, q)
    h, w = a.shape

    def undo(e: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(e, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float32)
    moved = float(np.abs(corners @ warp.T - corners[:, :2]).max()) / s
    back = undo(b)
    stood = _stands(a, b, back) if moved > STILL_PX else None
    if moved > STILL_PX and not stood and _match(p, undo(q)) > _match(p, q) + 0.01:
        after = _match(a, back)
    else:
        after, moved = max(_match(a, b), stood or 0.0), 0.0
    if after < MIN_MATCH or moved > MAX_MOVE * max(base.shape[:2]):
        raise DifferentView(f"{name} does not show the same view as the base frame (match "
                            f"{after:.2f}); only frames from the same position can be blended")
    info = {"moved_px": round(moved, 2), "match": round(after, 3)}
    if not moved:
        return np.float32([[1, 0, 0], [0, 1, 0]]), info
    warp = warp.copy()
    warp[:, 2] /= s
    return warp, info


def _edges(img: np.ndarray, dots: bool = True) -> tuple[np.ndarray, float]:
    """Outlines, evened out over the picture so that dark parts count too. Without
    `dots` stars go first: they turn with the sky and would pull the scene along."""
    y, s = _gray8(np.asarray(img, np.float32))
    y = y if dots else cv2.medianBlur(y, 5)
    y = cv2.GaussianBlur(y.astype(np.float32), (0, 0), 1.2)
    e = np.hypot(cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1))
    return e / (cv2.GaussianBlur(e, (0, 0), max(y.shape) / 30) + 2.0), s


def _motion(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2x3 shift and rotation from `a` to `b` coordinates."""
    (dx, dy), _ = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    warp = np.float32([[1, 0, dx], [0, 1, dy]])
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    try:
        _, fine = cv2.findTransformECC(a, b, warp.copy(), cv2.MOTION_EUCLIDEAN, criteria,
                                       None, 5)
        return fine
    except cv2.error:
        return warp


def _match(a: np.ndarray, b: np.ndarray) -> float:
    """How well the outlines lie on each other (1 = the same)."""
    return _corr(a[8:-8, 8:-8], b[8:-8, 8:-8])


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    p, q = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(p @ q / max(float(np.linalg.norm(p) * np.linalg.norm(q)), 1e-9))


def _stands(a: np.ndarray, b: np.ndarray, back: np.ndarray) -> float | None:
    """How well the still part of the scene fits, when there is one: tiles that lie on each
    other already and would be moved off. Then something in the scene moved (stars, clouds),
    not the camera, which would take every part along. None without such a part."""
    n = max(16, max(a.shape) // TILES)
    still, total = [], 0
    for y in range(0, a.shape[0] - n + 1, n):
        for x in range(0, a.shape[1] - n + 1, n):
            t = np.s_[y:y + n, x:x + n]
            total += 1
            fit = _corr(a[t], b[t])
            if fit > 0.3 and fit > _corr(a[t], back[t]) + 0.02:
                still.append(fit)
    return float(np.median(still)) if len(still) >= max(2, STANDS * total) else None


def combine(frames: Sequence[np.ndarray], how: Combine) -> np.ndarray:
    """One float32 picture from aligned frames."""
    if how == "median":
        out = np.empty(frames[0].shape, np.float32)
        for y in range(0, out.shape[0], STRIP):
            out[y:y + STRIP] = np.median(
                np.stack([np.asarray(f[y:y + STRIP], np.float32) for f in frames]), axis=0)
        return out
    acc = np.array(frames[0], np.float32)
    for f in frames[1:]:
        if how == "max":
            np.maximum(acc, f, out=acc)
        else:
            acc += f
    return acc / len(frames) if how == "mean" else acc


def reach_px(shape: tuple[int, ...]) -> int:
    """How far to either side of an edge two frames are mixed."""
    return max(8, round(0.008 * max(shape[:2])))


def paste_area(base: np.ndarray, other: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """`other` where `mask` (H x W, 0..1) is, `base` elsewhere. Beyond `reach_px` of the edge
    every pixel is exactly its source's."""
    from lumora.multi.focus import blend_pyramid

    h, w = base.shape[:2]
    m = np.asarray(mask, np.float32)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    on = m > 0.5
    if on.all():
        return np.asarray(other, np.float32).copy()
    if not on.any():
        return np.asarray(base, np.float32).copy()
    r = reach_px(base.shape)
    levels = max(1, int(np.log2(r / 3)))
    mixed = blend_pyramid([np.asarray(base, np.float32), np.asarray(other, np.float32)],
                          np.stack([1 - m, m]), levels)
    edge = on.astype(np.uint8)
    away = np.where(on, cv2.distanceTransform(edge, cv2.DIST_L2, 5),
                    cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5))
    near = np.clip(2 * (1 - away / r), 0, 1)[..., None].astype(np.float32)
    own = np.where(on[..., None], other, base).astype(np.float32)
    return np.maximum(own + (mixed - own) * near, 0)
