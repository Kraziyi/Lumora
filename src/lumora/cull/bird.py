"""How usable a photo of a bird is, measured on the bird itself (issue #119).

A keeper needs a sharp eye and a sharp body (owner, 2026-12-16), so both are measured at the
photo's own resolution, along with the share of the bird that is sharp, motion blur, blown
feathers and how large the bird is. Pose, gaze and wing position are for the model that sees
the head crops.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb
from lumora.cull.measure import _round, focus_map, focus_score, motion_blur
from lumora.masks.bird import Bird

SIDE = 1600  # the bird is measured at no more than this size
SHARP = 0.7  # focus_map ratio from which a part counts as sharp (a 1 px blur gives 0.8)
SOFT_BODY = 0.6  # body sharpness of a 1.5 px blur
WHITE_CLIP_PCT = 8.0  # of the bird, blown: feather detail is gone


def _region(img: np.ndarray, box, margin: float = 0.08):
    h, w = img.shape[:2]
    x, y, bw, bh = box
    x0, x1 = int(max(0, (x - margin * bw) * w)), int(np.ceil(min(1, x + (1 + margin) * bw) * w))
    y0, y1 = int(max(0, (y - margin * bh) * h)), int(np.ceil(min(1, y + (1 + margin) * bh) * h))
    return np.s_[y0:y1, x0:x1]


def bird_metrics(img: np.ndarray, bird: Bird) -> dict[str, Any]:
    """Measurements of `bird` in linear working-space `img` (best at full resolution).
    Sharpness as in lumora.cull.measure: 1.0+ crisp, 0.5 soft, 0.35 blurred, None = nothing
    to judge."""
    from lumora.masks.bird import bird_masks

    h, w = img.shape[:2]
    at = _region(img, bird.box)
    part = np.ascontiguousarray(img[at])
    ph, pw = part.shape[:2]
    masks = {k: np.ascontiguousarray(v[at]) for k, v in bird_masks(img, bird).items()}
    s = min(1.0, SIDE / max(ph, pw))
    if s < 1:
        size = (max(8, round(pw * s)), max(8, round(ph * s)))
        part = cv2.resize(part, size, interpolation=cv2.INTER_AREA)
        masks = {k: cv2.resize(v, size, interpolation=cv2.INTER_AREA) for k, v in masks.items()}
    y = linear_to_srgb(np.clip(luminance(part), 0, None).astype(np.float32)).astype(np.float32)
    m = masks["bird"]
    inside = cv2.erode((m > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    around = cv2.erode((m < 0.05).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    # the outline is sharp or soft with the background too: judge the plumage
    body = inside * (1 - masks["bird_head"]) if "bird_head" in masks else inside
    if body.sum() < 0.3 * inside.sum():  # a head portrait: the head is all there is
        body = inside

    out: dict[str, Any] = {
        "eye_visible": bird.eye is not None, "eye_sharpness": None, "head_sharpness": None,
        "body_sharpness": _round(_typical(y, body)),
        "background_sharpness": _round(_typical(y, around)),
        "subject_sharp_frac": round(_sharp_share(y, inside), 2),
        "motion": motion_blur(y, inside),
        "subject_frac": round(float(bird.mask.mean()) if bird.mask is not None
                              else bird.box[2] * bird.box[3], 4),
        "white_clip_pct": round(100 * float((part.max(axis=2) >= 0.99)[m > 0.5].mean()), 1)
        if (m > 0.5).any() else 0.0}
    if bird.eye is not None and bird.head is not None:
        side = max(h, w)
        hx, hy, hr = bird.head
        head = (hx - hr * side / w, hy - hr * side / h, 2 * hr * side / w, 2 * hr * side / h)
        cut = _region(img, head, 0.1)
        yh = linear_to_srgb(np.clip(luminance(np.ascontiguousarray(img[cut])), 0, None)
                            .astype(np.float32)).astype(np.float32)
        gy, gx = np.mgrid[0:yh.shape[0], 0:yh.shape[1]].astype(np.float32)
        ex, ey = bird.eye.x * w - cut[1].start, bird.eye.y * h - cut[0].start
        r = max(bird.eye.r * side, 2.0)
        d = np.hypot(gx - ex, gy - ey)
        out["head_sharpness"] = _round(focus_score(yh, (d < hr * side).astype(np.float32)))
        out["eye_sharpness"] = _round(_around(yh, ex, ey, r))
        out["catchlight"] = bool(yh[d < r].max(initial=0) - np.median(yh[d < r]) > 0.25)
    return out


def _around(y: np.ndarray, x: float, yc: float, r: float) -> float | None:
    """Sharpness of the eye and its rim. Little more than that is looked at, so that the
    background behind the head has no say."""
    k = 3.2 * r
    x0, y0 = int(max(0, x - k)), int(max(0, yc - k))
    y = np.ascontiguousarray(y[y0:int(yc + k) + 1, x0:int(x + k) + 1])
    x, yc, k = x - x0, yc - y0, 2.2 * r
    weight = np.zeros_like(y)
    weight[int(max(0, yc - k)):int(yc + k) + 1, int(max(0, x - k)):int(x + k) + 1] = 1
    tiles = int(np.clip(min(y.shape) / (1.1 * r), 6, 24))
    sharp, tex = focus_map(y, tiles)
    on = cv2.resize(weight, sharp.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5
    w = np.maximum(tex - 0.004, 0) * on
    return float(np.average(sharp, weights=w)) if w.sum() > 0 else None


def _typical(y: np.ndarray, inside: np.ndarray) -> float | None:
    """Sharpness of the usual textured part (not of the best one, as focus_score gives):
    one sharp row of feathers does not make a sharp body."""
    sharp, tex = focus_map(y, 20)
    on = (cv2.resize(inside, sharp.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5) & (
        tex > 0.004)
    return float(np.median(sharp[on])) if on.any() else None


def _sharp_share(y: np.ndarray, inside: np.ndarray) -> float:
    """Share of the textured parts of the bird that are sharp."""
    sharp, tex = focus_map(y, 20)
    on = (cv2.resize(inside, sharp.shape[::-1], interpolation=cv2.INTER_AREA) > 0.5) & (
        tex > 0.004)
    return float((sharp[on] >= SHARP).mean()) if on.any() else 0.0


def usable(b: dict[str, Any]) -> bool:
    """Not good enough to win a burst when another frame is: blown feathers or a soft body."""
    body = b["body_sharpness"]
    return b["white_clip_pct"] <= WHITE_CLIP_PCT and (body is None or body > SOFT_BODY)
