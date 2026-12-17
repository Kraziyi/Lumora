"""Semantic masks and depth for local adjustments (issue #124).

    ms = compute_masks(img)            # rules, or models when their weights are cached
    ms.masks["sky"], ms.masks["depth"] # H x W float32 in [0, 1]; depth: 0 near, 1 far
    ms.decided_by                      # {"sky": "rule" | "model", ...}

Masks are computed once on the whole image (models at low resolution, then an edge-aware
guided upsample) and handed to `render(..., masks=...)` as named masks, so tiled and whole
renders sample exactly the same values. Without the `[masks]` extra or downloaded weights
the rule fallback gives "sky" (top-connected smooth bright/blue region), "foreground"
(1 - sky) and "depth" (sky farthest, otherwise higher in the frame is farther).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb
from lumora.masks.portrait import PORTRAIT_NAMES, Face

# Names a plan may use. "depth" is continuous (0 near, 1 far); select ranges of it with
# `DepthRangeMask`. "subject" needs a model (SAM 2 / BiRefNet, shared with #118).
# Portrait names (lumora.masks.portrait) exist only when the photo has a face.
MASK_NAMES = ("sky", "water", "vegetation", "mountain", "foreground", "subject", "depth",
              *PORTRAIT_NAMES)
RULE_NAMES = ("sky", "foreground", "depth")

Backend = Literal["auto", "rule", "model"]


@dataclass
class MaskSet:
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    decided_by: dict[str, str] = field(default_factory=dict)
    faces: list[Face] = field(default_factory=list)
    face_detection: dict | None = None  # {"ran", "by", "found", "reason"} when asked

    @property
    def names(self) -> list[str]:
        return sorted(self.masks)


# ---- edge-aware upsampling -------------------------------------------------------------

def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_upsample(small: np.ndarray, guide: np.ndarray, r: int = 4,
                    eps: float = 1e-3) -> np.ndarray:
    """Fast guided filter (He & Sun 2015): fit `small` to the downscaled grey `guide`, then
    upsample the linear coefficients so edges follow the full-resolution guide."""
    h, w = guide.shape[:2]
    sh, sw = small.shape[:2]
    g_small = cv2.resize(guide, (sw, sh), interpolation=cv2.INTER_AREA)
    mi, mp = _box(g_small, r), _box(small, r)
    cov = _box(g_small * small, r) - mi * mp
    var = _box(g_small * g_small, r) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    a = cv2.resize(_box(a, r), (w, h), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(_box(b, r), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(a * guide + b, 0, 1).astype(np.float32)


def _small(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, side / max(h, w))
    if s >= 1:
        return np.asarray(img, np.float32)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def _smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


# ---- rule fallback ---------------------------------------------------------------------

def sky_rule(img: np.ndarray, side: int = 256) -> np.ndarray:
    """Sky as the smooth, bright or blue region connected to the top edge, at low res.

    Connected-from-the-top (a running minimum down each column) keeps a lake that mirrors
    the sky out of the mask as long as something (mountain, shore) separates them.
    """
    s = np.clip(_small(img, side), 0, None)
    y = linear_to_srgb(np.clip(luminance(s), 0, 1))
    blue = s[..., 2] / np.maximum(s.sum(axis=2), 1e-6)
    bright = _smoothstep(y / max(float(np.percentile(y, 99)), 1e-6), 0.55, 0.8)
    bluish = _smoothstep(blue, 0.33, 0.40)
    mean = cv2.blur(y, (5, 5))
    std = np.sqrt(np.maximum(cv2.blur(y * y, (5, 5)) - mean * mean, 0))
    smooth = 1 - _smoothstep(std / np.maximum(mean, 1e-3), 0.04, 0.12)
    score = cv2.GaussianBlur(np.maximum(bright, bluish) * smooth, (0, 0), 1.0)
    return np.minimum.accumulate(score, axis=0).astype(np.float32)


def depth_rule(sky: np.ndarray) -> np.ndarray:
    """Sky is farthest; below it, higher in the frame is farther."""
    h = sky.shape[0]
    rows = np.linspace(0.95, 0.0, h, dtype=np.float32)[:, None]
    return (sky + (1 - sky) * rows).astype(np.float32)


# ---- entry point -----------------------------------------------------------------------

def compute_masks(img: np.ndarray, names: Iterable[str] | None = None,
                  backend: Backend = "auto", faces: list[Face] | None = None) -> MaskSet:
    """Named masks for linear working-space `img`, at its resolution.

    backend: "rule" never loads a model; "model" downloads weights on first use (needs
    `lumora[masks]`); "auto" uses models whose weights are already cached, else rules.
    names: limit to these (default: everything the backends can give).
    faces: use these faces instead of detecting them (portrait masks).
    """
    from lumora.masks import models

    img = np.asarray(img, np.float32)
    want = set(names) if names is not None else set(MASK_NAMES)
    unknown = want - set(MASK_NAMES)
    if unknown:
        raise KeyError(f"unknown mask {sorted(unknown)}; available: {', '.join(MASK_NAMES)}")
    guide = linear_to_srgb(np.clip(luminance(img), 0, 1)).astype(np.float32)
    out = MaskSet()

    small: dict[str, np.ndarray] = {}
    if want & set(PORTRAIT_NAMES):
        out.masks.update(_portrait(img, want, backend, faces, out))
        want -= set(PORTRAIT_NAMES)
        if not want:
            return out
    if backend != "rule":
        for m in models.available(download=backend == "model"):
            if want & set(m.provides) - set(small):
                for k, v in m.predict(img).items():
                    if k in want and k not in small:
                        small[k] = v
                        out.decided_by[k] = "model"
        if backend == "model" and not small:
            raise RuntimeError("no mask model is available; install lumora[masks]")
    if "sky" not in small and want & {"sky", "foreground", "depth"}:
        small["sky"] = sky_rule(img)
        out.decided_by["sky"] = "rule"
    for k, v in small.items():
        out.masks[k] = guided_upsample(np.asarray(v, np.float32), guide)
    if want & {"foreground"} and "sky" in out.masks:
        out.masks["foreground"] = (1.0 - out.masks["sky"]).astype(np.float32)
        out.decided_by["foreground"] = out.decided_by["sky"]
    if "depth" in want and "depth" not in out.masks:
        out.masks["depth"] = depth_rule(out.masks["sky"])
        out.decided_by["depth"] = "rule"
    for k in list(out.masks):
        if k not in want and k not in PORTRAIT_NAMES:
            del out.masks[k]
            out.decided_by.pop(k, None)
    return out


def face_detection_info(by: str, found: int) -> dict:
    """Why a photo has (or has no) portrait masks, for tools and the AI (#183)."""
    if by == "disabled":
        reason = "face detection is off (backend 'rule')"
    elif by == "none":
        reason = ("the face detector's model is not downloaded; run compute_masks with "
                  "models: true (or backend 'model') once to fetch it (230 KB)")
    elif found == 0:
        reason = "no face found"
    else:
        reason = f"{found} face{'s' if found != 1 else ''} found"
    return {"ran": by not in ("none", "disabled"), "by": by, "found": found,
            "reason": reason}


def _portrait(img: np.ndarray, want: set[str], backend: Backend, faces: list[Face] | None,
              out: MaskSet) -> dict[str, np.ndarray]:
    from lumora.masks.portrait import detect_faces, portrait_masks

    if faces is None:
        faces, by = detect_faces(img, backend)
    else:
        by = "given"
    out.faces = list(faces)
    out.face_detection = face_detection_info(by, len(out.faces))
    if by in ("none", "disabled"):
        by = "rule"
    masks = portrait_masks(img, out.faces, tuple(k for k in PORTRAIT_NAMES if k in want))
    for k in masks:
        out.decided_by[k] = by
    return masks
