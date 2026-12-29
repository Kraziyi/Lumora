"""Semantic masks and depth for local adjustments (issue #124).

    ms = compute_masks(img)            # rules, or models when their weights are cached
    ms.masks["sky"], ms.masks["depth"] # H x W float32 in [0, 1]; depth: 0 near, 1 far
    ms.decided_by                      # {"sky": "rule" | "model", ...}

Masks are computed once on the whole image (models at low resolution, then an edge-aware
guided upsample) and handed to `render(..., masks=...)` as named masks, so tiled and whole
renders sample exactly the same values. Without the `[masks]` extra or downloaded weights
the rule fallback gives "sky" (lumora.masks.sky), "foreground" (1 - sky) and "depth" (sky
farthest, otherwise higher in the frame is farther). A photo without sky has neither "sky"
nor "foreground". A night sky with the Milky Way has "milky_way": its star clouds without
the dust lanes (lumora.masks.milky_way). A photo with a bird has "bird", "background" and,
when its eye was found, "bird_head" and "bird_eye" (lumora.masks.bird). "subject" is the main
object a detector finds (lumora.masks.objects); any other area is cut out by pointing at it
(lumora.masks.segment).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb
from lumora.masks.bird import BIRD_NAMES, Bird, bird_masks, detect_birds
from lumora.masks.milky_way import milky_way_mask
from lumora.masks.portrait import PORTRAIT_NAMES, Face
from lumora.masks.sky import sky_model, sky_rule, without_ground

# Names a plan may use. "depth" is continuous (0 near, 1 far); select ranges of it with
# `DepthRangeMask`. "subject" needs the object detector's weights.
# Portrait names (lumora.masks.portrait) exist only when the photo has a face.
MASK_NAMES = ("sky", "water", "vegetation", "mountain", "foreground", "subject", "depth",
              "milky_way", *BIRD_NAMES, *PORTRAIT_NAMES)
RULE_NAMES = ("sky", "foreground", "depth", "milky_way")

Backend = Literal["auto", "rule", "model"]


@dataclass
class MaskSet:
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    decided_by: dict[str, str] = field(default_factory=dict)
    faces: list[Face] = field(default_factory=list)
    birds: list[Bird] = field(default_factory=list)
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


# ---- rule fallback ---------------------------------------------------------------------

def depth_rule(sky: np.ndarray) -> np.ndarray:
    """Sky is farthest; below it, higher in the frame is farther."""
    h = sky.shape[0]
    rows = np.linspace(0.95, 0.0, h, dtype=np.float32)[:, None]
    return (sky + (1 - sky) * rows).astype(np.float32)


# ---- entry point -----------------------------------------------------------------------

def compute_masks(img: np.ndarray, names: Iterable[str] | None = None,
                  backend: Backend = "auto", faces: list[Face] | None = None,
                  birds: list[Bird] | None = None) -> MaskSet:
    """Named masks for linear working-space `img`, at its resolution.

    backend: "rule" never loads a model; "model" downloads weights on first use (needs
    `lumora[masks]`); "auto" uses models whose weights are already cached, else rules.
    names: limit to these (default: everything the backends can give).
    faces: use these faces instead of detecting them (portrait masks); birds: the same.
    """
    from lumora.masks import segment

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
        # "background" is shared with birds: the person's background wins when a face gave
        # one, otherwise a bird may still provide it
        want -= set(PORTRAIT_NAMES) - ({"background"} - set(out.masks))
        if not want:
            return out
    if backend != "rule":
        for m in _models(backend == "model"):
            if want & set(m.provides) - set(small):
                for k, v in m.predict(img).items():
                    if k in want and k not in small:
                        small[k] = v
                        out.decided_by[k] = "model"
    if "sky" not in small and want & set(RULE_NAMES):
        cut = None
        if backend == "model":
            segment.download()
        if backend != "rule" and segment.ready():
            cut = sky_model(img)
            out.decided_by["sky"] = "model"
        if cut is not None:
            out.masks["sky"] = cut
        else:
            small["sky"] = sky_rule(img)
            out.decided_by["sky"] = "rule"
    objects: tuple[list, str] = ([], "none")
    need_subject = "subject" in want and "subject" not in small
    if need_subject or (want & set(BIRD_NAMES) and birds is None):
        from lumora.masks.objects import detect_objects

        objects = detect_objects(img, backend)
    if want & set(BIRD_NAMES):
        if birds is None:
            birds, by = detect_birds(img, backend, found=objects)
            birds = birds if by == "model" else []  # a guess is no reason to offer "bird"
        if birds:
            out.birds = birds
            for k, v in bird_masks(img, birds[0]).items():
                if k in want:
                    out.masks[k], out.decided_by[k] = v, "model"
    if need_subject:
        cut = _subject(img, backend, objects[0], out.birds)
        if cut is not None:
            out.masks["subject"] = cut
            out.decided_by["subject"] = "model"
    for k, v in small.items():
        out.masks[k] = guided_upsample(np.asarray(v, np.float32), guide)
    if "sky" in out.masks:
        out.masks["sky"] = without_ground(out.masks["sky"], img)
    no_sky = "sky" in out.masks and not (out.masks["sky"] > 0.5).any()
    if no_sky:
        out.masks["sky"][:] = 0
    if want & {"foreground"} and "sky" in out.masks:
        out.masks["foreground"] = (1.0 - out.masks["sky"]).astype(np.float32)
        out.decided_by["foreground"] = out.decided_by["sky"]
    if "depth" in want and "depth" not in out.masks:
        out.masks["depth"] = depth_rule(out.masks["sky"])
        out.decided_by["depth"] = "rule"
    if "milky_way" in want and "sky" in out.masks and not no_sky:
        band = milky_way_mask(img, out.masks["sky"])
        if band is not None:
            out.masks["milky_way"], out.decided_by["milky_way"] = band, "rule"
    if no_sky and names is None:  # nothing to offer as a target
        want -= {"sky", "foreground"}
    for k in list(out.masks):
        if k not in want and k not in PORTRAIT_NAMES:
            del out.masks[k]
            out.decided_by.pop(k, None)
    return out


def _models(download: bool) -> list:
    from lumora.masks import models

    try:
        return models.available(download=download)
    except OSError as e:  # one unreachable server must not cost the other masks
        warnings.warn(f"a mask model could not be downloaded: {e}", stacklevel=3)
        return models.available()


def _subject(img: np.ndarray, backend: Backend, objs: list, birds: list[Bird]
             ) -> np.ndarray | None:
    from lumora.masks.objects import main_subject, object_mask

    best = main_subject([o for o in objs if o.score >= 0.5 and o.area >= 0.01])
    if best is None:
        return None
    for b in birds:
        if b.box == best.box and b.mask is not None:
            return b.mask.copy()
    return object_mask(img, best.box, backend)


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
