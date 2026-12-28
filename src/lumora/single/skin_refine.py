"""Skin refinement: even rough, bumpy skin texture toward the face's own, pores kept.

yi 2026-12-28: commercial cleanup was hard to tell from the original at normal size. The
temple's raised bumps, the lit cheek's roughness and an uneven light/shade boundary stayed,
because heals leave dense bump fields and spots by an edge alone (on purpose) and
micro_dodge_burn only evens blotches between 2 % and 12 % of the face, coarser than bumps.

Inside the "skin" mask, in log luminance:

- the texture finer than SMALL of the face size (pores, a bump's sparkle and pit) is taken
  against an edge-keeping base (a guided filter), so an edge of light stays in the base;
  where it is rougher than the face's typical texture it is scaled down toward it;
- the bumps' domes and small blotches, between SMALL and MID, on that same edge-keeping
  base, are reduced by up to MID_MAX.

- colour finer than MID (red dots, a pit's pink rim) is faded by up to CHROMA_MAX toward
  the skin's colour around it; the skin's hue, a flush and the colour of shade stay.

A step of light larger than about EDGE_LOG2 (the shadow's edge beside the nose, the
temple's light/shade boundary) is kept by the guided filter: its place and size stay,
a hard one may soften by about a pixel (on real faces that also evens a ragged
boundary, one of the things yi pointed out). Nothing moves. The face's typical
texture is a whole-image field, so a preview and tiles agree.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.single.dodge_burn import _box, _nblur, face_size_px
from lumora.single.filters import _REGION, AnalysisDone, current_region, sample_resized

SMALL = 0.006  # of the face size: finer than a bump (pores, sparkle, pits)
MID = 0.02  # ... bumps' domes, small blotches
ROUGH = 0.02  # ... the neighbourhood whose texture is compared with the face's
EDGE_LOG2 = 0.8  # a step of light this large (log2) is an edge, kept
MID_MAX = 0.85
CHROMA_MAX = 0.7  # small colour marks (red dots, a pit's pink rim) faded by up to this
HOLE = 0.015  # ... holes in the skin mask filled (a bump's sparkle, a pit)


def refine_halo(masks: dict[str, np.ndarray] | None, full_w: int) -> float:
    fs = face_size_px(masks, full_w)
    if fs is None:
        return 0.0
    return 2 * (SMALL + MID) * fs + 3 * ROUGH * fs + 2 * HOLE * fs + 8


def _guided(p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Self-guided filter (He et al. 2010): a box mean where `p` varies by less than
    sqrt(eps), keeping a larger step (an edge of light) where it steps more."""
    r = max(1, r)
    mp = _box(p, r)
    var = np.maximum(_box(p * p, r) - mp * mp, 0)
    a = var / (var + eps)
    return _box(a, r) * p + _box(mp - a * mp, r)


def _filled(skin: np.ndarray, face: np.ndarray, fs: float) -> np.ndarray:
    """The skin mask with its small holes filled: the brightest sparkle of a bump or a
    dark pit can fall out of the colour-based mask, and is exactly what needs evening.
    Only inside the face: nothing past the skin's outline is added."""
    k = 2 * max(1, round(HOLE * fs)) + 1
    closed = cv2.morphologyEx((skin > 0.5).astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    holes = cv2.GaussianBlur((closed & (face > 0.5)).astype(np.float32), (0, 0), 1.0)
    return np.maximum(skin, holes * (face > 0.5))


def _bands(ly: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = EDGE_LOG2 * EDGE_LOG2
    base0 = _guided(ly, round(SMALL * fs), eps)
    base1 = _guided(cv2.GaussianBlur(base0, (0, 0), 1.0), round(MID * fs), eps)
    return ly - base0, base0 - base1, base1


def apply_skin_refine(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                      amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    h, w = img.shape[:2]
    fs = face_size_px(masks, current_region(h, w).full_w)
    if fs is None or "skin" not in (masks or {}):
        warnings.warn("skin_refine skipped: needs the 'skin' and 'face' masks", stacklevel=3)
        return img
    def get(k):
        return np.clip(sample_resized(np.asarray(masks[k], np.float32), h, w), 0, 1)
    skin = _filled(get("skin"), get("face"), fs)
    ly = np.log2(np.maximum(luminance(img), 1e-6)).astype(np.float32)
    fine, mid, base = _bands(ly, fs)
    rms = np.sqrt(np.maximum(_nblur(fine * fine, skin, max(1.0, ROUGH * fs)), 0))
    reg = _REGION.get()
    typical = reg.fields.get("skin_refine") if reg is not None else None
    if typical is None:  # the face's typical texture: one number for the whole image
        sel = skin > 0.5
        typical = float(np.median(rms[sel])) if sel.any() else 0.0
        if reg is not None and reg.analysis:
            reg.fields["skin_refine"] = typical
            if reg.wanted <= reg.fields.keys():
                raise AnalysisDone
    gain = np.minimum(1.0, typical / np.maximum(rms, 1e-6)) ** amount
    new = base + (1 - MID_MAX * amount) * mid + fine * gain
    ev = (new - ly) * skin
    # colour finer than MID (a red dot, the pink rim of a pit) toward the skin's own colour
    # around it; the skin's hue and its larger shifts (flush, shade) stay
    lc = np.log2(np.maximum(img, 1e-6)).astype(np.float32) - ly[..., None]
    sig = max(0.6, MID * fs)
    near = np.stack([_nblur(lc[..., k], skin, sig) for k in range(3)], axis=-1)
    dc = (near - lc) * (CHROMA_MAX * amount) * skin[..., None]
    out = img * np.exp2(ev[..., None] + dc)
    # the colour step leaves the light as evened
    out *= (luminance(img) * np.exp2(ev) / np.maximum(luminance(out), 1e-9))[..., None]
    return out.astype(np.float32)
