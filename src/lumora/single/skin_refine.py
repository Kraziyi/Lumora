"""Skin refinement: even rough, bumpy skin texture toward the face's own, pores kept.

yi 2026-12-28: commercial cleanup was hard to tell from the original at normal size. The
temple's raised bumps, the lit cheek's roughness and an uneven light/shade boundary stayed,
because heals leave dense bump fields and spots by an edge alone (on purpose) and
micro_dodge_burn only evens blotches between 2 % and 12 % of the face, coarser than bumps.

Inside the "skin" mask, in log luminance:

- the texture finer than SMALL of the face size (pores, a bump's sparkle and pit), where
  it is rougher than the face's typical texture, is scaled down toward it;
- the bumps' domes and small blotches, between SMALL and MID, are reduced by up to
  MID_MAX;
- colour finer than MID (red dots, a pit's pink rim) is faded by up to CHROMA_MAX toward
  the skin's colour around it; the skin's hue, a flush and the colour of shade stay.

Every blur is averaged per light level (as micro dodge & burn), so a step of light (the
shadow's edge beside the nose, the cheek's light/shade boundary) keeps its place, size
and hardness, with no glow beside it. Thin straight dark lines by the brows and the hair
(the brow's tail, short hair at the temple) are left as they are. Nothing moves. The
face's typical texture is a whole-image field, so a preview and tiles agree.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.single.dodge_burn import _nblur, _range_blur, face_size_px
from lumora.single.filters import _REGION, AnalysisDone, current_region, sample_resized
from lumora.single.stray_hair import _hessian_line

SMALL = 0.006  # of the face size: finer than a bump (pores, sparkle, pits)
MID = 0.02  # ... bumps' domes, small blotches
ROUGH = 0.02  # ... the neighbourhood whose texture is compared with the face's
MID_MAX = 0.85
CHROMA_MAX = 0.7  # small colour marks (red dots, a pit's pink rim) faded by up to this
HAIR_SIGMA = 1.2  # px: a hair's width
HAIR_STRENGTH = 0.5  # line strength (log2) somewhere along a hair
HAIR_LOW = 0.35  # ... all along it
HAIR_LENGTH = 0.015  # of the face size: shortest hair kept
HAIR_ELONGATION = 5.0
HAIR_NEAR = 0.06  # of the face size: hairs kept this close to the hair and brow masks
HOLE = 0.015  # ... holes in the skin mask filled (a bump's sparkle, a pit)


def refine_halo(masks: dict[str, np.ndarray] | None, full_w: int) -> float:
    fs = face_size_px(masks, full_w)
    if fs is None:
        return 0.0
    return (2 * (SMALL + MID) + 3 * ROUGH + 2 * HOLE + 4 * HAIR_LENGTH + 2 * HAIR_NEAR) * fs + 12


def _filled(skin: np.ndarray, face: np.ndarray, ly: np.ndarray, fs: float) -> np.ndarray:
    """The skin mask with its small holes filled: the brightest sparkle of a bump or a
    dark pit can fall out of the colour-based mask, and is exactly what needs evening.
    Only inside the face: nothing past the skin's outline is added."""
    k = 2 * max(1, round(HOLE * fs)) + 1
    closed = cv2.morphologyEx((skin > 0.5).astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # only holes brighter than the skin round them (a bump's sparkle): darker ones are
    # hair (the brow's tail, short hair at the temple), and stay out
    bright = ly >= _nblur(ly, skin, max(1.0, HOLE * fs))
    holes = cv2.GaussianBlur((closed.astype(bool) & bright & (face > 0.5)).astype(np.float32),
                             (0, 0), 1.0)
    return np.maximum(skin, holes * (face > 0.5))


def _bands(ly: np.ndarray, m: np.ndarray, fs: float
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fine (< SMALL), mid (SMALL..MID) and base, each blur averaged per light level so
    the lit and the shaded side of an edge of light never mix (no glow, no wider edge)."""
    guide = cv2.GaussianBlur(ly, (0, 0), max(0.6, SMALL * fs))
    base0 = _range_blur(ly, m, max(0.6, SMALL * fs), guide)
    base1 = _range_blur(ly, m, max(0.6, MID * fs), guide)
    return ly - base0, base0 - base1, base1


def _hair_lines(ly: np.ndarray, near_hair: np.ndarray, fs: float) -> np.ndarray:
    """0..1 on thin, straight dark lines: the brow's tail, short hair at the temple and
    the hairline, stubble, which the colour-based skin mask reaches over. They keep their
    contrast; dots (pores, pits) and curved valleys between bumps are not lines. Only by
    the hair and the brows (`near_hair`): on open skin a straight valley in rough lit
    texture would be kept as a dark crack in the evened skin."""
    strength, sign = _hessian_line(ly, HAIR_SIGMA)
    dark = np.where(sign > 0, strength, 0)
    line = (dark > HAIR_LOW).astype(np.uint8)  # hysteresis: a hair fades along its length
    n, lab, st, _ = cv2.connectedComponentsWithStats(line, 8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 6:
            continue
        x, y, w, h = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        sel = lab[y:y + h, x:x + w] == i
        if dark[y:y + h, x:x + w][sel].max() < HAIR_STRENGTH:
            continue
        ys, xs = np.nonzero(sel)
        ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
        length, width = 4 * np.sqrt(max(ev[1], 1e-6)), 4 * np.sqrt(max(ev[0], 1e-6))
        keep[i] = (length >= HAIR_LENGTH * fs and length >= HAIR_ELONGATION * width
                   and near_hair[y:y + h, x:x + w][sel].mean() > 0.5)
    hair = cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 1.0)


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
    ly = np.log2(np.maximum(luminance(img), 1e-6)).astype(np.float32)
    k = 2 * max(1, round(HAIR_NEAR * fs)) + 1
    hairy = np.maximum(get("brows") if "brows" in masks else 0,
                       get("hair") if "hair" in masks else 0)
    hairy = (np.asarray(hairy) > 0.3).astype(np.uint8) * np.ones((h, w), np.uint8)
    near_hair = cv2.dilate(hairy, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    keep = 1 - _hair_lines(ly, near_hair, fs)
    skin = _filled(get("skin"), get("face"), ly, fs) * keep
    fine, mid, base = _bands(ly, skin, fs)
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
