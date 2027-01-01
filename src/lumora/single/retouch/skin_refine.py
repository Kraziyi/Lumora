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
- raised bumps' bright domes (compact bright blobs about DOME across), however bright,
  are lowered toward the skin round them by up to DOME_MAX;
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
from lumora.single.filters import _REGION, AnalysisDone, current_region, sample_resized
from lumora.single.retouch.face import (
    _nblur,
    _part_cuts,
    _range_blur,
    _surfaces,
    face_size_px,
    outline_of,
    sharp_guide,
)
from lumora.single.retouch.step import RetouchStep
from lumora.single.stray_hair import _hessian_line

SMALL = 0.006  # of the face size: finer than a bump (pores, sparkle, pits)
MID = 0.02  # ... bumps' domes, small blotches
ROUGH = 0.02  # ... the neighbourhood whose texture is compared with the face's
MID_MAX = 0.85
ROUGH_OK = 1.15  # texture up to this much over the face's typical counts as even
CHROMA_MAX = 0.7  # small colour marks (red dots, a pit's pink rim) faded by up to this
DOME = 0.008  # of the face size: a raised bump's dome
DOME_AROUND = 0.03  # ... the skin round it
DOME_CURVE = 0.05  # scale-normalised curvature (log2) of a clear dome
DOME_LIFT = 0.3  # log2: a dome this far above the skin round it counts fully
DOME_MAX = 0.9
DENT_SHARE = 0.6  # ... of that for a dark dent (a bump's shaded flank, a pit)
HAIR_SIGMA = 1.2  # px: a hair's width
HAIR_STRENGTH = 0.5  # line strength (log2) somewhere along a hair
HAIR_LOW = 0.35  # ... all along it
BROW_HAIR_STRENGTH = 0.2  # ... by the brows, where a faint tail hair runs on
BROW_HAIR_LOW = 0.12
HAIR_LENGTH = 0.015  # of the face size: shortest hair kept
HAIR_ELONGATION = 3.0  # a broken faint hair is only a few times longer than wide
HAIR_AREA = 4  # px: the smallest piece of a hair
HAIR_NEAR = 0.06  # of the face size: hairs kept this close to the hair and brow masks
HOLE = 0.015  # ... holes in the skin mask filled (a bump's sparkle, a pit)


def refine_halo(masks: dict[str, np.ndarray] | None, full_w: int) -> float:
    fs = face_size_px(masks, full_w)
    if fs is None:
        return 0.0
    return (2 * (SMALL + MID) + 3 * ROUGH + 2 * HOLE + 4 * HAIR_LENGTH + 2 * HAIR_NEAR
            + 7 * DOME_AROUND) * fs + 12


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


def _pblur(x: np.ndarray, m: np.ndarray, sig: float, parts: np.ndarray | None) -> np.ndarray:
    """`_nblur` within each surface of `parts` (`_surfaces`)."""
    if parts is None:
        return _nblur(x, m, sig)
    out = np.zeros_like(x)
    for j, cut in _part_cuts(parts, int(np.ceil(4 * sig)) + 2):  # the Gaussian's reach
        on = parts[cut] == j
        out[cut] += on * _nblur(x[cut], m[cut] * on, sig)
    return out


def _bands(ly: np.ndarray, m: np.ndarray, fs: float, parts: np.ndarray | None = None
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fine (< SMALL), mid (SMALL..MID) and base, each blur averaged per light level so
    the lit and the shaded side of an edge of light never mix (no glow, no wider edge)."""
    sg = max(0.6, SMALL * fs)
    guide = sharp_guide(ly, cv2.GaussianBlur(ly, (0, 0), sg), sg, fs)
    base0 = _range_blur(ly, m, max(0.6, SMALL * fs), guide, parts=parts)
    base1 = _range_blur(ly, m, max(0.6, MID * fs), guide, parts=parts)
    return ly - base0, base0 - base1, base1


def _hair_lines(ly: np.ndarray, near_hair: np.ndarray, fs: float,
                body: np.ndarray | None = None, by_brow: np.ndarray | None = None
                ) -> np.ndarray:
    """0..1 on thin, straight dark lines: the brow's tail, short hair at the temple and
    the hairline, stubble, which the colour-based skin mask reaches over. They keep their
    contrast; dots (pores, pits) and curved valleys between bumps are not lines. Only by
    the hair and the brows (`near_hair`): on open skin a straight valley in rough lit
    texture would be kept as a dark crack in the evened skin."""
    strength, sign = _hessian_line(ly, HAIR_SIGMA)
    dark = np.where(sign > 0, strength, 0)
    # by the brows (`by_brow`) fainter hairs count too: the brow's thinning tail (Mac
    # round 5, 9369), where nothing else on the skin is a long straight dark line
    faint = np.zeros(ly.shape, bool) if by_brow is None else by_brow.astype(bool)
    low = np.where(faint, BROW_HAIR_LOW, HAIR_LOW)
    line = (dark > low).astype(np.uint8)  # hysteresis: a hair fades along its length
    if body is not None:  # strands leaving the brow or the hair are cut off from their mass
        line[body] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(line, 8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < HAIR_AREA:
            continue
        x, y, w, h = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        sel = lab[y:y + h, x:x + w] == i
        need = BROW_HAIR_STRENGTH if faint[y:y + h, x:x + w][sel].mean() > 0.5 \
            else HAIR_STRENGTH
        if dark[y:y + h, x:x + w][sel].max() < need:
            continue
        ys, xs = np.nonzero(sel)
        ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
        length, width = 4 * np.sqrt(max(ev[1], 1e-6)), 4 * np.sqrt(max(ev[0], 1e-6))
        keep[i] = (length >= HAIR_LENGTH * fs and length >= HAIR_ELONGATION * width
                   and near_hair[y:y + h, x:x + w][sel].mean() > 0.5)
    hair = cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 1.0)


def _domes(ly: np.ndarray, base0: np.ndarray, m: np.ndarray, fs: float,
           parts: np.ndarray | None = None) -> np.ndarray:
    """How far each raised bump's bright dome stands above the skin round it (log2, > 0),
    and (< 0, DENT_SHARE of it) each dark dent below it,
    where it is a compact bright blob: the claw-shaped bump clusters on 9369's temple, as
    bright as an edge of light, so the per-level bands keep them. The skin round a dome is
    averaged per light level of a wider blur (a dome falls into its surroundings' level, a
    long step of light does not), and only blobs (both curvatures down) count, never the
    edge's line."""
    around = _range_blur(ly, m, max(0.6, DOME_AROUND * fs),
                         cv2.GaussianBlur(ly, (0, 0), max(0.6, DOME_AROUND * fs)), parts=parts)
    signed = base0 - around
    d = np.maximum(signed, 0)
    s = max(0.6, DOME * fs)
    b = cv2.GaussianBlur(ly, (0, 0), s)
    dxx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
    root = np.sqrt(np.maximum((dxx - dyy) ** 2 + 4 * dxy * dxy, 0))
    upper = (dxx + dyy + root) / 2  # the larger curvature: < 0 on a bright blob only
    blob = np.clip(-upper * s * s / DOME_CURVE, 0, 1)
    blob = cv2.GaussianBlur(blob, (0, 0), max(0.6, 0.5 * s))
    lower = (dxx + dyy - root) / 2  # the smaller curvature: > 0 on a dark blob only
    dent = np.clip(lower * s * s / DOME_CURVE, 0, 1)
    dent = cv2.GaussianBlur(dent, (0, 0), max(0.6, 0.5 * s))
    pit = np.maximum(-signed, 0)
    # a raised bump's shaded flank and the pits between bumps, lifted less than domes
    return (d * np.clip(d / DOME_LIFT, 0, 1) * blob
            - DENT_SHARE * pit * np.clip(pit / DOME_LIFT, 0, 1) * dent)


NAMED_REGIONS = ("forehead", "cheekbones", "nose", "jaw", "under_eyes", "smile_lines")


def _region_strength(regions: dict[str, float], get, masks: dict[str, np.ndarray],
                     fs: float) -> np.ndarray | float:
    """1, or each named region's own strength inside its mask (soft edges blend).
    "brow_tail": the skin within HAIR_NEAR of the brows; "rest": the skin in no region."""
    if not regions:
        return 1.0
    have: dict[str, np.ndarray] = {r: get(r) for r in NAMED_REGIONS if r in masks}
    if "brows" in masks:
        brows = get("brows")
        # full strength out to HAIR_NEAR of the brow, then a short fade
        dist = cv2.distanceTransform((brows <= 0.3).astype(np.uint8), cv2.DIST_L2, 5)
        r = max(1.0, HAIR_NEAR * fs)
        near = np.clip(1 - (dist - r) / max(1.5, 0.1 * r), 0, 1)
        have["brow_tail"] = near  # the brow itself is no skin: nothing refined there
    if "rest" in regions:
        named = np.maximum.reduce(list(have.values())) if have else 0.0
        have["rest"] = np.clip(1 - named, 0, 1)
    out: np.ndarray | float = 1.0
    for name, k in regions.items():
        if name in have:
            out = out * (1 + (k - 1) * have[name])
    return out


def refine_skin(img: np.ndarray, masks: dict[str, np.ndarray], fs: float):
    """What the skin steps work on: log2 luminance, the face's skin (small holes filled,
    thin hairs by the brows and the hair left out), its surfaces split at hard outlines
    and a getter of masks at this image's size."""
    h, w = img.shape[:2]

    def get(k):
        return np.clip(sample_resized(np.asarray(masks[k], np.float32), h, w), 0, 1)
    ly = np.log2(np.maximum(luminance(img), 1e-6)).astype(np.float32)
    k = 2 * max(1, round(HAIR_NEAR * fs)) + 1
    hairy = np.maximum(get("brows") if "brows" in masks else 0,
                       get("hair") if "hair" in masks else 0)
    hairy = (np.asarray(hairy) > 0.3).astype(np.uint8) * np.ones((h, w), np.uint8)
    near_hair = cv2.dilate(hairy, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    by_brow = None
    if "brows" in masks:
        by_brow = cv2.dilate((get("brows") > 0.3).astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    keep = 1 - _hair_lines(ly, near_hair, fs, hairy > 0, by_brow)
    face = get("face")
    # the face only: hands, neck and shoulders keep their own texture (9362: knuckles)
    skin = _filled(get("skin"), face, ly, fs) * keep * face
    parts = _surfaces(ly, skin, fs)  # never across a hard outline (a finger on the face)
    return ly, skin, parts, get


def apply_skin_refine(img: np.ndarray, masks: dict[str, np.ndarray] | None,
                      amount: float, regions: dict[str, float] | None = None) -> np.ndarray:
    if amount <= 0:
        return img
    h, w = img.shape[:2]
    fs = face_size_px(masks, current_region(h, w).full_w)
    if fs is None or "skin" not in (masks or {}):
        warnings.warn("skin_refine skipped: needs the 'skin' and 'face' masks", stacklevel=3)
        return img
    ly, skin, parts, get = refine_skin(img, masks, fs)
    fine, mid, base = _bands(ly, skin, fs, parts)
    sig_r = max(1.0, ROUGH * fs)
    rms = np.sqrt(np.maximum(_pblur(fine * fine, skin, sig_r, parts), 0))
    rms_mid = np.sqrt(np.maximum(_pblur(mid * mid, skin, 2 * sig_r, parts), 0))
    reg = _REGION.get()
    typical = reg.fields.get("skin_refine") if reg is not None else None
    if typical is None:  # the face's typical texture: numbers for the whole image
        sel = skin > 0.5
        typical = ((float(np.median(rms[sel])), float(np.median(rms_mid[sel])))
                   if sel.any() else (0.0, 0.0))
        if reg is not None and reg.analysis:
            reg.fields["skin_refine"] = typical
            if reg.wanted <= reg.fields.keys():
                raise AnalysisDone
    # how hard, here: the amount, times the region's own strength (the AI's choice)
    a = amount * _region_strength(regions or {}, get, masks, fs)
    # only where the skin is rougher than the face's typical (with some slack): even skin
    # keeps its pores and its light and shade
    t_fine, t_mid = typical[0] * ROUGH_OK, typical[1] * ROUGH_OK
    gain = np.minimum(1.0, t_fine / np.maximum(rms, 1e-6)) ** a
    gain_mid = np.maximum(1 - MID_MAX, np.minimum(1.0, t_mid / np.maximum(rms_mid, 1e-6))
                          ** a)
    new = base + gain_mid * mid + fine * gain
    new -= DOME_MAX * np.minimum(1.0, a) * _domes(ly, base + mid, skin, fs, parts)
    skin = skin * (1 - outline_of(parts, fs))  # the outline itself stays as it is
    ev = (new - ly) * skin
    # colour finer than MID (a red dot, the pink rim of a pit) toward the skin's own colour
    # around it; the skin's hue and its larger shifts (flush, shade) stay
    lc = np.log2(np.maximum(img, 1e-6)).astype(np.float32) - ly[..., None]
    sig = max(0.6, MID * fs)
    near = np.stack([_pblur(lc[..., k], skin, sig, parts) for k in range(3)], axis=-1)
    dc = (near - lc) * (CHROMA_MAX * a * skin)[..., None]
    out = img * np.exp2(ev[..., None] + dc)
    # the colour step leaves the light as evened
    out *= (luminance(img) * np.exp2(ev) / np.maximum(luminance(out), 1e-9))[..., None]
    return out.astype(np.float32)


STEP = RetouchStep(
    strengths=("skin_refine",), options=("skin_refine_regions",), needs=("skin", "face"),
    apply=lambda img, masks, r: apply_skin_refine(img, masks, r.skin_refine,
                                                  r.skin_refine_regions),
    halo=lambda r, masks, h, w: refine_halo(masks, w),
    field="skin_refine")
