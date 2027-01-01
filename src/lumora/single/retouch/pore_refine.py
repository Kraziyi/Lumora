"""Pore refinement: press coarse pores and glare speckle down, keep the broad light.

yi 2026-12-29 (IMG_9477): pores still showed after skin_refine, which evens only skin
rougher than the face's own typical texture, so a face coarse all over keeps them. The
Mac's best version stacked two skin locals (noise reduction, presence.texture) and
skin_refine; the texture step's base is about 50 px wide and took the nose's light,
shade and edges with the pores (yi: "the nose's light, shade and edges are gone").

`retouch.pore_refine`, inside the face's skin, in log luminance:

- the pore band, between KEEP and PORE of the face size (a pore's dark hole and bright
  glint, the speckle of oily glare), is scaled down by up to PORE_MAX;
- finer than KEEP (the skin's fine grain) is kept, so the skin stays clear, not blurred;
- coarser than PORE (the face's light and shade, the cheek's glow, the nose tip's
  highlight) is not touched;
- line-like structure in the band (the edge of the nose, a crease, a lid line) is kept
  in proportion to how straight it is: pores are round and many, edges run on;
- colour dots of pore size are faded toward the skin's colour round them.

`retouch.pore_refine_regions` sets its strength per region, apart from skin_refine's.

Every blur is averaged per light level (skin_refine's `_range_blur`), so a step of light
keeps its place and hardness. `retouch.skin_grain` lays fine, even luminance grain on
the same skin only (a smoothed or rebuilt patch gets back a clear texture); it is drawn
from whole-image coordinates, so tiles agree.
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.single.filters import coord_noise, current_region
from lumora.single.retouch.face import _range_blur, face_size_px, outline_of, sharp_guide
from lumora.single.retouch.skin_refine import (
    _pblur,
    _region_strength,
    refine_halo,
    refine_skin,
)
from lumora.single.retouch.step import RetouchStep

KEEP = 0.0008  # of the face size (at least 1 px): finer is the skin's fine grain, kept
PORE = 0.008  # ... the pore band's upper end (a coarse pore, a glint of glare)
PORE_MAX = 0.85  # the pore band is scaled down by up to this
LINE_AROUND = 2.5  # ... of PORE: how far round a structure's straightness is taken
LINE_LO, LINE_HI = 0.35, 0.55 # coherence: a pore field below, an edge or crease above
STEEP_LO, STEEP_HI = 1.0, 1.8  # gradient at the pore scale over the pores' spread
OUTLIER = 2.5  # ... spreads of the pores round it: beyond, the band is form, kept
_CLIP2_RMS = 0.9598  # rms of a unit normal clipped at 2 (so rms1 is the pores' spread)
CHROMA = 0.6  # pore-sized colour dots faded by up to this
GRAIN_SIGMA = 0.6  # px: the grain's size
GRAIN_MAX = 0.02  # log2: the grain's spread at skin_grain 1 (a clear, fine skin texture)
_GRAIN_NORM = 1.0 / 0.4954  # unit spread of the blurred noise (Gaussian sigma 0.6 px)


def pore_halo(masks: dict[str, np.ndarray] | None, full_w: int) -> float:
    fs = face_size_px(masks, full_w)
    if fs is None:
        return 0.0
    return (4 + 4 * LINE_AROUND) * PORE * fs + 12


def apply_pore_refine(img: np.ndarray, masks: dict[str, np.ndarray] | None, amount: float,
                      grain: float = 0.0, regions: dict[str, float] | None = None
                      ) -> np.ndarray:
    if amount <= 0 and grain <= 0:
        return img
    h, w = img.shape[:2]
    fs = face_size_px(masks, current_region(h, w).full_w)
    if fs is None or "skin" not in (masks or {}):
        warnings.warn("pore_refine / skin_grain skipped: needs the 'skin' and 'face' masks",
                      stacklevel=3)
        return img
    ly, skin, parts, get = refine_skin(img, masks, fs)
    skin = skin * (1 - outline_of(parts, fs))  # the outline itself stays as it is
    ev = np.zeros_like(ly)
    dc = 0.0
    if amount > 0:
        s_keep, s_pore = max(1.0, KEEP * fs), max(2.0, PORE * fs)
        # finer than KEEP: a plain Gaussian (a box blur that small is wider than asked)
        b_keep = cv2.GaussianBlur(ly, (0, 0), s_keep)
        guide = sharp_guide(ly, b_keep, s_keep, fs)
        b_pore = _range_blur(b_keep, skin, s_pore, guide, parts=parts)
        band = b_keep - b_pore
        # how straight the band's structure is round each pixel: 0 a field of pores,
        # 1 one edge (the nose's side, a crease); edges keep their band
        # (taken at the pore scale: the pores' own gradients would hide an edge in them)
        b_line = cv2.GaussianBlur(ly, (0, 0), s_pore)
        gx = cv2.Sobel(b_line, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(b_line, cv2.CV_32F, 0, 1, ksize=3)
        s_ = LINE_AROUND * s_pore
        jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), s_) for v in (gx * gx, gy * gy, gx * gy))
        coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-12)
        # ... and steep for the pores round it: a soft edge of light stands out of them
        rms = np.sqrt(np.maximum(cv2.GaussianBlur(band * band, (0, 0), 3 * s_pore), 0))
        steep = np.hypot(gx, gy) / 8 * s_pore / np.maximum(rms, 1e-6)
        line = (np.clip((coh - LINE_LO) / (LINE_HI - LINE_LO), 0, 1)
                * np.clip((steep - STEEP_LO) / (STEEP_HI - STEEP_LO), 0, 1))
        a = np.minimum(1.0, amount * _region_strength(regions or {}, get, masks, fs))
        press = PORE_MAX * a * (1 - line)
        # pores are many and alike; what stands far out of them (the nose tip's
        # highlight, a mole) is form, not texture: only the band's usual spread is pressed
        sig_r = 3 * s_pore
        rms1 = np.sqrt(np.maximum(cv2.GaussianBlur(
            np.minimum(band * band, 4 * rms * rms), (0, 0), sig_r), 0)) / _CLIP2_RMS
        lim = OUTLIER * rms1
        ev = -press * np.clip(band, -lim, lim)
        # pore-sized colour dots toward the skin's colour round them
        lc = np.log2(np.maximum(img, 1e-6)).astype(np.float32) - ly[..., None]
        near = np.stack([_pblur(lc[..., k], skin, s_pore, parts) for k in range(3)], axis=-1)
        dc = (near - lc) * (CHROMA * a * (1 - line) * skin)[..., None]
    if grain > 0:
        n = cv2.GaussianBlur(coord_noise(h, w, seed=104729, salt=17), (0, 0), GRAIN_SIGMA)
        ev = ev + np.float32(GRAIN_MAX * min(grain, 1.0) * _GRAIN_NORM) * n
    ev = ev * skin
    out = img * np.exp2(ev[..., None] + dc)
    # the colour step leaves the light as set
    out *= (luminance(img) * np.exp2(ev) / np.maximum(luminance(out), 1e-9))[..., None]
    return out.astype(np.float32)


STEP = RetouchStep(
    strengths=("pore_refine", "skin_grain"), options=("pore_refine_regions",),
    needs=("skin", "face"),
    apply=lambda img, masks, r: apply_pore_refine(img, masks, r.pore_refine, r.skin_grain,
                                                  r.pore_refine_regions),
    halo=lambda r, masks, h, w: max(pore_halo(masks, w), refine_halo(masks, w)))
