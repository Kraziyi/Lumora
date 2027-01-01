"""Rebuild the light under a dense cluster of bumps from the skin round them.

yi 2026-12-29 (9369): the temple's acne was still obvious after the refined cleanup.
Heals leave a dense field of bumps alone (healed one by one it reads mottled), and
skin_refine only evens the texture toward the face's own. In an area the AI marks
(`retouch.skin_rebuild`), on the skin, in log luminance:

- a median twice the size of a bump, taken twice, gives the light without the bumps;
  a step of light (the sun's edge across a temple) keeps its place and hardness, as a
  median keeps any edge;
- where the light (blurred to pore size) stands off it by more than the clean skin
  round the area does, a bump or a pit, it is replaced by the median moved by how far
  the clean skin between the bumps sits off it, so a dense field is not left raised;
- the texture finer than a pore is kept, clipped to the spread of the clean skin round
  the area, so a bump's sparkle and a pit's core go but the pores stay; hairs (long thin
  lines darker than the skin on both sides) keep their light, texture and colour;
- the texture's clip follows the light: each pixel is held to the spread of the clean
  skin round the area at its own light level, so a sunlit side's sparkle is not clipped
  to the shade's calm;
- the colour is rebuilt with the same median under the bumps and spots of colour (and
  their halo) only, so a bump's redness goes while the skin's own fine colour, a lit
  sparkle's whiteness and the colour of shade stay.

It runs on the whole frame among the repairs (after heals), so tiles need no halo.
Nothing moves; the area fades out over its outer third.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.params import SkinRebuildArea
from lumora.single.retouch.face import _nblur, face_size_px
from lumora.single.retouch.skin_refine import HAIR_ELONGATION, HAIR_SIGMA
from lumora.single.stray_hair import _hessian_line

WINDOW = 0.035  # of the face size: median window (a bump is 0.4-1.5 % across)
PORE = 0.003  # ... finer than this is kept as texture
CLIP_MAD = 2.5  # texture clipped to this many robust spreads of the skin round the area
LINE = 0.35  # log2, scale-normalised: a thin dark line this strong is a hair (a dot is 0)
SPREAD_MIN = 0.03  # log2: least spread of the skin round an area
BUMP_MAD = 2.0  # a bump stands this many spreads of the skin round it off the median
HAIR_SPAN = 0.045  # of the face size: a hair this long at least (two pits side by side are
#                   shorter and must not be kept as a dark mark)
LINE_DARK = 0.2  # log2 below the skin level round it
CLOSE = 0.02  # ... holes in the skin mask closed (a pit, a bump's sparkle)
ON_SKIN = 0.7  # an area with less of its middle on the skin mask is reported
RING = 0.5  # the clean skin round an area reaches this far past its radius (of it)
LEVEL = 0.5  # log2: the clean skin a pixel is measured against lies this near its light
LEVEL_MIN = 50  # ... and holds at least this many pixels (else all of the ring is used)


def _spread_by_level(v: np.ndarray, m: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """The robust spread of `v` over the `ring`, per pixel among the ring pixels whose
    light `m` lies within LEVEL of the pixel's own: across a step of light the lit side's
    sparkle and the shade's calm differ (e0e73 temple: 0.16 against 0.06 log2), and one
    spread for both clipped the lit skin flat, a grey disc."""
    mr, vr = m[ring], np.abs(v[ring])
    whole = 1.4826 * float(np.median(vr))
    lo, hi = float(m.min()), float(m.max())
    levels = np.arange(lo, hi + LEVEL / 2, LEVEL / 2, dtype=np.float32)
    if len(levels) < 2:
        return np.full(m.shape, whole, np.float32)
    per = np.empty(len(levels), np.float32)
    for i, c in enumerate(levels):
        near = np.abs(mr - c) <= LEVEL
        per[i] = 1.4826 * float(np.median(vr[near])) if near.sum() >= LEVEL_MIN else whole
    return np.interp(m, levels, per).astype(np.float32)


def _median(x: np.ndarray, k: int, lo: float, hi: float) -> np.ndarray:
    """Median over a k x k window of `x` quantised to 8 bits over lo..hi (cv2 needs
    8 bits for windows wider than 5); the steps are lo..hi / 255 apart."""
    q = np.clip((x - lo) / (hi - lo) * 255 + 0.5, 0, 255).astype(np.uint8)
    return cv2.medianBlur(q, k).astype(np.float32) / 255 * (hi - lo) + lo


def _long(line: np.ndarray, length: float) -> np.ndarray:
    """The pieces of `line` that are long and thin (hairs), not a bump's flank."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), 8)
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if max(w, h) < length or area < 3:
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
        long_, wide = 4 * np.sqrt(max(ev[1], 1e-6)), 4 * np.sqrt(max(ev[0], 1e-6))
        keep[i] = long_ >= length and long_ >= HAIR_ELONGATION * wide
    return keep[lab]


def _get(masks: dict[str, np.ndarray], k: str, h: int, w: int) -> np.ndarray | None:
    m = masks.get(k)
    if m is None:
        return None
    m = np.asarray(m, np.float32)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(m, 0, 1)


def _on_skin(skin: np.ndarray, face: np.ndarray, close: int) -> np.ndarray:
    """The skin a rebuild works on: the skin mask with its small holes inside the face
    closed (a pit, a bump's sparkle)."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
    return np.maximum(skin, cv2.morphologyEx(skin, cv2.MORPH_CLOSE, se) * (face > 0.5))


EDGE_STEP = 0.5  # log2: light across an area's ring spreading this far is an edge of it


def rebuild_by_an_edge(img: np.ndarray, areas: Sequence[SkinRebuildArea]) -> list[bool]:
    """For each area, whether an edge of light runs through it (its ring's smooth light
    spreads EDGE_STEP or more, p90 - p10): rebuilt there, e0e73's temple area left a flat
    disc, so such areas are named for a closer look."""
    h, w = img.shape[:2]
    out = []
    for a in areas:
        r = a.radius * w
        cx, cy = a.x * w, a.y * h
        pad = int(1.5 * r) + 2
        x0, x1 = int(max(0, cx - pad)), int(min(w, cx + pad + 1))
        y0, y1 = int(max(0, cy - pad)), int(min(h, cy + pad + 1))
        if x1 - x0 < 4 or y1 - y0 < 4 or a.strength <= 0:
            out.append(False)
            continue
        ly = np.log2(np.maximum(luminance(img[y0:y1, x0:x1]), 1e-6)).astype(np.float32)
        ly = cv2.GaussianBlur(ly, (0, 0), max(1.0, r / 6))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) / max(r, 1.0)
        ring = (d > 0.6) & (d <= 1.4)
        out.append(bool(ring.any()) and float(np.percentile(ly[ring], 90)
                                             - np.percentile(ly[ring], 10)) >= EDGE_STEP)
    return out


def rebuild_coverage(areas: Sequence[SkinRebuildArea], masks: dict[str, np.ndarray] | None,
                     h: int, w: int) -> list[float | None]:
    """Per area, the share of its middle (where it rebuilds at full strength) that is on
    the skin mask as rebuild_skin sees it; None without the masks. Off the skin an area
    is left as it is, so a mask that cuts skin out (e0e73: a brow band run out across
    the temple) leaves the marks there without a word."""
    fs = face_size_px(masks, w)
    if fs is None or masks is None or "skin" not in masks:
        return [None] * len(areas)
    skin_all, face_all = _get(masks, "skin", h, w), _get(masks, "face", h, w)
    close = max(3, int(round(CLOSE * fs)) | 1)
    out: list[float | None] = []
    for a in areas:
        r = a.radius * w
        cx, cy = a.x * w, a.y * h
        pad = r + close
        x0, x1 = int(max(0, cx - pad)), int(min(w, cx + pad + 1))
        y0, y1 = int(max(0, cy - pad)), int(min(h, cy + pad + 1))
        if x1 - x0 < 1 or y1 - y0 < 1:
            out.append(None)
            continue
        skin = skin_all[y0:y1, x0:x1]
        face = face_all[y0:y1, x0:x1] if face_all is not None else np.ones_like(skin)
        on = _on_skin(skin, face, close)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        mid = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) <= max(1.0, r * 2 / 3)
        out.append(float(np.clip(on[mid], 0, 1).mean()) if mid.any() else None)
    return out


def rebuild_skin(img: np.ndarray, areas: Sequence[SkinRebuildArea],
                 masks: dict[str, np.ndarray] | None) -> np.ndarray:
    """`img` with the light and colour of each area rebuilt (returns `img` itself when
    there is nothing to do)."""
    areas = [a for a in areas if a.strength > 0]
    if not areas:
        return img
    h, w = img.shape[:2]
    fs = face_size_px(masks, w)
    if fs is None or masks is None or "skin" not in masks:
        warnings.warn("skin_rebuild skipped: needs the 'skin' and 'face' masks", stacklevel=3)
        return img
    out = np.array(img, np.float32, copy=True)
    skin_all, face_all = _get(masks, "skin", h, w), _get(masks, "face", h, w)
    k = max(3, int(round(WINDOW * fs)) | 1)
    pore = max(0.8, PORE * fs)
    close = max(3, int(round(CLOSE * fs)) | 1)
    for a in areas:
        r = a.radius * w
        cx, cy = a.x * w, a.y * h
        pad = r * (1 + RING) + 2 * k
        x0, x1 = int(max(0, cx - pad)), int(min(w, cx + pad + 1))
        y0, y1 = int(max(0, cy - pad)), int(min(h, cy + pad + 1))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        src = out[y0:y1, x0:x1]
        skin = skin_all[y0:y1, x0:x1]
        face = face_all[y0:y1, x0:x1] if face_all is not None else np.ones_like(skin)
        on = _on_skin(skin, face, close)
        sel = on > 0.5
        if not sel.any():
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) / r
        fade = np.clip((1 - d) / (1 / 3), 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        weight = (fade * on * a.strength).astype(np.float32)
        if not (weight > 0).any():
            continue
        y = np.maximum(luminance(src), 1e-6)
        ly = np.log2(y).astype(np.float32)
        # what is not skin (an eye, a brow, the backdrop) is filled from the skin beside
        # it, so the medians see skin only
        fill = _nblur(ly, sel.astype(np.float32), k / 2)
        ly_f = np.where(sel, ly, fill).astype(np.float32)
        lo, hi = np.percentile(ly_f, 0.2) - 0.05, np.percentile(ly_f, 99.8) + 0.05
        m = _median(_median(ly_f, k, lo, hi), k, lo, hi)
        m = cv2.GaussianBlur(m, (0, 0), 0.7)  # the quantisation steps
        ring = sel & (d > 1) & (d < 1 + RING)
        if int(ring.sum()) < 50:
            ring = sel
        # a hair is a line, a pit a dot: the line measure is 0 on a dot (both curvatures
        # alike), so pits are clipped and hairs kept
        strength, sign = _hessian_line(ly, HAIR_SIGMA)
        # ... darker than the skin on both sides (the shade side of a step of light has
        # a line of curvature too, but sits at the median's level)
        dark = (ly - m) < -LINE_DARK
        lines = cv2.dilate(_long((sign > 0) & (strength > LINE) & dark, HAIR_SPAN * fs),
                           np.ones((3, 3), np.uint8)) > 0
        low = cv2.GaussianBlur(ly_f, (0, 0), pore)
        dev = low - cv2.GaussianBlur(m, (0, 0), pore)
        mb = cv2.GaussianBlur(m, (0, 0), pore)
        t = BUMP_MAD * max(SPREAD_MIN / BUMP_MAD, 1.4826 * float(np.median(np.abs(dev[ring]))))
        bump = cv2.dilate((np.abs(dev) > t).astype(np.uint8), np.ones((3, 3), np.uint8))
        # under the bumps: the median (which keeps a step of light in place), moved by how
        # far the clean skin between them sits off it
        clean = (1 - bump).astype(np.float32) * sel
        under = mb + _nblur(low - mb, clean, k / 2)
        soft = cv2.GaussianBlur(bump.astype(np.float32), (0, 0), 1.0)
        low_new = low + (under - low) * np.maximum(soft, bump) * ~lines  # hairs stay
        tex = ly - cv2.GaussianBlur(ly, (0, 0), pore)
        spread = _spread_by_level(tex, mb, ring) + 1e-4
        tex = np.where(lines, tex, np.clip(tex, -CLIP_MAD * spread, CLIP_MAD * spread))
        new_ly = low_new + tex
        chroma = src / y[..., None]
        fillc = np.stack([_nblur(chroma[..., i], sel.astype(np.float32), k / 2)
                          for i in range(3)], -1)
        chroma_f = np.where(sel[..., None], chroma, fillc)
        keep_c = lines[..., None]
        new_c = np.empty_like(chroma)
        for i in range(3):
            c = chroma_f[..., i]
            clo, chi = float(np.percentile(c, 0.2)) - 1e-3, float(np.percentile(c, 99.8)) + 1e-3
            new_c[..., i] = cv2.GaussianBlur(_median(_median(c, k, clo, chi), k, clo, chi),
                                             (0, 0), 0.7)
        # only under the bumps (and their halo): rebuilt everywhere, the colour of a lit
        # field's white sparkle went to the skin's median too, a flat grey-pink disc
        # with the median's cells in it (e0e73 temple)
        fine_c = np.stack([cv2.GaussianBlur(chroma_f[..., i], (0, 0), pore) for i in range(3)], -1)
        # ... and under spots that stand out by colour alone (a pale or red dot in shade)
        off = np.abs(np.log(np.maximum(fine_c, 1e-6) / np.maximum(new_c, 1e-6)))
        tc = BUMP_MAD * np.maximum(SPREAD_MIN / BUMP_MAD, 1.4826 * np.median(
            np.abs(off[ring] - np.median(off[ring], 0)), 0))
        cbump = (off > np.median(off[ring], 0) + tc).any(-1)
        halo = cv2.dilate(np.maximum(np.maximum(soft, bump), cbump).astype(np.float32),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(pore) + 1,) * 2))
        halo = cv2.GaussianBlur(halo, (0, 0), pore)[..., None]
        new_c = chroma + (new_c - fine_c) * halo
        new_c = np.where(keep_c, chroma, new_c)  # a hair keeps its colour
        rebuilt = new_c * np.exp2(new_ly)[..., None]
        out[y0:y1, x0:x1] = src + (rebuilt - src) * weight[..., None]
    return np.maximum(out, 0).astype(np.float32, copy=False)
