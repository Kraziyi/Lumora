"""Find skin blemishes (acne, red marks, small dark spots) to heal (issue #126 / #51).

Smoothing sliders cannot remove a spot: a spot is a small, locally darker or redder blob,
and healing (copying clean skin over it) is what a retoucher does. This module finds them;
`lumora.single.heal` removes them. Detection is deterministic and runs on the source frame,
so the spots become `EditParams.heal` entries (by="blemish") that the photographer can see,
keep or delete.

Per face, in its own scale (the interocular distance, IOD): the skin is compared with a
smooth estimate of itself made only from skin. For luminance that estimate is a median
(round 4: a plain blur crosses a shadow's edge and makes its dark side a "spot"); for
colour a normalised convolution, so eyes, brows, lips and hair do not leak in. Luminance
darker than that, or redder (log R/G), by more than `threshold` robust standard
deviations of the skin's own texture makes a candidate; so does a raised bump of skin
colour, a highlight right beside a shadow at the bump's scale (closed comedones).
A candidate is kept when it is round (creases and hairs are long), between about 2 % and
12 % of the IOD across, and surrounded by skin. Moles (much darker, not red, larger than a
freckle, or alone) are kept on the photo unless asked, as they are part of a person's
identity; freckles (small dark marks, usually many) fade by `freckles` (partly healed).

Only skin on the person is searched (skin x person x (1 - hair) when those masks exist), and
every spot gets its source here: a nearby disk of clean skin (no feature, hair or other
spot in it) whose colour matches the spot's rim. A spot with no such source is left alone,
since a heal from the wrong place (an eye, a lip, hair) is worse than the spot (real-photo
round 2, 2026-12-22). So is one whose rim lies on a shadow's edge (round 4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.params import HealSpot

__all__ = ["Blemish", "BlemishResult", "detect_blemishes", "threshold_for"]

WORK_IOD = 160.0  # faces are analysed at this interocular distance (px)
MIN_IOD = 40.0  # below this a blemish is a pixel or two: nothing can be told apart
SIZE_RANGE = (0.02, 0.12)  # spot diameter, in IOD
MAX_ELONGATION = 2.6
MOLE_DARK = 0.4  # log darkness of a mole's or freckle's core (about 33 % darker than the skin)
MOLE_MIN = 0.065  # a dark mark this wide (IOD) is a mole; smaller ones are freckles
MOLE_ALONE = 0.35  # unless no other dark mark lies within this distance (IOD)
SOURCE_DIST = (2.5, 3.5, 5.0)  # source distances tried, in heal radii (as lumora.single.heal)
SOURCE_MARGIN = 1.3  # the source disk, this many heal radii, must lie on clean skin
SOURCE_MAX_DIFF = (0.12, 0.05)  # max log-luminance / log R/G difference source vs. rim
RIM_SKIN = 0.7  # share of the spot's rim that must be skin
RIM_TEXTURE = 2.5  # a rim busier than this many times the skin's own texture: hair, fabric
RIM_COLOUR = 0.12  # max log R/G difference of the rim from the face's skin near it
RIM_NEAR = 0.25  # ... measured over this much of the skin round the spot (IOD)
INNER_CORNER = 0.27  # inner eye corner, as a share of the way from one eye to the other
EYE_CLEAR = 0.15  # IOD kept clear round each inner eye corner
FACE_ONLY = 0.25  # face spots lie inside the face mask (above this value)
FACE_GROW = 0.15  # ... grown by this much (IOD)
MAX_SPOTS_SURE = 60  # more spots than this pass on one face: keep the strongest
MAX_SPOTS_PER_FACE = 300
CLUSTER_NEAR = 0.15  # a bump with two others this close (IOD) is part of a patch of acne
CLUSTER_STEP = 0.05  # spacing of the in-place heals over such a patch (IOD)
SPLIT = 0.45  # a blob is split where z falls below this share of the nearest peak
SPLIT_REACH = 0.05  # "nearest": within this distance (IOD)
BUMP_REACH = 0.035  # a bump's highlight and shadow lie this close together (IOD)
BUMP_SEEN = 0.03  # and both are at least this strong (log luminance)
BUMP_GAIN = 1.0  # weight of a bump against the pores' own light/shade pairs
BUMP_SCALE = 0.01  # blur (IOD) before looking for bumps
EDGE_STEP = 0.08  # max departure (log luminance) of the rim from a smooth fall-off of light
BG_MEDIAN = 0.2  # window of the edge-keeping skin-level estimate, in IOD
BG_MEDIAN_NARROW = 0.08  # ... in a narrow band of light, where the wide one is off by
BG_BAND = 0.15  # more than this (log)
FEATURES = ("eyes", "brows", "lips", "teeth")
RED_HALO = 0.03
TAIL, TAIL_VISIBLE = 0.08, 0.08  # of a mark's peak, and log off the skin's level
HEAL_MAX_IOD = 0.08  # the largest blemish (12 % of the eye distance) and a margin
GROW_MAX = 2.0  # a listed spot's heal is at most this many times its detected size
HALO_GROW = 2.5  # a red halo reaches at most this many times the mark's own size
REFINE_VISIBLE = 0.04  # log: ... and is at least this far off the skin's level
REFINE_SEEN = 7.0  # a listed doubtful mark stands this far out of its window's texture
DOUBTFUL_LISTED = 40  # most doubtful spots listed, strongest first


@dataclass
class Blemish:
    x: float  # normalised centre
    y: float
    diameter_iod: float
    kind: str  # "spot" (darker) | "red" | "bump" (raised, also in dense patches) | "freckle"
    # (small, dark) | "mole"
    score: float  # peak contrast in robust standard deviations
    face: int
    heal_radius: float | None = None  # a HealSpot radius (fraction of width) that covers it
    contrast: float | None = None  # at full size, times the skin's own texture

    def to_json(self) -> dict:
        out = {"x": round(self.x, 5), "y": round(self.y, 5),
               "diameter_iod": round(self.diameter_iod, 4), "kind": self.kind,
               "score": round(self.score, 1), "face": self.face}
        if self.heal_radius is not None:
            out["heal_radius"] = round(self.heal_radius, 5)
        if self.contrast is not None:
            out["contrast"] = round(self.contrast, 1)
        return out


@dataclass
class BlemishResult:
    spots: list[HealSpot] = field(default_factory=list)
    found: list[Blemish] = field(default_factory=list)
    kept: list[Blemish] = field(default_factory=list)  # moles left alone
    notes: list[str] = field(default_factory=list)
    # spots the rules dare not heal, with why: for the AI to look at and judge
    doubtful: list[tuple[Blemish, str]] = field(default_factory=list)

    def to_json(self) -> dict:
        ranked = self.doubtful[:DOUBTFUL_LISTED]
        return {"heal": [s.model_dump(mode="json") for s in self.spots],
                "found": [b.to_json() for b in self.found],
                "kept_moles": [b.to_json() for b in self.kept],
                "doubtful": [{**b.to_json(), "why": why} for b, why in ranked],
                "notes": self.notes}


def _mole_wanted(include: bool | Sequence[tuple[float, float]], x: float, y: float,
                 diam_px: float, w: int, h: int) -> bool:
    """Whether a mole at (x, y) is healed: all, none, or those a point lies on."""
    if isinstance(include, bool):
        return include
    reach = max(0.01 * w, diam_px)
    return any(np.hypot((px - x) * w, (py - y) * h) <= reach for px, py in include)


def threshold_for(sensitivity: float) -> float:
    """Detection threshold (robust standard deviations) for a 0..1 sensitivity."""
    s = float(np.clip(sensitivity, 0.0, 1.0))
    return 7.0 - 4.0 * s


def _nc_blur(v: np.ndarray, m: np.ndarray, sig: float) -> np.ndarray:
    num = cv2.GaussianBlur(v * m, (0, 0), sig)
    den = cv2.GaussianBlur(m, (0, 0), sig)
    return num / np.maximum(den, 1e-4)


def _robust_sigma(v: np.ndarray, floor: float) -> float:
    if v.size < 16:
        return floor
    med = float(np.median(v))
    return max(1.4826 * float(np.median(np.abs(v - med))), floor)


def _face_iod(face) -> tuple[np.ndarray, np.ndarray, float]:
    lm = face.landmarks
    el, er = np.array(lm["eye_left"], np.float64), np.array(lm["eye_right"], np.float64)
    return el, er, float(np.hypot(*(er - el)))


def refine_on_full(img: np.ndarray, b: Blemish, iod_px: float | None = None
                   ) -> Blemish | None:
    """`b` re-centred and re-sized on the full-resolution image: the mark is the part of
    the window round it that stands out of the skin's smooth level (darker, or a bump's
    light and shade), taken where it is strongest near the given point. The work-scale
    centre can be a few pixels off at full size, and a heal half off a pimple leaves a
    crescent (round 9, 9369). None when nothing there stands out at full size; sets
    `b.contrast` (how far the mark stands out of the window's own texture). With the
    face's eye distance `iod_px`, no heal is wider than the largest blemish needs."""
    if b.heal_radius is None:
        return b
    h, w = img.shape[:2]
    r = max(2.0, b.heal_radius * w)
    cx, cy = b.x * w, b.y * h
    pad = int(3 * r) + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return b
    y = np.log(np.maximum(luminance(np.asarray(img[y0:y1, x0:x1], np.float32)), 1e-6))
    fine = cv2.GaussianBlur(y, (0, 0), max(0.8, r / 5))
    # the skin's level without the mark: a median keeps a shadow's edge sharp, so the
    # edge itself does not read as a mark beside it
    lo_, hi_ = float(y.min()), float(y.max())
    q = np.round((y - lo_) / max(hi_ - lo_, 1e-6) * 255).astype(np.uint8)
    k_ = min(255, max(3, int(3 * r) | 1))
    k_c = min(255, max(3, int(6 * r) | 1))  # a red halo is wider than the head
    base = cv2.GaussianBlur(cv2.medianBlur(q, k_).astype(np.float32), (0, 0), max(1.0, r / 3))
    base = base / 255 * (hi_ - lo_) + lo_
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    look = d <= 1.5 * r
    if not look.any():
        return b
    dev = fine - base
    noise = float(np.percentile(np.abs(dev), 25))  # dense acne fills the window
    # the mark's body is its stronger side (a pimple's lit dome, a spot's dark core);
    # its other side (the dome's shadow) is part of what a heal must cover
    pos, neg = np.maximum(dev, 0), np.maximum(-dev, 0)
    body, other = (pos, neg) if float(pos[look].max()) >= float(neg[look].max()) else (neg, pos)
    peak = float(body[look].max())
    if peak <= REFINE_SEEN * noise or peak < REFINE_VISIBLE:
        return None
    b.contrast = peak / max(noise, 1e-6)
    near = d <= 3.0 * r
    strong = (body >= 0.3 * peak) & near
    _, lab_ = cv2.connectedComponents(strong.astype(np.uint8), connectivity=8)
    k = int(np.argmax(np.where(look, body, -1)))
    keep = lab_ == lab_.flat[k]
    ys, xs = np.nonzero(keep)
    wts = body[ys, xs]
    nx_ = float((xx[ys, xs] * wts).sum() / wts.sum())
    ny_ = float((yy[ys, xs] * wts).sum() / wts.sum())
    reach = float(np.hypot(xx[keep] - nx_, yy[keep] - ny_).max())
    # the other side, where it hugs the body (within half a radius of it)
    side = (other >= 0.3 * peak) & near & (cv2.dilate(keep.astype(np.uint8), np.ones(
        (max(3, int(r) | 1),) * 2, np.uint8)) > 0)
    if side.any() and float(other[side].max()) >= 0.6 * peak:
        # light and shade about as strong: a raised bump, whose centre the work-scale
        # detector already placed between them; only its size is taken from here
        nx_, ny_ = cx, cy
        both = keep | side
        reach = float(np.hypot(xx[both] - nx_, yy[both] - ny_).max())
    elif side.any():
        reach = max(reach, float(np.hypot(xx[side] - nx_, yy[side] - ny_).max()))
    cap = 1.3 * r
    # a bright head's glow fades out well below a third of its peak and still shows: a
    # heal that stops short leaves a bright crescent (round 11, 9369, pimple #1)
    # A glow fades out near the head; lit skin or shine round it runs on, and growing
    # into it gave heals far wider than the mark (round 12, 9369): only a closed glow
    tail = (body >= max(TAIL * peak, TAIL_VISIBLE)) & near
    _, tl = cv2.connectedComponents((tail | keep).astype(np.uint8), connectivity=8)
    glow = tl == tl[ys[0], xs[0]]
    out_ = float(np.hypot(xx[glow] - nx_, yy[glow] - ny_).max())
    if reach < out_ < GROW_MAX * r - 1.5:
        reach, cap = out_, GROW_MAX * r
    # a pimple's red halo is part of it: a heal that stops at the head leaves a red
    # crescent (round 10, 9369)
    pix = np.maximum(np.asarray(img[y0:y1, x0:x1], np.float32), 1e-6)
    lrg = np.log(pix[..., 0] / pix[..., 1])
    rq_lo, rq_hi = float(lrg.min()), float(lrg.max())
    rq = np.round((lrg - rq_lo) / max(rq_hi - rq_lo, 1e-6) * 255).astype(np.uint8)
    rbase = cv2.medianBlur(rq, k_c).astype(np.float32) / 255 * (rq_hi - rq_lo) + rq_lo
    redder = cv2.GaussianBlur(lrg, (0, 0), max(0.8, r / 5)) - rbase
    halo = (redder >= RED_HALO) & (d <= 3.0 * r)
    own = min(reach, cap)  # the mark itself: head, glow, a bump's shade
    mark = keep | side
    touch = cv2.dilate(mark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if halo.any() and (halo & touch).any():
        # the redness that touches the mark (a lit head is white, so not its centre); a
        # halo is a ring round the mark, not a cheek's broad flush (round 11, 9369: a dot
        # on a flushed cheek grew a disc six times its size)
        _, hl = cv2.connectedComponents(halo.astype(np.uint8), connectivity=8)
        ids = np.unique(hl[halo & touch])
        ring = np.isin(hl, ids[ids > 0])
        out_ = float(np.hypot(xx[ring] - nx_, yy[ring] - ny_).max())
        closed = out_ < 2.5 * r - 1.5  # a flush runs on well past the mark
        if closed and own < out_ <= HALO_GROW * max(own, 0.5 * r):
            reach, cap = out_, GROW_MAX * r
    rad = float(np.clip(reach + 1.5, 0.7 * r, cap))
    if iod_px:
        rad = min(rad, HEAL_MAX_IOD * iod_px)
    b.x, b.y = nx_ / w, ny_ / h
    b.heal_radius = rad / w
    return b


def _at_peak(b: Blemish, lab: np.ndarray, i: int, z: np.ndarray, x0: int, y0: int,
             sx: float, sy: float, w: int, h: int) -> Blemish:
    """`b` moved to the strongest point of blob `i` and sized by the part of the blob
    at least half as strong, so a heal pointed at it lands on the mark (a blob can hold
    two marks, and its centroid lie between them)."""
    ys, xs = np.nonzero(lab == i)
    if not len(ys):
        return b
    v = z[ys, xs]
    k = int(np.argmax(v))
    near = (np.hypot(xs - xs[k], ys - ys[k]) <= 0.5 * np.sqrt(len(ys))) & (v >= 0.5 * v[k])
    diam = 2 * np.sqrt(max(int(near.sum()), 1) / np.pi)
    b.x = float((x0 + (xs[k] + 0.5) / sx) / w)
    b.y = float((y0 + (ys[k] + 0.5) / sy) / h)
    b.heal_radius = float(min(max((0.75 * diam + 1.0) / sx, 1.5) / w, 0.25))
    return b


def detect_blemishes(img: np.ndarray, masks: Mapping[str, np.ndarray], faces: Sequence,
                     sensitivity: float = 0.5,
                     include_moles: bool | Sequence[tuple[float, float]] = False,
                     include_body: bool = False, freckles: float = 1.0) -> BlemishResult:
    """Blemishes on the skin of each face in linear working-space `img`.

    masks: needs "skin" (from `compute_masks`); "eyes", "brows", "lips", "teeth" are kept
           clear when present. Masks of another resolution are resized.
    faces: `lumora.masks.portrait.Face` list (landmarks normalised to the image).
    include_body: also the skin away from the faces (neck, shoulders, arms), at the scale
           of the largest face; reported with face = -1. Off by default: there skin-coloured
           fabric and hair pass for skin too easily (real-photo round 3).
    freckles: how far freckles fade (HealSpot.strength); 0 leaves them out of the spots
           (they stay in `found`).
    include_moles: True heals moles too; a list of (x, y) heals only the moles a point
           lies on (within 1 % of the width or the mole's size), and keeps the rest: the
           photographer's or the model's choice mole by mole (2026 set: three "moles"
           were clipped sideburn hair).
    """
    h_full, w_full = img.shape[:2]
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    res = BlemishResult()
    skin_full = masks.get("skin")
    if skin_full is None or not faces:
        res.notes.append("no face or no skin mask: nothing to look at")
        return res
    thr = threshold_for(sensitivity)
    skin_full = np.asarray(skin_full, np.float32)
    if skin_full.shape != (h, w):
        skin_full = cv2.resize(skin_full, (w, h), interpolation=cv2.INTER_LINEAR)
    regions = []  # (face index or -1 for the body, box, iod_px, face or None)
    body = skin_full.copy()
    sizes = []
    for fi, face in enumerate(faces):
        el, er, iod_n = _face_iod(face)
        iod_px = iod_n * w
        mid = (el + er) / 2 * (w, h)
        box = (int(max(0, mid[0] - 1.8 * iod_px)), int(min(w, mid[0] + 1.8 * iod_px)),
               int(max(0, mid[1] - 1.6 * iod_px)), int(min(h, mid[1] + 3.0 * iod_px)))
        body[box[2]:box[3], box[0]:box[1]] = 0
        if iod_px < MIN_IOD:
            res.notes.append(f"face {fi}: too small ({iod_px:.0f} px between the eyes) to "
                             "tell blemishes from pixels")
            continue
        sizes.append(iod_px)
        regions.append((fi, box, iod_px, face))
    if include_body and sizes and (body > 0.5).sum() > 0.05 * sum(s * s for s in sizes):
        ys, xs = np.nonzero(body > 0.5)
        regions.append((-1, (int(xs.min()), int(xs.max()) + 1, int(ys.min()),
                             int(ys.max()) + 1), max(sizes), None))
    for fi, (x0, x1, y0, y1), iod_px, face in regions:
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        crop = img[y0:y1, x0:x1]
        s = min(1.0, WORK_IOD / iod_px)
        size = (max(8, round((x1 - x0) * s)), max(8, round((y1 - y0) * s)))
        sx, sy = size[0] / (x1 - x0), size[1] / (y1 - y0)

        def sub(m, _x0=x0, _x1=x1, _y0=y0, _y1=y1, _size=size):
            m = np.asarray(m, np.float32)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            return cv2.resize(m[_y0:_y1, _x0:_x1], _size, interpolation=cv2.INTER_AREA)

        c = cv2.resize(crop, size, interpolation=cv2.INTER_AREA) if s < 1 else crop.copy()
        iod = iod_px * s
        skin = np.clip(sub(skin_full if face is not None else body), 0, 1)
        # a blemish's own colour may fall out of the skin mask: close holes of spot size
        close = max(3, int(round(SIZE_RANGE[1] * iod * 1.5)) | 1)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close, close)))
        if "person" in masks:
            skin = skin * np.clip(sub(masks["person"]), 0, 1)
        if "hair" in masks:
            skin = skin * (1.0 - np.clip(sub(masks["hair"]), 0, 1))
        if face is not None and "face" in masks:
            # spots of a face lie on that face, not on hair, ears, straps or jewellery
            # (grown a little: on a turned head the near temple lies past the face
            # ellipse, 9369's acne among it)
            fg = max(3, int(round(2 * FACE_GROW * iod)) | 1)
            skin = skin * (cv2.dilate((sub(masks["face"]) > FACE_ONLY).astype(np.uint8),
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                (fg, fg))) > 0)
        feat = np.zeros_like(skin)
        for k in FEATURES:
            if k in masks:
                feat = np.maximum(feat, sub(masks[k]))
        grow = max(3, int(round(0.08 * iod)) | 1)
        feat = cv2.dilate((feat > 0.25).astype(np.uint8), np.ones((grow, grow), np.uint8))
        if face is not None:
            el, er, _ = _face_iod(face)
            # the inner eye corners (caruncle, tear duct) are dark and round but outside
            # the eyes mask: keep them clear
            for a, b in ((el, er), (er, el)):
                corner = ((a + INNER_CORNER * (b - a)) * (w, h) - (x0, y0)) * (sx, sy)
                cv2.circle(feat, (int(round(corner[0])), int(round(corner[1]))),
                           max(2, int(round(EYE_CLEAR * iod))), 1, -1)
            # nostrils: dark, round, on skin; keep clear of the area under the nose tip
            nose = np.array(face.landmarks["nose"]) * (w, h)
            mouth = (np.array(face.landmarks["mouth_left"]) + np.array(
                face.landmarks["mouth_right"])) / 2 * (w, h)
            nc = ((nose + 0.45 * (mouth - nose)) - (x0, y0)) * (sx, sy)
            ax = (int(round(0.32 * iod)), int(round(0.2 * iod)))
            dv = (er - el) * (w, h)
            roll = float(np.degrees(np.arctan2(dv[1], dv[0])))
            cv2.ellipse(feat, (int(round(nc[0])), int(round(nc[1]))), ax, roll, 0, 360, 1,
                        -1)
        m = skin * (1 - feat.astype(np.float32))
        er_k = max(3, int(round(0.05 * iod)) | 1)
        valid = cv2.erode((m > 0.6).astype(np.uint8), np.ones((er_k, er_k), np.uint8)) > 0
        if valid.sum() < 50:
            if face is not None:
                res.notes.append(f"face {fi}: no skin found to look at")
            continue

        y = np.log(np.maximum(luminance(c), 1e-5)).astype(np.float32)
        rg = np.log(np.maximum(c[..., 0], 1e-5) / np.maximum(c[..., 1], 1e-5)).astype(
            np.float32)
        wgt = (m > 0.6).astype(np.float32)
        sig_bg = 0.07 * iod
        fine_y = cv2.GaussianBlur(y, (0, 0), 0.7)
        fine_rg = cv2.GaussianBlur(rg, (0, 0), 1.0)
        # the skin level around, edge-aware: across the edge of a shadow (beside the nose,
        # at an eye corner) a plain blur makes the dark side look like a spot (round 4)
        # A median keeps a step where it is and ignores a spot smaller than half its
        # window; then a light blur. (uint8 in 1/128 log steps: medianBlur's large kernels)
        filled = np.where(wgt > 0, y, _nc_blur(y, wgt, sig_bg)).astype(np.float32)
        mid = float(np.median(filled[valid]))
        # 1/128 log steps, or coarser where the skin spans more than two stops of log
        # light round its median: sunlit skin above the range was clipped to one level
        # and every mark on it read as lighter than the skin (9369's temple)
        span = float(np.max(np.abs(np.percentile(filled[valid], [0.5, 99.5]) - mid)))
        st = max(1.0 / 128, span / 127)
        q = np.clip(np.round((filled - mid) / st + 128), 0, 255).astype(np.uint8)
        k = max(3, int(round(BG_MEDIAN * iod)) | 1)
        bg_y = (cv2.medianBlur(q, k).astype(np.float32) - 128) * st + mid
        # a band of light narrower than half the window (9369: the sunlit temple of a
        # turned head) takes the shade's level, and its marks read as lighter than the
        # skin: there a smaller window holds the band's own level
        k_s = max(3, int(round(BG_MEDIAN_NARROW * iod)) | 1)
        bg_s = (cv2.medianBlur(q, k_s).astype(np.float32) - 128) * st + mid
        bg_y = np.where(np.abs(bg_s - bg_y) > BG_BAND, bg_s, bg_y).astype(np.float32)
        bg_y = cv2.GaussianBlur(bg_y, (0, 0), max(1.0, 0.02 * iod))
        dark = bg_y - fine_y
        red = fine_rg - _nc_blur(rg, wgt, sig_bg)
        sd = _robust_sigma(dark[valid], 0.008)
        sr = _robust_sigma(red[valid], 0.006)
        zd, zr = np.maximum(dark / sd, 0), np.maximum(red / sr, 0)
        z = np.sqrt(zd * zd + zr * zr) * valid
        # a spot must also be visible: about 3 % darker or 2 % redder at least
        seen = (dark > 0.04) | (red > 0.025)
        # a raised bump of skin colour (closed comedo, 9369's temple) is neither darker nor
        # redder: it shows as a highlight right beside a shadow
        pk_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(BUMP_REACH * iod) | 1),) * 2)
        # at the bump's own scale, where pores (finer) have faded
        bump_y = cv2.GaussianBlur(y, (0, 0), max(0.7, BUMP_SCALE * iod)) - bg_y
        lit, shade = np.maximum(bump_y, 0), np.maximum(-bump_y, 0)
        # both sides about as strong: a dark spot has shade only, a glint light only
        dl, ds = cv2.dilate(lit, pk_), cv2.dilate(shade, pk_)
        balance = np.minimum(dl, ds) / np.maximum(np.maximum(dl, ds), 1e-6)
        # the bump's light-and-shade energy, as compact as the bump itself
        sb = max(0.7, BUMP_SCALE * iod)
        energy = np.sqrt(cv2.GaussianBlur(bump_y * bump_y, (0, 0), sb))
        pair = energy * balance
        # pores make small pairs everywhere: measured against the face's own
        pm_ = float(np.median(pair[valid])) if valid.any() else 0.0
        zb = BUMP_GAIN * np.maximum(pair - pm_, 0) / _robust_sigma(pair[valid], 0.004) * valid
        bumpy = zb > z
        z = np.maximum(z, zb)
        seen |= pair > BUMP_SEEN
        seeds = (z > thr) & seen
        low_mask = (z > max(0.5 * thr, 2.5)) & valid
        # dense acne joins up at the low threshold: split where z falls well below the
        # nearest peak, then give each piece back the part of its blob round it
        kz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (max(3, int(SPLIT_REACH * iod) | 1),) * 2)
        cores = low_mask & (z >= SPLIT * cv2.dilate(z, kz))
        _, lab = cv2.connectedComponents(cores.astype(np.uint8), connectivity=8)
        lab = lab.astype(np.int32)
        k3 = np.ones((3, 3), np.uint8)
        for _ in range(max(2, int(0.05 * iod))):
            grown = cv2.dilate(lab.astype(np.float32), k3).astype(np.int32)
            free = (lab == 0) & low_mask & (grown > 0)
            if not free.any():
                break
            lab[free] = grown[free]
        n = int(lab.max()) + 1
        ys_, xs_ = np.nonzero(lab)
        li = lab[ys_, xs_]
        area_ = np.bincount(li, minlength=n)
        stats = np.zeros((n, 5), np.int64)
        x_lo, y_lo = np.full(n, 1 << 30), np.full(n, 1 << 30)
        x_hi, y_hi = np.full(n, -1), np.full(n, -1)
        np.minimum.at(x_lo, li, xs_)
        np.minimum.at(y_lo, li, ys_)
        np.maximum.at(x_hi, li, xs_)
        np.maximum.at(y_hi, li, ys_)
        stats[:, 0], stats[:, 1] = x_lo, y_lo
        stats[:, 2], stats[:, 3] = x_hi - x_lo + 1, y_hi - y_lo + 1
        stats[:, 4] = area_
        stats[area_ == 0] = 0
        cents = np.zeros((n, 2), np.float64)
        ok_ = area_ > 0
        cents[ok_, 0] = np.bincount(li, xs_, n)[ok_] / area_[ok_]
        cents[ok_, 1] = np.bincount(li, ys_, n)[ok_] / area_[ok_]
        if n <= 1:
            continue
        peak = np.zeros(n, np.float32)
        np.maximum.at(peak, lab[seeds], z[seeds])
        cands = []
        for i in np.argsort(-peak):
            if i == 0 or peak[i] <= 0 or len(cands) >= MAX_SPOTS_PER_FACE:
                continue
            area = stats[i, cv2.CC_STAT_AREA]
            diam = 2 * np.sqrt(area / np.pi)
            d_iod = diam / iod
            bx, by_, bw, bh = stats[i, :4]
            blob = lab[by_:by_ + bh, bx:bx + bw] == i
            if not SIZE_RANGE[0] <= d_iod <= SIZE_RANGE[1]:
                continue
            if area >= 5:
                mu = cv2.moments(blob.astype(np.uint8), binaryImage=True)
                cov = np.array([[mu["mu20"], mu["mu11"]], [mu["mu11"], mu["mu02"]]]) / area
                ev = np.linalg.eigvalsh(cov)
                if np.sqrt(ev[1] / max(ev[0], 1e-6)) > MAX_ELONGATION:
                    continue  # a crease, a hair, an edge
            core_d = float(dark[by_:by_ + bh, bx:bx + bw][blob].max())
            core_zd = float(zd[by_:by_ + bh, bx:bx + bw][blob].max())
            core_zr = float(zr[by_:by_ + bh, bx:bx + bw][blob].max())
            if core_d > MOLE_DARK and core_zr < 0.5 * core_zd:
                kind = "mole"
            elif bumpy[by_:by_ + bh, bx:bx + bw][blob].mean() > 0.5:
                kind = "bump"
            else:
                kind = "red" if core_zr > core_zd else "spot"
            cands.append((i, cents[i], diam, d_iod, kind, float(peak[i])))
        # dense acne: bumps with other bumps close by are healed as one patch, piece by
        # piece over the whole patch (round 5: 9369's temple, 30 found, 1 healed)
        bumps = [c for c in cands if c[4] == "bump"]
        dense_bumps: list = []  # the bumps a patch was made of, to name doubtful ones
        if len(bumps) >= 3:
            pts_ = np.array([c[1] for c in bumps], np.float32)
            dd_ = np.hypot(pts_[:, None, 0] - pts_[None, :, 0], pts_[:, None, 1] - pts_[None, :, 1])
            dense_ = (dd_ < CLUSTER_NEAR * iod).sum(1) - 1 >= 2
            if dense_.any():
                ids_ = [bumps[k][0] for k in np.nonzero(dense_)[0]]
                dense_bumps = [bumps[k] for k in np.nonzero(dense_)[0]]
                patch = cv2.dilate(np.isin(lab, ids_).astype(np.uint8), cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (max(3, int(0.04 * iod) | 1),) * 2)) > 0
                patch &= valid
                cands = [c for c in cands if c[0] not in set(ids_)]
                step = CLUSTER_STEP * iod
                pk_c = max(bumps[k][5] for k in np.nonzero(dense_)[0])
                for qy in np.arange(step / 2, patch.shape[0], step):
                    for qx in np.arange(step / 2, patch.shape[1], step):
                        if patch[int(qy), int(qx)]:
                            cands.append((ids_[0], (float(qx), float(qy)), step * 1.15,
                                          step * 1.15 / iod, "cluster", pk_c))
        # a mole is large, or alone; small dark marks near each other are freckles
        dark_at = [c[1] for c in cands if c[4] in ("mole", "spot")]
        for k, (i, cen, diam, d_iod, kind, pk) in enumerate(cands):
            if kind != "mole":
                continue
            alone = sum(np.hypot(*(np.asarray(q) - cen)) < MOLE_ALONE * iod
                        for q in dark_at) <= 1
            if d_iod < MOLE_MIN and not alone:
                cands[k] = (i, cen, diam, d_iod, "freckle", pk)
        # clean skin to copy from: no feature, hair, crop edge or other mark within reach
        clean = valid.copy()
        marks = np.isin(lab, [c[0] for c in cands])
        near_marks = cv2.dilate(marks.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        clean &= ~near_marks
        clean[[0, -1], :] = False
        clean[:, [0, -1]] = False
        room = cv2.distanceTransform(clean.astype(np.uint8), cv2.DIST_L2, 5)
        low_y = cv2.GaussianBlur(y, (0, 0), 1.5)
        low_rg = cv2.GaussianBlur(rg, (0, 0), 1.5)
        # the skin's own fine texture and colour, to tell a busy or off-colour rim (hair,
        # fabric, an edge) from skin
        busy = np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.0))
        tex = max(float(np.median(busy[valid])), 1e-4)
        # ... and the skin's colour where the spot is: sunlit skin is far paler than the
        # face's median and was taken for 'not skin' (9369's lit temple)
        near_rg = _nc_blur(rg, valid.astype(np.float32), max(1.0, RIM_NEAR * iod))
        # a patch's pieces cover dense acne, however many; single spots are capped
        pieces = [c for c in cands if c[4] == "cluster"]
        single = [c for c in cands if c[4] != "cluster"]
        # (counted among the spots that pass the checks: weak candidates on sunlit skin
        # left alone must not push real acne elsewhere out, 9369)
        single = sorted(single, key=lambda c: -c[5])
        n_sure = over = 0
        cands = single + pieces
        doubtful_pieces: list = []
        hh, ww = y.shape
        yy_, xx_ = np.mgrid[0:hh, 0:ww].astype(np.float32)
        dropped = 0
        for _i, (cx, cy), diam, d_iod, kind, pk in cands:
            fx, fy = (x0 + (cx + 0.5) / sx) / w, (y0 + (cy + 0.5) / sy) / h
            b = Blemish(x=float(fx), y=float(fy), diameter_iod=float(d_iod), kind=kind,
                        score=pk, face=fi)
            piece = kind == "cluster"
            if not piece and n_sure >= MAX_SPOTS_SURE:
                over += 1
                continue
            if kind == "mole" and not _mole_wanted(include_moles, fx, fy, d_iod * iod_px,
                                                    w, h):
                res.kept.append(b)
                continue
            r_w = 0.75 * diam + 1.0  # a margin round the visible edge (work px)
            r_px = r_w / sx
            b.heal_radius = float(min(max(r_px, 1.5) / w, 0.25))
            r_h = r_w * 1.2  # lumora.single.heal widens the hole by 1.2
            rr = np.hypot(xx_ - cx, yy_ - cy)
            ring = (rr > r_h) & (rr <= 2.2 * r_h)
            # the rim without the other marks: in dense acne every spot's neighbours are
            # spots too (round 5, 9369: 30 bumps found, 1 healed)
            rim = ring & valid & ~near_marks
            src = None
            # the heal rebuilds the mark from its rim: a rim on an eye, lip or hair would
            # carry that colour in (the orange disc beside the nose on 9390)
            why = "rim not plain skin of the face's colour (an edge, hair, a feature)"
            ref_rg = float(near_rg[int(np.clip(round(cy), 0, hh - 1)),
                                   int(np.clip(round(cx), 0, ww - 1))])
            if kind == "cluster":  # its rim is its neighbours: skin is what is asked
                rim = ring & valid
                sure = rim.sum() >= 8 and (m[ring] > 0.5).mean() >= 0.95 and abs(
                    float(np.median(rg[rim])) - ref_rg) <= RIM_COLOUR
                kind = b.kind = "bump"
            else:
                sure = (rim.sum() >= 8 and (m[ring] > 0.5).mean() >= RIM_SKIN
                        and float(np.median(busy[rim])) <= RIM_TEXTURE * tex
                        and abs(float(np.median(rg[rim])) - ref_rg) <= RIM_COLOUR)
            if sure:
                # light falling off across the rim: the spot sits on a shadow's edge (side
                # of the nose, eye corner, nostril rim), where a heal leaves a pale disc
                # (on the whole ring: a piece split off a spot has only one side as rim)
                rw = (rr > r_h) & (rr <= max(2.2 * r_h, 0.1 * iod)) & valid
                ax_, ay_ = xx_[rw] - cx, yy_[rw] - cy
                a = np.stack([ax_, ay_, np.ones_like(ax_)], 1)
                coef = np.linalg.lstsq(a, low_y[rw], rcond=None)[0]
                # a smooth fall-off of light is fine (the heal follows it); a step is not
                step_ = np.abs(low_y[rw] - a @ coef)
                sure = float(np.percentile(step_, 90)) <= EDGE_STEP
                if not sure:
                    why = "near a shadow's edge"
            if sure:
                ty, trg = float(low_y[rim].mean()), float(low_rg[rim].mean())
                best = np.inf
                for dist in SOURCE_DIST:
                    for a in np.arange(16) * (np.pi / 8):
                        qx, qy = cx + dist * r_h * np.cos(a), cy + dist * r_h * np.sin(a)
                        ix, iy = int(round(qx)), int(round(qy))
                        if not (0 <= ix < ww and 0 <= iy < hh):
                            continue
                        if room[iy, ix] < SOURCE_MARGIN * r_h:
                            continue
                        dy_ = abs(float(low_y[iy, ix]) - ty)
                        drg = abs(float(low_rg[iy, ix]) - trg)
                        if dy_ > SOURCE_MAX_DIFF[0] or drg > SOURCE_MAX_DIFF[1]:
                            continue
                        cost = (dy_ / SOURCE_MAX_DIFF[0]) ** 2 + (drg / SOURCE_MAX_DIFF[1]) \
                            ** 2 + 0.02 * dist
                        if cost < best:
                            best, src = cost, (qx - cx, qy - cy)
            if not sure:
                dropped += 1
                if piece:  # named by the bumps under it, below
                    doubtful_pieces.append(((cx, cy), why))
                else:
                    res.doubtful.append((_at_peak(b, lab, _i, z, x0, y0, sx, sy, w, h), why))
                continue
            res.found.append(b)
            n_sure += not piece
            fade = freckles if b.kind == "freckle" else 1.0
            if fade <= 0:
                continue
            res.spots.append(HealSpot(points=[(b.x, b.y)],
                                      radius=float(min(max(r_px, 1.5) / w, 0.25)),
                                      source=None if src is None else (
                                          float(src[0] / sx / w), float(src[1] / sy / h)),
                                      strength=float(min(fade, 1.0)), by="blemish"))
        if over:
            res.notes.append(f"face {fi}: more spots than skin has; only the "
                             f"{MAX_SPOTS_SURE} clearest healed, {over} weaker left")
        # a doubtful piece of a patch is listed as the bumps it covers, each at its own
        # centre and once (round 9, 9369: grid points 20 px apart missed the pimples)
        reach = CLUSTER_STEP * iod
        seen_ids: set = set()
        for (pcx, pcy), why in doubtful_pieces:
            for i, (bx_, by_c), _diam, d_iod, _k, pk in dense_bumps:
                if i in seen_ids or np.hypot(bx_ - pcx, by_c - pcy) > reach:
                    continue
                seen_ids.add(i)
                bb = Blemish(x=0.0, y=0.0, diameter_iod=float(d_iod), kind="bump", score=pk,
                             face=fi)
                res.doubtful.append((_at_peak(bb, lab, i, z, x0, y0, sx, sy, w, h), why))
        if dropped:
            who = f"face {fi}" if fi >= 0 else "body"
            res.notes.append(f"{who}: {dropped} doubtful spot(s) left alone (rim not plain "
                             "skin: an edge, hair, a feature; no clean skin round it)")
    # doubtful spots are for the AI to point heals at: centred and sized at full size,
    # each mark once
    listed: list[tuple[Blemish, str]] = []
    for b0, why in sorted(res.doubtful, key=lambda d: -d[0].score):
        iod_f = _face_iod(faces[b0.face])[2] * w_full if 0 <= b0.face < len(faces) else None
        b = refine_on_full(img, b0, iod_f)
        if b is None:
            continue
        r = (b.heal_radius or 0.0) * w_full
        if any(np.hypot((b.x - o.x) * w_full, (b.y - o.y) * h_full)
               < max(r, (o.heal_radius or 0.0) * w_full) for o, _ in listed):
            continue
        listed.append((b, why))
    res.doubtful = sorted(listed, key=lambda d: -(d[0].contrast or 0.0))
    return res
