"""Find skin blemishes (acne, red marks, small dark spots) to heal (issue #126 / #51).

Smoothing sliders cannot remove a spot: a spot is a small, locally darker or redder blob,
and healing (copying clean skin over it) is what a retoucher does. This module finds them;
`lumora.single.heal` removes them. Detection is deterministic and runs on the source frame,
so the spots become `EditParams.heal` entries (by="blemish") that the photographer can see,
keep or delete.

Per face, in its own scale (the interocular distance, IOD): the skin is compared with a
smooth estimate of itself made only from skin (normalised convolution, so eyes, brows,
lips and hair do not leak in). Luminance darker than that, or redder (log R/G), by more
than `threshold` robust standard deviations of the skin's own texture makes a candidate.
A candidate is kept when it is round (creases and hairs are long), between about 2 % and
12 % of the IOD across, and surrounded by skin. Moles (much darker, not red) are kept on
the photo unless asked, as they are part of a person's identity.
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
MOLE_DARK = 0.35  # log darkness of a mole's core (about 30 % darker than the skin)
MAX_SPOTS_PER_FACE = 300
FEATURES = ("eyes", "brows", "lips", "teeth")


@dataclass
class Blemish:
    x: float  # normalised centre
    y: float
    diameter_iod: float
    kind: str  # "spot" (darker) | "red" | "mole"
    score: float  # peak contrast in robust standard deviations
    face: int

    def to_json(self) -> dict:
        return {"x": round(self.x, 5), "y": round(self.y, 5),
                "diameter_iod": round(self.diameter_iod, 4), "kind": self.kind,
                "score": round(self.score, 1), "face": self.face}


@dataclass
class BlemishResult:
    spots: list[HealSpot] = field(default_factory=list)
    found: list[Blemish] = field(default_factory=list)
    kept: list[Blemish] = field(default_factory=list)  # moles left alone
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"heal": [s.model_dump(mode="json") for s in self.spots],
                "found": [b.to_json() for b in self.found],
                "kept_moles": [b.to_json() for b in self.kept], "notes": self.notes}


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


def detect_blemishes(img: np.ndarray, masks: Mapping[str, np.ndarray], faces: Sequence,
                     sensitivity: float = 0.5, include_moles: bool = False,
                     include_body: bool = True) -> BlemishResult:
    """Blemishes on the skin of each face in linear working-space `img`.

    masks: needs "skin" (from `compute_masks`); "eyes", "brows", "lips", "teeth" are kept
           clear when present. Masks of another resolution are resized.
    faces: `lumora.masks.portrait.Face` list (landmarks normalised to the image).
    include_body: also the skin away from the faces (neck, shoulders, arms), at the scale
           of the largest face; reported with face = -1.
    """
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
        feat = np.zeros_like(skin)
        for k in FEATURES:
            if k in masks:
                feat = np.maximum(feat, sub(masks[k]))
        grow = max(3, int(round(0.08 * iod)) | 1)
        feat = cv2.dilate((feat > 0.25).astype(np.uint8), np.ones((grow, grow), np.uint8))
        if face is not None:
            # nostrils: dark, round, on skin; keep clear of the area under the nose tip
            el, er, _ = _face_iod(face)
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
        dark = _nc_blur(y, wgt, sig_bg) - fine_y
        red = fine_rg - _nc_blur(rg, wgt, sig_bg)
        sd = _robust_sigma(dark[valid], 0.008)
        sr = _robust_sigma(red[valid], 0.006)
        zd, zr = np.maximum(dark / sd, 0), np.maximum(red / sr, 0)
        z = np.sqrt(zd * zd + zr * zr) * valid
        # a spot must also be visible: about 3 % darker or 2 % redder at least
        seen = (dark > 0.04) | (red > 0.025)
        seeds = (z > thr) & seen
        n, lab, stats, cents = cv2.connectedComponentsWithStats(
            ((z > max(0.5 * thr, 2.5)) & valid).astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        peak = np.zeros(n, np.float32)
        np.maximum.at(peak, lab[seeds], z[seeds])
        count = 0
        for i in np.argsort(-peak):
            if i == 0 or peak[i] <= 0 or count >= MAX_SPOTS_PER_FACE:
                continue
            area = stats[i, cv2.CC_STAT_AREA]
            diam = 2 * np.sqrt(area / np.pi)
            d_iod = diam / iod
            if not SIZE_RANGE[0] <= d_iod <= SIZE_RANGE[1]:
                continue
            bx, by_, bw, bh = stats[i, :4]
            blob = lab[by_:by_ + bh, bx:bx + bw] == i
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
            else:
                kind = "red" if core_zr > core_zd else "spot"
            cx, cy = cents[i]
            fx, fy = (x0 + (cx + 0.5) / sx) / w, (y0 + (cy + 0.5) / sy) / h
            b = Blemish(x=float(fx), y=float(fy), diameter_iod=float(d_iod), kind=kind,
                        score=float(peak[i]), face=fi)
            if kind == "mole" and not include_moles:
                res.kept.append(b)
                continue
            count += 1
            res.found.append(b)
            r_px = (0.75 * diam + 1.0) / sx  # a margin round the visible edge
            res.spots.append(HealSpot(points=[(b.x, b.y)],
                                      radius=float(min(max(r_px, 1.5) / w, 0.25)),
                                      by="blemish"))
    return res
