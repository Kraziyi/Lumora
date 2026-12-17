"""Find stray hairs (flyaways) to heal: thin strands over the backdrop around the head and
across the skin (issue #159).

A strand is a thin line, darker or lighter than what is around it, in an area that is
otherwise smooth: plain backdrop or skin. Per face, at a fixed scale (the interocular
distance, IOD), a ridge filter (Hessian eigenvalues) at a fine scale finds line pixels; a
line must respond more at the fine scale than at a coarser one (hair is thin, creases and
edges are broad) and stand out against a median-filtered copy of the image (which has the
strands removed). Long thin components become heal strokes (by="hair"). Hair masses,
eyebrows, lashes and textured backgrounds are left alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.params import HealSpot

__all__ = ["StrayHairResult", "detect_stray_hairs"]

WORK_IOD = 160.0
MIN_IOD = 50.0
FINE_SIGMA = 1.0
COARSE_SIGMA = 2.5
MIN_LENGTH = 0.2  # IOD
MIN_ELONGATION = 5.0
MIN_CONTRAST = 0.04  # log luminance against the strand-free (median) copy
SMOOTH_MAX = 0.03  # texture of the surroundings for an area to count as plain
FEATURES = ("eyes", "brows", "lips", "teeth")
MAX_STROKES_PER_FACE = 80


@dataclass
class StrayHairResult:
    strokes: list[HealSpot] = field(default_factory=list)
    found: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"heal": [s.model_dump(mode="json") for s in self.strokes],
                "found": self.found, "notes": self.notes}


def _hessian_line(y: np.ndarray, sig: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale-normalised line strength and its sign (+1 dark line, -1 light line)."""
    g = cv2.GaussianBlur(y, (0, 0), sig)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    tr, det_root = dxx + dyy, np.sqrt((dxx - dyy) ** 2 + 4 * dxy * dxy)
    l1, l2 = (tr + det_root) / 2, (tr - det_root) / 2
    big = np.where(np.abs(l1) > np.abs(l2), l1, l2)
    small = np.where(np.abs(l1) > np.abs(l2), l2, l1)
    strength = (np.abs(big) - np.abs(small)) * sig * sig
    return strength.astype(np.float32), np.sign(big).astype(np.float32)


def _polyline(xs: np.ndarray, ys: np.ndarray, step: float) -> list[tuple[float, float]]:
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    t = (pts - c) @ vt[0]
    edges = np.arange(t.min(), t.max() + step, step)
    out = []
    for a, b in zip(edges, edges[1:], strict=False):
        sel = (t >= a) & (t < b + (1e-9 if b >= t.max() else 0))
        if sel.any():
            out.append(tuple(pts[sel].mean(0)))
    if len(out) == 1:
        out.append(out[0])
    return out


def detect_stray_hairs(img: np.ndarray, masks: Mapping[str, np.ndarray], faces: Sequence,
                       sensitivity: float = 0.5) -> StrayHairResult:
    """Stray hair strands near each face of linear working-space `img`."""
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    res = StrayHairResult()
    if not faces:
        res.notes.append("no face: nothing to look at")
        return res
    thr = 8.0 - 4.0 * float(np.clip(sensitivity, 0, 1))
    for fi, face in enumerate(faces):
        lm = face.landmarks
        el, er = np.array(lm["eye_left"]), np.array(lm["eye_right"])
        iod_px = float(np.hypot(*((er - el) * (w, h))))
        if iod_px < MIN_IOD:
            res.notes.append(f"face {fi}: too small ({iod_px:.0f} px between the eyes)")
            continue
        mid = (el + er) / 2 * (w, h)
        x0, x1 = int(max(0, mid[0] - 2.4 * iod_px)), int(min(w, mid[0] + 2.4 * iod_px))
        y0, y1 = int(max(0, mid[1] - 2.0 * iod_px)), int(min(h, mid[1] + 1.8 * iod_px))
        s = min(1.0, WORK_IOD / iod_px)
        size = (max(8, round((x1 - x0) * s)), max(8, round((y1 - y0) * s)))
        sx, sy = size[0] / (x1 - x0), size[1] / (y1 - y0)
        c = cv2.resize(img[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
        iod = iod_px * s

        def sub(m, _x0=x0, _x1=x1, _y0=y0, _y1=y1, _size=size):
            m = np.asarray(m, np.float32)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            return cv2.resize(m[_y0:_y1, _x0:_x1], _size, interpolation=cv2.INTER_AREA)

        y = np.log(np.maximum(luminance(c), 1e-5)).astype(np.float32)
        med = cv2.medianBlur(y, 5)
        contrast = np.abs(med - cv2.GaussianBlur(y, (0, 0), 0.5))
        texture = cv2.GaussianBlur(np.abs(med - cv2.GaussianBlur(med, (0, 0), 2.0)),
                                   (0, 0), 4.0)
        plain = texture < SMOOTH_MAX
        feat = np.zeros(y.shape, np.float32)
        for k in FEATURES:
            if k in masks:
                feat = np.maximum(feat, sub(masks[k]))
        grow = max(3, int(round(0.15 * iod)) | 1)
        feat = cv2.dilate((feat > 0.2).astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0
        allowed = plain & ~feat
        if allowed.sum() < 100:
            continue
        fine, sign = _hessian_line(y, FINE_SIGMA)
        coarse, _ = _hessian_line(y, COARSE_SIGMA)
        sd = max(1.4826 * float(np.median(np.abs(fine[allowed] - np.median(
            fine[allowed])))), 1e-3)
        z = fine / sd
        thin = fine > 1.2 * coarse
        cand = (z > 0.6 * thr) & thin & allowed & (contrast > 0.75 * MIN_CONTRAST)
        seeds = (z > thr) & (contrast > MIN_CONTRAST)
        n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
        count = 0
        for i in range(1, n):
            if count >= MAX_STROKES_PER_FACE:
                break
            comp = lab == i
            if not (seeds & comp).any():
                continue
            ys_, xs_ = np.nonzero(comp)
            if len(xs_) < 6:
                continue
            pts = np.stack([xs_, ys_], 1).astype(np.float64)
            cov = np.cov((pts - pts.mean(0)).T)
            ev = np.linalg.eigvalsh(cov)
            length = 4 * np.sqrt(max(ev[1], 0))
            if length / iod < MIN_LENGTH or np.sqrt(ev[1] / max(ev[0], 1e-3)) < \
                    MIN_ELONGATION:
                continue
            sgn = float(np.sign(np.median(sign[comp])))
            poly = _polyline(xs_.astype(np.float64), ys_.astype(np.float64), 0.06 * iod)
            pts_n = [((x0 + (px + 0.5) / sx) / w, (y0 + (py + 0.5) / sy) / h)
                     for px, py in poly]
            r = (2.0 / sx + 1.0) / w
            res.strokes.append(HealSpot(type="stroke", points=pts_n,
                                        radius=float(min(r, 0.25)), by="hair"))
            res.found.append({"face": fi, "length_iod": round(float(length / iod), 3),
                              "tone": "dark" if sgn > 0 else "light",
                              "points": [[round(a, 5), round(b, 5)] for a, b in pts_n]})
            count += 1
    return res
