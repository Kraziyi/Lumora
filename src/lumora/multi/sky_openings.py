"""Sky mask from where the stars move, for skies seen through an arch or beside a steep rock.

`sky_mask_from_motion` gives every column one horizon, which is robust with few stars but
cannot show an opening under an arch, and smooths a steep rock away. In a trail sequence the
stars themselves draw the sky: over the frames they pass almost everywhere in it and nowhere
on the ground. Where they pass is the seed; colour and edges of the static picture (graph
cut) then place the border. Moving shadows of the moon also flicker, but have the colour of
the rock they lie on.

It only answers when the stars are dense enough to be sure, else None and the horizon stays.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from lumora.core.color import luminance

MAX_SAMPLES = 48  # frames looked at, spread over the sequence
STAR = 5.0  # times the local noise
MIN_DENSITY = 0.08  # share of sky pixels a star must have touched
MIN_AGREE = 0.7  # of the horizon's sky must stay sky: a starless cloud bank is not rock


def _disc(size: float) -> np.ndarray:
    n = max(3, round(size) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def _star_touched(frames: Sequence[np.ndarray], still: np.ndarray) -> np.ndarray:
    """H x W 0/1: pixels lit by something small that is not in the static picture."""
    base = luminance(still).astype(np.float32)
    touched = np.zeros(base.shape, np.float32)
    for f in frames:
        d = luminance(f).astype(np.float32) - base
        d -= cv2.medianBlur(d, 5)
        size = np.abs(d)
        noise = 1.4826 * cv2.blur(np.minimum(size, np.percentile(size, 95)), (31, 31))
        touched[d > STAR * noise + 1e-7] = 1
    return touched


def sky_mask_from_stars(frames: Sequence[np.ndarray], horizon: np.ndarray,
                        max_side: int = 800) -> np.ndarray | None:
    """Sky mask (H x W, 0..1) following openings and steep edges, or None when the stars do
    not tell. horizon: the per-column mask of `sky_mask_from_motion`, as a cross-check."""
    n = len(frames)
    if n < 3:
        return None
    h, w = frames[0].shape[:2]
    s = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    idx = np.unique(np.linspace(0, n - 1, min(n, MAX_SAMPLES)).round().astype(int))
    small = [cv2.resize(frames[i].astype(np.float32), size, interpolation=cv2.INTER_AREA)
             for i in idx]
    still = np.median(np.stack(small), axis=0).astype(np.float32)
    old = cv2.resize(horizon.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
    if not old.any() or old.all():
        return None

    touched = _star_touched(small, still)
    r = max(size) / 100
    density = cv2.GaussianBlur(touched, (0, 0), r)
    usual = float(np.median(density[old]))
    if usual < MIN_DENSITY:
        return None
    likely = density > 0.5 * usual
    label = np.where(likely, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    core = cv2.erode(likely.astype(np.uint8), _disc(3 * r), borderType=cv2.BORDER_CONSTANT,
                     borderValue=1) > 0
    label[core] = cv2.GC_FGD
    label[density < 0.05 * usual] = cv2.GC_BGD
    if not core.any() or not (label == cv2.GC_BGD).any():
        return None
    picture = np.log2(np.maximum(cv2.medianBlur(still, 5), 1e-5))
    lo, hi = np.percentile(picture, [0.5, 99.5])
    picture = np.clip((picture - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    cv2.setRNGSeed(0)  # the graph cut starts from random clusters
    cv2.grabCut(picture, label, None, np.zeros((1, 65)), np.zeros((1, 65)), 4,
                cv2.GC_INIT_WITH_MASK)
    sky = np.isin(label, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)

    least = 4 * r * r
    count, part, stats, _ = cv2.connectedComponentsWithStats(sky, connectivity=4)
    for i in range(1, count):  # sky without stars is not sky
        here = part == i
        if stats[i, cv2.CC_STAT_AREA] < least or touched[here].mean() < 0.5 * usual:
            sky[here] = 0
    count, part, stats, _ = cv2.connectedComponentsWithStats(1 - sky, connectivity=8)
    for i in range(1, count):  # specks inside the sky
        if stats[i, cv2.CC_STAT_AREA] < least:
            sky[part == i] = 1
    if (sky[old] > 0).mean() < MIN_AGREE:
        return None
    mask = cv2.resize(sky.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(mask, (0, 0), max(1.0, max(h, w) / 800))
