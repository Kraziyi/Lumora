"""Bracketed exposure merge.

Two modes:
- `merge_radiance`: linear HDR for grading. Each frame is divided by its exposure and the
  frames are averaged with weights proportional to exposure (signal-to-noise) that roll off
  near clipping. Output is scaled to the reference frame's exposure.
- `fuse`: Mertens exposure fusion -> display-ready, natural look, no tone mapping needed.

Ghost removal (moving clouds, water, people, birds): `ghost_masks` predicts each frame from
the reference frame and its relative exposure and marks pixels that disagree. Masked pixels
are taken from the reference only. Exposures come from EXIF or, without it, from
`estimate_exposures` (robust ratios between frames sorted by brightness).

Which mode, which reference and whether to deghost are decisions (lumora.ai.hdr); this
module only measures and executes.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.multi.align import align_stack

LO = 0.004  # below this (linear) a pixel is mostly noise
HI = 0.9  # above this a channel may be clipped
CLIP_START, CLIP_END = 0.85, 0.98  # weight roll-off towards clipping
GHOST_TOL = 0.35  # relative difference between prediction and frame that counts as motion


def default_reference(exposures: Sequence[float]) -> int:
    """Index of the median exposure."""
    order = np.argsort(exposures)
    return int(order[(len(order) - 1) // 2 if len(order) % 2 == 0 else len(order) // 2])


def estimate_exposures(frames: Sequence[np.ndarray], ref_index: int | None = None,
                       max_side: int = 512) -> list[float]:
    """Relative exposure of each frame (reference = 1) from the frames alone.

    Frames are sorted by brightness and neighbouring pairs compared on pixels that are
    well exposed in both; the ratios are chained.
    """
    lums = [_small(luminance(f), max_side) for f in frames]
    order = np.argsort([float(np.mean(y)) for y in lums])
    rel = np.ones(len(frames))
    for a, b in zip(order, order[1:], strict=False):
        ya, yb = lums[a], lums[b]
        ok = (ya > LO) & (ya < HI) & (yb > LO) & (yb < HI)
        if ok.sum() < 50:
            raise ValueError("frames do not overlap in exposure; pass exposure times")
        rel[b] = rel[a] * float(np.median(yb[ok] / ya[ok]))
    ref = default_reference(rel) if ref_index is None else ref_index
    return [float(r / rel[ref]) for r in rel]


def _small(y: np.ndarray, max_side: int) -> np.ndarray:
    h, w = y.shape
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        y = cv2.resize(y, (max(1, int(w * s)), max(1, int(h * s))),
                       interpolation=cv2.INTER_AREA)
    return y


def _resolve(frames: Sequence[np.ndarray], exposures: Sequence[float] | None,
             ref_index: int | None) -> tuple[list[float], int]:
    if exposures is not None and len(exposures) != len(frames):
        raise ValueError("one exposure time per frame")
    if exposures is None:
        exposures = estimate_exposures(frames, ref_index)
    ref = default_reference(exposures) if ref_index is None else ref_index
    if not 0 <= ref < len(frames):
        raise ValueError(f"reference {ref} out of range")
    return [float(t) for t in exposures], ref


def ghost_masks(frames: Sequence[np.ndarray], exposures: Sequence[float] | None = None,
                ref_index: int | None = None, tol: float = GHOST_TOL,
                grow_px: int = 3) -> list[np.ndarray]:
    """Per-frame motion masks (H x W, 0..1, feathered); the reference's mask is all zero."""
    exposures, ref = _resolve(frames, exposures, ref_index)
    y_ref = luminance(frames[ref])
    ref_ok = (y_ref > LO) & (y_ref < HI)
    radiance_ref = y_ref / exposures[ref]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
    masks = []
    for i, f in enumerate(frames):
        if i == ref:
            masks.append(np.zeros(y_ref.shape, np.float32))
            continue
        pred = np.clip(radiance_ref * exposures[i], 0, 1)
        act = np.clip(luminance(f), 0, 1)
        diff = np.abs(act - pred) / np.maximum(np.maximum(pred, act), 2 * LO)
        raw = (ref_ok & (diff > tol)).astype(np.uint8)
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        raw = cv2.dilate(raw, k)
        soft = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), max(grow_px / 3, 0.5))
        masks.append(np.clip(soft, 0, 1).astype(np.float32))
    return masks


def _weight(f: np.ndarray) -> np.ndarray:
    """1 for unclipped pixels, rolling off to 0 as any channel approaches clipping."""
    peak = f.max(axis=2)
    t = np.clip((peak - CLIP_START) / (CLIP_END - CLIP_START), 0, 1)
    return (1.0 - t * t * (3 - 2 * t)).astype(np.float32)


def merge_radiance(frames: list[np.ndarray], exposure_s: Sequence[float] | None,
                   align: bool = True, ref_index: int | None = None,
                   deghost: bool = False, *, device: str | None = None) -> np.ndarray:
    """Linear HDR merge, scaled to the reference exposure. exposure_s=None: estimate."""
    from lumora.multi.observe import observe_stack

    if align:
        _, ref0 = _resolve(frames, exposure_s, ref_index)
        frames = align_stack(frames, ref_index=ref0)
    observe_stack(frames, ref_index, hdr=True, exposures=exposure_s)
    exposures, ref = _resolve(frames, exposure_s, ref_index)
    from lumora.accel.photo import photo_device

    backend = photo_device(device)
    if backend != "cpu":
        import torch

        from lumora.accel.hdr import merge

        try:
            return merge(frames, exposures, ref, deghost, backend)
        except torch.OutOfMemoryError:
            pass  # Retry the whole operation with the reference implementation.

    masks = ghost_masks(frames, exposures, ref) if deghost else None
    num = np.zeros(frames[0].shape, np.float64)
    den = np.zeros(frames[0].shape[:2], np.float64)
    for i, (f, t) in enumerate(zip(frames, exposures, strict=True)):
        w = _weight(f) * t
        if masks is not None and i != ref:
            w = w * (1.0 - masks[i])
        num += w[..., None] * (f / t)
        den += w
    # Everything clipped (or masked) except a weak reference: use the least exposed frame
    # that is unclipped there, else the reference.
    rad = num / np.maximum(den, 1e-12)[..., None]
    empty = den < 1e-6
    if empty.any():
        darkest = int(np.argmin(exposures))
        src = ref if masks is not None else darkest
        rad[empty] = frames[src][empty] / exposures[src]
    return (rad * exposures[ref]).astype(np.float32)


def fuse(frames: list[np.ndarray], align: bool = True, deghost: bool = False,
         ref_index: int | None = None,
         exposures: Sequence[float] | None = None) -> np.ndarray:
    """Mertens exposure fusion. Input/output: linear float32 RGB.

    deghost=True replaces moving areas in every frame with the reference frame re-exposed
    to that frame's exposure, so only the reference's copy of a moving object survives.
    """
    from lumora.multi.observe import observe_stack

    ref0 = ref_index if ref_index is not None else len(frames) // 2
    if align:
        frames = align_stack(frames, ref_index=ref0)
    observe_stack(frames, ref0, hdr=True, exposures=exposures)
    if deghost:
        exposures, ref = _resolve(frames, exposures, ref_index)
        masks = ghost_masks(frames, exposures, ref)
        fixed = []
        for i, (f, t) in enumerate(zip(frames, exposures, strict=True)):
            if i == ref:
                fixed.append(f)
                continue
            sub = np.clip(frames[ref] * (t / exposures[ref]), 0, 1)
            m = masks[i][..., None]
            fixed.append((f * (1 - m) + sub * m).astype(np.float32))
        frames = fixed
    # MergeMertens scales any input by 1/255 internally, so float input must be 0..255.
    disp = [linear_to_srgb(f).astype(np.float32) * 255.0 for f in frames]
    fused = cv2.createMergeMertens().process(disp)
    return srgb_to_linear(np.clip(fused, 0, 1)).astype(np.float32)
