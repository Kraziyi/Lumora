"""Per-frame self-checks for night sequences, and per-frame masks.

Measurements only (deterministic): which frames to drop is decided by the `astro_stack`
task (lumora.ai.astro), whose rule fallback uses these numbers.

- exposure_ev: the frame's sky level against the sequence median, in stops (a wrong
  shutter or ISO, a frame shot during a ramp).
- ground_shift_px: how far the static foreground moved against the median foreground, in
  preview pixels (a bumped or sinking tripod; the sky moves anyway, the ground must not).
- ground_ev / glare_pct: foreground brightening after exposure normalisation, over the
  whole ground (in stops) and as the share of ground pixels lit well above their usual
  level (car headlights, head torches).

Per-frame masks hide part of one frame only (a car light in frame 12): that region is
left out of that frame's contribution to the stack, of meteor detection on that frame and
so of compositing. Masks are in the frame's own pixel grid, normalised 0..1.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lumora.core.color import luminance

GROUND_MIN = 0.03  # below this share of ground pixels the ground checks are skipped


def _highpass(y: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    import cv2

    return (y - cv2.GaussianBlur(y, (0, 0), sigma)).astype(np.float32)


def _shift(ref: np.ndarray, mov: np.ndarray, weight: np.ndarray) -> float:
    import cv2

    win = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F) * weight
    (dx, dy), _ = cv2.phaseCorrelate(ref, mov, win.astype(np.float32))
    return float(np.hypot(dx, dy))


def frame_checks(frames: Sequence[np.ndarray],
                 sky_mask: np.ndarray | None) -> list[dict[str, float | None]]:
    """Self-check measurements for each (small, linear) frame. `sky_mask` (H x W, 1 = sky)
    at the frames' size; None = all sky (ground checks are then None). Foreground shifts
    are measured against the per-pixel median foreground, so one moved frame (even the
    middle one) does not make every other frame look moved."""
    import cv2

    n = len(frames)
    if n == 0:
        return []
    h, w = frames[0].shape[:2]
    sky = np.ones((h, w), bool) if sky_mask is None else sky_mask > 0.5
    ground = ~sky
    if ground.mean() >= GROUND_MIN:
        k = max(3, round(max(h, w) / 100)) | 1
        ground = cv2.erode(ground.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    has_ground = ground.mean() >= GROUND_MIN
    lums = [luminance(f.astype(np.float32, copy=False)).astype(np.float32) for f in frames]
    sky_lv = np.array([float(np.median(y[sky])) if sky.any() else float(np.median(y))
                       for y in lums])
    sky_lv = np.maximum(sky_lv, 1e-7)
    ref_lv = float(np.median(sky_lv))
    exposure_ev = np.log2(sky_lv / ref_lv)
    out: list[dict[str, float | None]] = [
        {"exposure_ev": round(float(e), 3), "ground_shift_px": None, "ground_ev": None,
         "glare_pct": None} for e in exposure_ev]
    if not has_ground:
        return out
    norm = [y * (ref_lv / lv) for y, lv in zip(lums, sky_lv, strict=True)]
    gstack = np.stack([y[ground] for y in norm])  # N x G
    gmed = np.median(gstack, axis=0)
    gref = float(np.median(gmed)) + 1e-7
    resid = gstack - gmed
    noise = 1.4826 * np.median(np.abs(resid - np.median(resid, axis=1, keepdims=True)),
                               axis=1) + 1e-7
    weight = cv2.GaussianBlur(ground.astype(np.float32), (0, 0), 2.0)
    hp_ref = _highpass(np.median(np.stack(norm), axis=0).astype(np.float32)) * weight
    for i in range(n):
        g = gstack[i]
        lit = (g - gmed) > np.maximum(6 * noise[i], 0.5 * np.maximum(gmed, gref * 0.1))
        out[i]["ground_ev"] = round(float(np.log2(max(float(np.median(g)), 1e-7) / gref)), 3)
        out[i]["glare_pct"] = round(float(lit.mean() * 100), 2)
        out[i]["ground_shift_px"] = round(
            _shift(hp_ref, _highpass(norm[i]) * weight, weight), 2)
    return out


# ---- per-frame masks ----------------------------------------------------------------------------

class FrameMask(BaseModel):
    """Part of one frame to leave out (that frame only)."""
    model_config = ConfigDict(extra="forbid")

    frame: int = Field(..., ge=0, description="Index of the frame in `files`")
    polygons: list[list[list[float]]] = Field(
        [], description="Areas to hide, each a polygon [[x, y], ...] in 0..1 frame "
                        "coordinates (x left->right, y top->bottom), at least 3 points")
    mask_path: str | None = Field(None, description="Or a grayscale mask image (white = "
                                  "hide), any size; stretched to the frame")

    @model_validator(mode="after")
    def _something(self) -> FrameMask:
        if not self.polygons and not self.mask_path:
            raise ValueError("give polygons or mask_path")
        for p in self.polygons:
            if len(p) < 3 or any(len(pt) != 2 for pt in p):
                raise ValueError("each polygon needs at least 3 [x, y] points")
            if any(not 0 <= v <= 1 for pt in p for v in pt):
                raise ValueError("polygon coordinates must be within 0..1")
        return self


def frame_mask_array(spec: FrameMask, shape: tuple[int, int]) -> np.ndarray:
    """Boolean H x W mask (True = hidden) for one FrameMask at `shape`."""
    import cv2

    h, w = shape
    m = np.zeros((h, w), np.uint8)
    for poly in spec.polygons:
        pts = np.array([[x * w, y * h] for x, y in poly], np.float32)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    hidden = m > 0
    if spec.mask_path:
        from lumora.core.frames import read_mask

        hidden |= read_mask(Path(spec.mask_path), (h, w)) > 0.5
    return hidden


def frame_masks(specs: Sequence[FrameMask] | None, n: int,
                shape: tuple[int, int]) -> dict[int, np.ndarray]:
    """{frame index: hidden mask}, merging several masks for one frame."""
    out: dict[int, np.ndarray] = {}
    for s in specs or []:
        if s.frame >= n:
            raise ValueError(f"frame mask for frame {s.frame}, but there are {n} frames")
        m = frame_mask_array(s, shape)
        out[s.frame] = out[s.frame] | m if s.frame in out else m
    return out


MAX_MASK_PATTERNS = 8


def stack_with_frame_masks(stack, frames: list[np.ndarray], reference: int,
                           masks: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    """Stack `frames` with `stack(frames, ref_index)` (-> {'sky', 'ground', 'composite'}),
    leaving each masked region out of its own frame.

    Every distinct overlap of masks is stacked again without the frames hiding it (same
    reference, so the registration is the same) and pasted into that region: inside a
    region the result is exactly the stack without those frames, elsewhere the full stack.
    """
    base = stack(frames, reference)
    masks = {k: m for k, m in masks.items() if m.any()}
    if not masks:
        return base
    if reference in masks:
        raise ValueError(f"frame {reference} is the reference and cannot be masked; "
                         "choose another reference")
    keys = sorted(masks)
    code = np.zeros(next(iter(masks.values())).shape, np.int64)
    for b, k in enumerate(keys):
        code |= masks[k].astype(np.int64) << b
    patterns = [int(p) for p in np.unique(code) if p]
    if len(patterns) > MAX_MASK_PATTERNS:
        raise ValueError(f"frame masks overlap in {len(patterns)} different ways; at most "
                         f"{MAX_MASK_PATTERNS} are supported")
    out = {k: v.copy() for k, v in base.items()}
    for p in patterns:
        drop = {keys[b] for b in range(len(keys)) if p >> b & 1}
        keep = [i for i in range(len(frames)) if i not in drop]
        part = stack([frames[i] for i in keep], keep.index(reference))
        region = code == p
        for name in out:
            out[name][region] = part[name][region]
    return out
