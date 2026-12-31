"""Focus stacking.

`stack_pyramid` (default): affine alignment (handles focus breathing), a per-pixel focus
measure, smoothed winner-take-all weights and Laplacian-pyramid blending, which avoids the
seams and halos of hard per-pixel selection. `stack_laplacian` is the older hard-selection
fallback. For production-heavy stacks the `focus-stack` CLI (MIT,
github.com/PetteriAimonen/focus-stack) can be called through lumora.engines.

`stack_areas` adds what frames shot minutes apart at night need (moving stars, a lamp in one
frame, a person in one frame): alignment measured on an area that does not move, exposure
matched on an area with the same light, and areas taken whole from one frame.

Which frames to use and which frame frames the result are decisions (lumora.ai.focus).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.multi.align import align_affine, align_stack, ecc_affine, warp_to

GAMMA = 2.2  # blend in a perceptual encoding to avoid dark halos
MIN_CORRELATION = 0.8  # whole-frame alignment below this has failed
MAX_GAIN_SPREAD = 0.25  # a wider spread of brightness ratios: the area is not lit the same
MIN_GAIN_BLOCKS = 8


def focus_energy(frames: list[np.ndarray], sigma: float = 2.0) -> np.ndarray:
    """Local sharpness per frame: smoothed squared Laplacian of encoded luminance. N x H x W."""
    out = []
    for f in frames:
        y = np.sqrt(np.clip(luminance(f), 0, None)).astype(np.float32)
        lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3)
        out.append(cv2.GaussianBlur(lap * lap, (0, 0), sigma))
    return np.stack(out)


def focus_map(frames: list[np.ndarray], sigma: float = 2.0) -> np.ndarray:
    """Index of the sharpest frame per pixel (H x W, int)."""
    return np.argmax(focus_energy(frames, sigma), axis=0)


def _pyr_levels(h: int, w: int, levels: int | None) -> int:
    if levels is not None:
        return levels
    return max(1, int(np.log2(max(min(h, w), 2) / 8)))


def _gauss_pyr(img: np.ndarray, n: int) -> list[np.ndarray]:
    pyr = [img]
    for _ in range(n):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _lap_pyr(img: np.ndarray, n: int) -> list[np.ndarray]:
    g = _gauss_pyr(img, n)
    out = []
    for a, b in zip(g, g[1:], strict=False):
        up = cv2.pyrUp(b, dstsize=(a.shape[1], a.shape[0]))
        out.append(a - up)
    out.append(g[-1])
    return out


def blend_pyramid(frames: list[np.ndarray], weights: np.ndarray,
                  levels: int | None = None) -> np.ndarray:
    """Laplacian-pyramid blend of frames (N x H x W x 3) with per-pixel weights (N x H x W,
    summing to 1)."""
    h, w = frames[0].shape[:2]
    n = _pyr_levels(h, w, levels)
    acc: list[np.ndarray] | None = None
    for f, wt in zip(frames, weights, strict=True):
        lp = _lap_pyr(f.astype(np.float32), n)
        gp = _gauss_pyr(wt.astype(np.float32), n)
        terms = [lv * g[..., None] for lv, g in zip(lp, gp, strict=True)]
        acc = terms if acc is None else [a + t for a, t in zip(acc, terms, strict=True)]
    assert acc is not None
    out = acc[-1]
    for lv in reversed(acc[:-1]):
        out = cv2.pyrUp(out, dstsize=(lv.shape[1], lv.shape[0])) + lv
    return out


def stack_pyramid(frames: list[np.ndarray], align: bool = True, ref_index: int = 0,
                  sigma: float = 2.0, smooth: float = 1.5,
                  levels: int | None = None, *, device: str | None = None) -> np.ndarray:
    """Focus-stack `frames` (linear float32) onto frames[ref_index]."""
    if align:
        frames, _ = align_affine(frames, ref_index, device=device)
    idx = focus_map(frames, sigma)
    from lumora.multi.observe import observe_stack

    observe_stack(frames, ref_index)
    weights = np.stack([(idx == i).astype(np.float32) for i in range(len(frames))])
    if smooth > 0:
        weights = np.stack([cv2.GaussianBlur(w, (0, 0), smooth) for w in weights])
    weights /= np.maximum(weights.sum(axis=0, keepdims=True), 1e-6)
    from lumora.accel.photo import photo_device

    backend = photo_device(device)
    if backend != "cpu":
        import torch

        from lumora.accel.focus import stack

        try:
            return stack(frames, weights, _pyr_levels(*idx.shape, levels), GAMMA, backend)
        except torch.OutOfMemoryError:
            pass  # Retry the whole operation with the reference implementation.

    enc = [np.power(np.clip(f, 0, None), 1 / GAMMA).astype(np.float32) for f in frames]
    out = blend_pyramid(enc, weights, levels)
    return np.power(np.clip(out, 0, None), GAMMA).astype(np.float32)


def stack_laplacian(frames: list[np.ndarray], align: bool = True, blur: int = 5) -> np.ndarray:
    """Hard per-pixel selection of the sharpest frame (older fallback; may show seams)."""
    if align:
        frames = align_stack(frames, ref_index=0)
    sharp = []
    for f in frames:
        y = f.mean(axis=2).astype(np.float32)
        lap = np.abs(cv2.Laplacian(y, cv2.CV_32F, ksize=3))
        sharp.append(cv2.GaussianBlur(lap, (0, 0), blur))
    idx = np.argmax(np.stack(sharp), axis=0)
    stack = np.stack(frames)
    h, w = idx.shape
    return stack[idx, np.arange(h)[:, None], np.arange(w)[None, :]].astype(np.float32)


# ---- areas: frames with different light, a moving sky or a subject in one of them -----------

class FocusAreaError(ValueError):
    """An area cannot be used, or the frames do not line up on it."""


@dataclass(frozen=True)
class FocusAreas:
    """Masks (H x W, 0..1, white = the area) that guide a focus stack; all optional.

    align: what stands still in every frame (the ground). exposure: what is lit the same in
    every frame. Both are read on the reference frame. take: (frame index, mask) pairs, the
    mask in that frame's own pixels: the area comes from that frame alone, later pairs win.
    """

    align: np.ndarray | None = None
    exposure: np.ndarray | None = None
    take: list[tuple[int, np.ndarray]] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.align is not None or self.exposure is not None or bool(self.take)


@dataclass
class PreparedFrames:
    """Frames on the reference frame's pixels and exposure, ready to compare and blend."""

    frames: list[np.ndarray]
    owner: np.ndarray  # H x W: index of the frame that supplies the pixel whole, -1 = free
    info: list[dict[str, Any]]  # per frame: how it was aligned, its gain
    warnings: list[str]
    relative: bool  # compare sharpness independently of light


def match_gain(ref: np.ndarray, mov: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Gain per channel that brings `mov` (aligned) to `ref`, and how much the brightness ratio
    varies over the area (interquartile range / median).

    The median of ratios of block means: defocus and noise average out within a block, and a
    few blocks with something else in them do not count. Clipped blocks are skipped."""
    n = max(4, round(max(ref.shape[:2]) / 128))
    size = (max(1, ref.shape[1] // n), max(1, ref.shape[0] // n))
    crop = (slice(0, size[1] * n), slice(0, size[0] * n))

    def blocks(a: np.ndarray) -> np.ndarray:
        return cv2.resize(a[crop].astype(np.float32), size, interpolation=cv2.INTER_AREA)

    a, b = blocks(ref), blocks(mov)
    clipped = blocks(((ref >= 0.98) | (mov >= 0.98)).any(axis=2))
    use = (blocks(mask) > 0.99) & (clipped == 0) & (a.min(axis=2) > 1e-6) & (b.min(axis=2) > 1e-6)
    if int(use.sum()) < MIN_GAIN_BLOCKS:
        raise FocusAreaError("the exposure area is too small, black or clipped to compare the "
                             "frames in it")
    ratio = luminance(a)[use] / luminance(b)[use]
    q1, q2, q3 = np.percentile(ratio, [25, 50, 75])
    return np.median(a[use] / b[use], axis=0).astype(np.float32), float((q3 - q1) / q2)


def _relative_sigma(shape: tuple[int, ...]) -> float:
    return max(2.0, max(shape[:2]) / 500)


def relative_focus_energy(frames: list[np.ndarray], sigma: float | None = None) -> np.ndarray:
    """`focus_energy` as a share of the local brightness, so light on a frame does not count as
    sharpness. Each frame's noise floor (its 5th percentile) is subtracted first: dividing by
    the brightness would otherwise favour dark, noisy areas. N x H x W."""
    if sigma is None:
        sigma = _relative_sigma(frames[0].shape)
    out = []
    for f, energy in zip(frames, focus_energy(frames, sigma), strict=True):
        light = cv2.GaussianBlur(np.clip(luminance(f), 0, None).astype(np.float32), (0, 0), sigma)
        floor = float(np.percentile(energy, 5))
        out.append(np.maximum(energy - floor, 0) / (light + 1e-2 * float(np.median(light)) + 1e-9))
    return np.stack(out)


def prepare_areas(frames: list[np.ndarray], areas: FocusAreas, align: bool = True,
                  ref_index: int = 0, labels: list[int] | None = None) -> PreparedFrames:
    """Bring every frame onto frames[ref_index] using `areas`. A poor alignment is reported in
    `info` ("ok": False, "reason"), not raised: the caller decides. `labels`: the numbers to
    report the frames by."""
    from lumora.multi.patch_align import align_patches

    ref = frames[ref_index]
    shape = ref.shape[:2]
    labels = labels or list(range(len(frames)))
    out, info, warnings, warps = [], [], [], []
    for i, f in enumerate(frames):
        warp, rec = np.eye(2, 3, dtype=np.float32), {"frame": labels[i], "ok": True}
        if align and i != ref_index and areas.align is not None:
            al = align_patches(ref, f, areas.align)
            warp = al.warp.astype(np.float32)
            rec |= {"ok": al.ok, "residual_px": al.residual_px if al.agree_pct else None,
                    "agree_pct": al.agree_pct, "patches": al.patches}
            if not al.ok:
                rec["reason"] = al.reason
        elif align and i != ref_index:
            warp, cc = ecc_affine(ref, f)
            rec["correlation"] = round(cc, 3)
            if cc < MIN_CORRELATION:
                warnings.append(f"frame {labels[i]} is poorly aligned (whole-frame correlation "
                                f"{cc:.2f}); give an align area that stands still")
        if align and i != ref_index:
            f = warp_to(shape, f, warp)
            rec |= {"scale": round(float(np.sqrt(abs(np.linalg.det(warp[:, :2])))), 5),
                    "dx": round(float(warp[0, 2]), 2), "dy": round(float(warp[1, 2]), 2)}
        if areas.exposure is not None and i != ref_index:
            gain, spread = match_gain(ref, f, areas.exposure)
            f = f * gain
            rec["gain"] = [float(g) for g in gain]
            if spread > MAX_GAIN_SPREAD:
                warnings.append(f"frame {labels[i]}: brightness against the reference varies by "
                                f"{100 * spread:.0f} % over the exposure area, so it is not lit "
                                "the same there; choose an area without lamp light")
        out.append(f)
        info.append(rec)
        warps.append(warp)
    owner = np.full(shape, -1, np.int32)
    for k, mask in areas.take:
        moved = cv2.warpAffine(mask.astype(np.float32), warps[k], shape[::-1],
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        owner[moved >= 0.5] = k
    return PreparedFrames(out, owner, info, warnings, areas.exposure is not None)


def area_energy(p: PreparedFrames) -> np.ndarray:
    """The sharpness measure that fits these frames. N x H x W."""
    return relative_focus_energy(p.frames) if p.relative else focus_energy(p.frames)


def stack_areas(frames: list[np.ndarray], areas: FocusAreas, align: bool = True,
                ref_index: int = 0, labels: list[int] | None = None
                ) -> tuple[np.ndarray, dict[str, Any]]:
    """Focus-stack `frames` onto frames[ref_index] guided by `areas`. Returns the stack and
    {"frames": alignment and gain per frame, "warnings"}. Raises FocusAreaError when a frame
    does not line up on the align area. Without areas: exactly `stack_pyramid`."""
    if not areas:
        return stack_pyramid(frames, align, ref_index), {"frames": [], "warnings": []}
    p = prepare_areas(frames, areas, align, ref_index, labels)
    for rec in p.info:
        if not rec["ok"]:
            raise FocusAreaError(f"frame {rec['frame']} does not align on the given area: "
                                 f"{rec['reason']}. Use a better align area, exclude the frame, "
                                 "or turn alignment off")
    from lumora.multi.observe import observe_stack

    observe_stack(p.frames, ref_index)
    return _blend_owned(p), {"frames": p.info, "warnings": p.warnings}


def _blend_owned(p: PreparedFrames) -> np.ndarray:
    """Pyramid blend of the free pixels, then each owned area copied from its frame."""
    from lumora.multi.panorama import _fill_holes

    h, w = p.owner.shape
    feather = max(2.0, max(h, w) / 1000)
    idx = np.argmax(area_energy(p), axis=0)
    reach = _relative_sigma((h, w)) if p.relative else 2.0  # how far the measure looks
    smooth = reach if p.relative else 1.5
    # What an owned area shows must not glow into its surroundings through the coarse pyramid
    # levels, nor the hole it leaves in the other frames: both the pixels and the choice of
    # frame continue smoothly from outside instead. The choice starts further out, where the
    # sharpness measure no longer sees the edge of the area.
    owned = p.owner >= 0
    away = cv2.distanceTransform((~owned).astype(np.uint8), cv2.DIST_L2, 5) if owned.any() \
        else np.full((h, w), np.inf, np.float32)
    clear, chosen = away > feather, away > feather + 3 * reach
    enc, weights = [], []
    for i, f in enumerate(p.frames):
        e = np.power(np.clip(f, 0, None), 1 / GAMMA).astype(np.float32)
        wt = (idx == i).astype(np.float32)
        if owned.any():
            e = _fill_holes(e, clear)
            wt = _fill_holes(np.dstack([wt, wt]), chosen)[..., 0]
        enc.append(e)
        weights.append(cv2.GaussianBlur(wt, (0, 0), smooth))
    total = np.maximum(np.sum(weights, axis=0), 1e-6)
    out = blend_pyramid(enc, np.stack([wt / total for wt in weights]))
    out = np.power(np.clip(out, 0, None), GAMMA).astype(np.float32)
    for k in np.unique(p.owner[owned]):
        mine = p.owner == k
        # fade into the surroundings outside the area only, and never into another area
        dist = cv2.distanceTransform((~mine).astype(np.uint8), cv2.DIST_L2, 5)
        a = np.where(owned, 0, np.clip(1 - dist / (feather + 1), 0, 1))[..., None]
        out = (out * (1 - a) + p.frames[k] * a).astype(np.float32)
        out[mine] = np.clip(p.frames[k][mine], 0, None)
    return out
