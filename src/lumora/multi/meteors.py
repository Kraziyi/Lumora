"""Meteor detection and compositing for night-sky sequences.

Detection is deterministic and deliberately over-reports: each frame minus the median of
its neighbours leaves only what changed (meteors, planes, satellites, noise); thresholded
connected components that are long and straight become streak candidates, with the
measurements the review needs (length, width, straightness, brightness profile, how many
consecutive frames show something on the same line). What a streak *is* and which meteors
go into the final image are decisions (lumora.ai.meteor, lumora.ai.meteor_composite).

Compositing registers each meteor's frame to the base image (usually the sky stack) on the
stars and blends only the meteor, so stars and sky from the meteor frame do not double up.
The meteor is always the frame's own pixels (frame minus the neighbour median, inside the
measured streak), never a drawn line. Each frame is brought to the base's exposure by the
ratio of their sky levels, so meteors keep the brightness ratios they were captured with;
the only brightness change is one global scale for every meteor, plus per-meteor gains the
user sets by hand.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

import cv2
import numpy as np

from lumora.core.color import luminance

Blend = Literal["lighten", "screen", "add"]


@dataclass
class Streak:
    id: str
    frame: int
    x0: float
    y0: float
    x1: float
    y1: float
    length_px: float
    width_px: float
    straightness: float
    peak: float  # linear residual above the local sky
    profile: list[float] = field(default_factory=list)
    frames_present: int = 1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def to_dict(self) -> dict:
        return asdict(self)

    def scaled(self, s: float) -> Streak:
        return Streak(self.id, self.frame, self.x0 * s, self.y0 * s, self.x1 * s, self.y1 * s,
                      self.length_px * s, self.width_px * s, self.straightness, self.peak,
                      list(self.profile), self.frames_present)


def _neighbours(i: int, n: int, window: int) -> list[int]:
    return [j for j in range(max(0, i - window), min(n, i + window + 1)) if j != i]


def sky_level(img: np.ndarray, sky_mask: np.ndarray | None = None) -> float:
    """Median luminance of the sky (whole frame without a mask): the frame's exposure level."""
    lum = img if img.ndim == 2 else luminance(img)
    if sky_mask is not None and sky_mask.shape == lum.shape and (sky_mask > 0.5).any():
        lum = lum[sky_mask > 0.5]
    return float(np.median(lum))


def _ratio(num: float, den: float) -> float:
    """num / den, or 1 when either level is too dark to compare."""
    return num / den if num > 1e-6 and den > 1e-6 else 1.0


def residuals(lums: Sequence[np.ndarray], window: int = 2,
              levels: Sequence[float] | None = None) -> list[np.ndarray]:
    """Each frame minus the per-pixel median of its neighbours (what is new in that frame).

    With `levels` (sky level per frame) the neighbours are first scaled to the frame's
    exposure, so a sequence with changing exposure does not leave the whole sky behind."""
    n = len(lums)
    lv = list(levels) if levels is not None else [1.0] * n
    return [lums[i] - np.median(np.stack([lums[j] * _ratio(lv[i], lv[j])
                                          for j in _neighbours(i, n, window)]), axis=0)
            for i in range(n)]


def _noise(r: np.ndarray) -> float:
    return max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 1e-7)


def _samples(x0, y0, x1, y1, n: int, extend: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(-extend, 1 + extend, n)
    return x0 + (x1 - x0) * t, y0 + (y1 - y0) * t


def _line_values(r: np.ndarray, xs: np.ndarray, ys: np.ndarray, half: int = 2) -> np.ndarray:
    """Max of r within +-half px (square) around each sample; NaN outside the image."""
    h, w = r.shape
    out = np.full(len(xs), np.nan, np.float32)
    for k, (x, y) in enumerate(zip(xs, ys, strict=True)):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            out[k] = r[max(0, yi - half):yi + half + 1, max(0, xi - half):xi + half + 1].max()
    return out


def detect_streaks(frames: Sequence[np.ndarray], sky_mask: np.ndarray | None = None,
                   k: float = 5.0, min_length: float = 15.0, min_straightness: float = 0.8,
                   window: int = 2) -> list[Streak]:
    """Find straight streaks that appear in one frame but not in its neighbours."""
    if len(frames) < 3:
        raise ValueError("meteor detection needs at least 3 frames")
    lums = [luminance(f).astype(np.float32) for f in frames]
    res = residuals(lums, window, [sky_level(lum, sky_mask) for lum in lums])
    noises = [_noise(r) for r in res]
    sky = None if sky_mask is None else cv2.dilate((sky_mask > 0.5).astype(np.uint8),
                                                   np.ones((5, 5), np.uint8)).astype(bool)
    streaks: list[Streak] = []
    for i, r in enumerate(res):
        binary = (r > k * noises[i]).astype(np.uint8)
        if sky is not None:
            binary &= sky
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        found = []
        for c in range(1, n_lab):
            if stats[c, cv2.CC_STAT_AREA] < min_length:
                continue
            ys, xs = np.nonzero(lab == c)
            pts = np.stack([xs, ys], 1).astype(np.float64)
            mean = pts.mean(0)
            cov = np.cov((pts - mean).T)
            evals, evecs = np.linalg.eigh(cov)
            major, minor = np.sqrt(max(evals[1], 1e-9)), np.sqrt(max(evals[0], 0.0))
            d, nrm = evecs[:, 1], evecs[:, 0]
            proj = (pts - mean) @ d
            length = float(proj.max() - proj.min())
            if minor > 0.35 * major:  # a blob, not a line
                continue
            straight = _straightness(proj, (pts - mean) @ nrm, length)
            if length < min_length or straight < min_straightness:
                continue
            p0, p1 = mean + d * proj.min(), mean + d * proj.max()
            if (p1[0], p1[1]) < (p0[0], p0[1]):
                p0, p1 = p1, p0
            xs_s, ys_s = _samples(p0[0], p0[1], p1[0], p1[1], 32)
            prof = np.nan_to_num(_line_values(r, xs_s, ys_s, 1))
            found.append((p0, p1, length, float(len(xs) / max(length, 1)), straight,
                          float(r[ys, xs].max()), prof))
        found.sort(key=lambda f: (f[0][0], f[0][1]))
        for j, (p0, p1, length, width, straight, peak, prof) in enumerate(found):
            pk = max(float(prof.max()), 1e-9)
            streaks.append(Streak(
                id=f"f{i}-s{j}", frame=i, x0=float(p0[0]), y0=float(p0[1]), x1=float(p1[0]),
                y1=float(p1[1]), length_px=round(length, 1), width_px=round(width, 2),
                straightness=round(straight, 3), peak=round(peak, 5),
                profile=[round(float(v) / pk, 3) for v in prof]))
    for s in streaks:
        s.frames_present = _frames_present(s, res, noises)
    return streaks


def _frames_present(s: Streak, res: list[np.ndarray], noises: list[float],
                    n: int = 96, min_fill: float = 0.6) -> int:
    """1 + consecutive neighbouring frames with something on the same (extended) line.

    A neighbour counts only if a streak-length stretch of the extended line is mostly
    above that frame's own sky background, measured on parallel lines beside the track.
    A fixed noise multiple is not enough: real skies (stars, heavy-tailed noise) light up
    15-40% of any line, which made single-frame meteors look like planes.
    """
    x0, y0, x1, y1 = s.x0, s.y0, s.x1, s.y1
    xs, ys = _samples(x0, y0, x1, y1, n, extend=1.0)
    length = max(float(np.hypot(x1 - x0, y1 - y0)), 1e-9)
    nx, ny = -(y1 - y0) / length, (x1 - x0) / length
    step = max(6.0, 2.0 * s.width_px)
    offsets = [k * step for k in (-3, -2, -1, 1, 2, 3)]
    win = max(1, round(n / 3))  # the extended line is three streak lengths long

    def on_line(j: int) -> bool:
        v = _line_values(res[j], xs, ys, 2)
        bg = np.concatenate([_line_values(res[j], xs + o * nx, ys + o * ny, 2)
                             for o in offsets])
        bg = bg[np.isfinite(bg)]
        thr = 4 * noises[j]
        if bg.size:
            thr = max(thr, float(np.quantile(bg, 0.9)))
        valid = np.isfinite(v)
        hit = valid & (np.nan_to_num(v, nan=-np.inf) > thr)
        kern = np.ones(win)
        n_hit = np.convolve(hit.astype(float), kern, "valid")
        n_valid = np.convolve(valid.astype(float), kern, "valid")
        ok = n_valid >= win / 2
        return bool(ok.any() and (n_hit[ok] / n_valid[ok]).max() >= min_fill)

    count = 1
    for step_j in (-1, 1):
        j = s.frame + step_j
        while 0 <= j < len(res) and on_line(j):
            count += 1
            j += step_j
    return count


def _straightness(along: np.ndarray, across: np.ndarray, length: float) -> float:
    """1 for a straight streak of any width; lower when the centre line bends."""
    bins = np.clip(((along - along.min()) / max(length, 1e-9) * 8).astype(int), 0, 7)
    centres = [float(np.median(across[bins == b])) for b in range(8) if (bins == b).any()]
    dev = max(centres) - min(centres) if centres else 0.0
    return float(np.clip(1 - dev / max(0.25 * length, 1.0), 0, 1))


def streak_mask(s: Streak, shape: tuple[int, int], pad: float = 3.0) -> np.ndarray:
    """Feathered mask (H x W, 0..1) covering the streak."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    thick = max(3, int(round(s.width_px * 2 + 2 * pad)))
    cv2.line(m, (int(round(s.x0)), int(round(s.y0))), (int(round(s.x1)), int(round(s.y1))),
             255, thick, cv2.LINE_AA)
    return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), max(1.0, pad / 2))


def crop_jpeg(frame: np.ndarray, s: Streak, margin: int = 16,
              max_side: int = 256) -> bytes:
    """Stretched, metadata-free crop around a streak for review."""
    from lumora.ai.frames import downscale, stretch
    from lumora.ai.request import encode_jpeg
    from lumora.core.io import to_display

    h, w = frame.shape[:2]
    x0 = max(0, int(min(s.x0, s.x1)) - margin)
    x1 = min(w, int(max(s.x0, s.x1)) + margin + 1)
    y0 = max(0, int(min(s.y0, s.y1)) - margin)
    y1 = min(h, int(max(s.y0, s.y1)) + margin + 1)
    return encode_jpeg(to_display(downscale(stretch(frame[y0:y1, x0:x1]), max_side)))


def to_candidates(streaks: Sequence[Streak], frames: Sequence[np.ndarray]):
    """Streaks -> MeteorCandidate objects (with crops) for the meteor_review task."""
    from lumora.ai.meteor import MeteorCandidate
    from lumora.core.image import linear_to_srgb

    return [MeteorCandidate(
        id=s.id, crop_jpeg=crop_jpeg(frames[s.frame], s), length_px=s.length_px,
        frames_present=s.frames_present, straightness=min(1.0, s.straightness),
        width_px=s.width_px, peak_brightness=round(float(linear_to_srgb(
            np.array([s.peak], np.float32))[0]), 3),
        brightness_profile=s.profile) for s in streaks]


@dataclass
class MeteorPhotometry:
    """What one meteor measured in its own frame and what it became in the composite.

    flux: integrated luminance above the frame's own sky (neighbour median) inside the
    streak, in that frame's units. gain: frame -> base exposure (sky level ratio).
    flux_normalized = flux * gain: comparable between meteors. scale: the global brightness,
    or the user's per-meteor gain when overridden. output_flux: light the meteor added to
    the composite. ratio_kept: output_flux / flux_normalized equals the global scale (5 %),
    i.e. this meteor keeps its captured brightness relative to the others."""

    id: str
    frame: int
    gain: float
    flux: float
    peak: float
    flux_normalized: float
    scale: float
    output_flux: float
    overridden: bool
    ratio_kept: bool

    def to_dict(self) -> dict:
        return asdict(self)


RATIO_TOLERANCE = 0.05


def composite_meteors_report(base: np.ndarray, frames: Sequence[np.ndarray],
                             streaks: Sequence[Streak], sky_mask: np.ndarray | None = None,
                             include: Sequence[str] | None = None, blend: Blend = "lighten",
                             brightness: float = 1.0, window: int = 2,
                             overrides: Mapping[str, float] | None = None,
                             ) -> tuple[np.ndarray, list[MeteorPhotometry]]:
    """Blend the chosen meteors onto `base` and report each meteor's photometry.

    `brightness` scales every meteor equally (the only knob a plan has). `overrides` maps
    streak id -> gain set by the user; it replaces the global scale for that meteor."""
    from lumora.multi.astro_stack import register_sky

    if blend not in ("lighten", "screen", "add"):
        raise ValueError(f"unknown blend {blend!r}")
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - {s.id for s in streaks})
    if unknown:
        raise ValueError(f"unknown meteor ids in overrides: {unknown}")
    bad = {k: v for k, v in overrides.items() if not 0.0 <= v <= 4.0}
    if bad:
        raise ValueError(f"meteor gains must be within 0..4: {bad}")
    keep = [s for s in streaks if include is None or s.id in set(include)]
    out = base.astype(np.float32).copy()
    h, w = base.shape[:2]
    n = len(frames)
    base_level = sky_level(base, sky_mask)
    levels: dict[int, float] = {}

    def level(j: int) -> float:
        if j not in levels:
            levels[j] = sky_level(frames[j], sky_mask)
        return levels[j]

    report = []
    for s in keep:
        src = frames[s.frame]
        lv = level(s.frame)
        bg = np.median(np.stack([frames[j] * _ratio(lv, level(j))
                                 for j in _neighbours(s.frame, n, window)]), axis=0)
        smask = streak_mask(s, src.shape[:2])
        meteor = np.clip(src - bg, 0, None) * smask[..., None]
        gain = _ratio(base_level, lv)
        overridden = s.id in overrides
        scale = float(overrides[s.id]) if overridden else float(brightness)
        lum_m = luminance(meteor)
        flux, peak = float(lum_m.sum()), float(lum_m.max())
        warp = register_sky(base, src, sky_mask)

        def to_base(img, _warp=warp):
            return cv2.warpAffine(img, _warp, (w, h), flags=cv2.INTER_LINEAR
                                  | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT)

        layer = to_base(meteor * (gain * scale))
        m = to_base(smask)[..., None]
        before = out
        if blend == "add":  # meteor light on top of the stack's sky
            out = out + layer
        elif blend == "screen":
            b = np.clip(out, 0, 1)
            out = out + m * ((1 - (1 - b) * (1 - np.clip(layer, 0, 1))) - b)
        else:  # lighten, classic: the brighter of stack and meteor frame (at base exposure)
            lit = to_base(bg * gain) + layer
            out = out * (1 - m) + np.maximum(out, lit) * m
        out_flux = float(luminance(out - before).sum())
        norm = flux * gain
        kept = (not overridden and norm > 0
                and abs(out_flux / (norm * scale) - 1) <= RATIO_TOLERANCE) if scale > 0 \
            else False
        report.append(MeteorPhotometry(
            id=s.id, frame=s.frame, gain=round(gain, 5), flux=round(flux, 6),
            peak=round(peak, 6), flux_normalized=round(norm, 6), scale=scale,
            output_flux=round(out_flux, 6), overridden=overridden, ratio_kept=bool(kept)))
    return out.astype(np.float32), report


def composite_meteors(base: np.ndarray, frames: Sequence[np.ndarray],
                      streaks: Sequence[Streak], sky_mask: np.ndarray | None = None,
                      include: Sequence[str] | None = None, blend: Blend = "lighten",
                      brightness: float = 1.0, window: int = 2,
                      overrides: Mapping[str, float] | None = None) -> np.ndarray:
    """Blend the chosen meteors onto `base`, each registered to it on the stars."""
    return composite_meteors_report(base, frames, streaks, sky_mask, include, blend,
                                    brightness, window, overrides)[0]
