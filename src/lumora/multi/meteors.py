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
measured streak), never a drawn line, scaled so that noise is not counted as meteor light
(`meteor_light`). Each frame is brought to the base's exposure by the ratio of their sky
levels, so meteors keep the brightness ratios they were captured with; the only brightness
change is one global scale for every meteor, plus per-meteor gains the user sets by hand.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from lumora.core.color import luminance

if TYPE_CHECKING:
    from lumora.multi.skymap import Lens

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
    snr: float = 0.0  # peak over the frame's residual noise
    flux: float = 0.0  # residual summed along the streak (per pixel of width)

    @property
    def taper(self) -> float:
        """How much the ends are fainter than the middle: about 0 for a uniform line (a
        satellite), 0.3+ for a meteor that brightens and fades. 0 when too short to tell."""
        return taper(self.profile)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def to_dict(self) -> dict:
        return asdict(self)

    def scaled(self, s: float) -> Streak:
        return Streak(self.id, self.frame, self.x0 * s, self.y0 * s, self.x1 * s, self.y1 * s,
                      self.length_px * s, self.width_px * s, self.straightness, self.peak,
                      list(self.profile), self.frames_present, self.snr, self.flux * s)


def taper(profile: Sequence[float]) -> float:
    """1 - (mean of the outer 15 % at both ends) / (mean of the middle 40 %), clipped to
    0..1; 0 when the profile has fewer than 8 samples."""
    p = np.asarray(profile, np.float32)
    if p.size < 8:
        return 0.0
    k = max(1, round(0.15 * p.size))
    mid = p[round(0.3 * p.size):round(0.7 * p.size)]
    m = float(mid.mean()) if mid.size else 0.0
    if m <= 0:
        return 0.0
    ends = float(np.concatenate([p[:k], p[-k:]]).mean())
    return round(float(np.clip(1 - ends / m, 0, 1)), 3)


def _neighbours(i: int, n: int, window: int) -> list[int]:
    return [j for j in range(max(0, i - window), min(n, i + window + 1)) if j != i]


def sky_level(img: np.ndarray, sky_mask: np.ndarray | None = None,
              device: str = "cpu") -> float:
    """Median luminance of the sky (whole frame without a mask): the frame's exposure level.
    A GPU `device` computes the same median there."""
    lum = img if img.ndim == 2 else luminance(img)
    if sky_mask is not None and sky_mask.shape == lum.shape and (sky_mask > 0.5).any():
        lum = lum[sky_mask > 0.5]
    if device != "cpu":
        from lumora.accel.stack import median_exact

        return median_exact(np.asarray(lum, np.float32), device)
    return float(fast_median(lum))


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
    return [lums[i] - _median_of([lums[j] * _ratio(lv[i], lv[j])
                                  for j in _neighbours(i, n, window)])
            for i in range(n)]


def _median_of(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """np.median(np.stack(arrays), axis=0), bit for bit, without building the stack.

    Up to four arrays (the usual neighbour window) use a min/max network to pick the middle
    value(s) and average the two middle ones in the arrays' dtype as NumPy does; that is
    several times faster than a sort. More arrays fall back to np.median."""
    n = len(arrays)
    if n == 1:
        return arrays[0].copy()
    if n == 2:
        a, b = arrays
        return (a + b) / a.dtype.type(2)
    if n == 3:
        a, b, c = arrays
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        return np.maximum(lo, np.minimum(hi, c))
    if n == 4:
        a, b, c, d = arrays
        lo = np.maximum(np.minimum(a, b), np.minimum(c, d))
        hi = np.minimum(np.maximum(a, b), np.maximum(c, d))
        return (lo + hi) / a.dtype.type(2)
    return np.median(np.stack(arrays), axis=0)


def fast_median(a: np.ndarray, sample: int = 200_000):
    """np.median(a), bit for bit, about four times faster on large arrays.

    A strided sample gives a narrow bracket around the median; counting the values below
    it and selecting only inside it replaces a selection over the whole array. When the
    bracket misses (or there are NaNs) it falls back to np.median. `a` is not modified."""
    a = np.asarray(a)
    n = a.size
    if n < 4 * sample:
        return np.median(a)
    flat = a.ravel()
    lo, hi = np.quantile(flat[:: n // sample], [0.495, 0.505]).astype(a.dtype)
    below = np.count_nonzero(flat < lo)
    inside = flat[(flat >= lo) & (flat <= hi)]
    ks = [(n - 1) // 2 - below, n // 2 - below]
    if ks[0] < 0 or ks[1] >= inside.size or below + inside.size + np.count_nonzero(
            flat > hi) != n:  # bracket missed, or NaNs (they compare false to all)
        return np.median(a)
    part = np.partition(inside, ks)
    return np.mean(part[ks]) if ks[0] != ks[1] else part[ks[0]]


def _noise(r: np.ndarray, device: str = "cpu") -> float:
    """Robust sigma (1.4826 x MAD) of r; works on one scratch copy, r is not modified.
    On a GPU `device` the two full-frame medians (most of detection's time on the CPU) run
    there by selection, with the same result."""
    if device != "cpu":
        from lumora.accel.stack import mad_sigma

        return max(mad_sigma(r, device), 1e-7)
    med = fast_median(r)
    d = np.subtract(r.ravel(), med)
    np.abs(d, out=d)
    return max(1.4826 * float(fast_median(d)), 1e-7)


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


def frame_luminance(img: np.ndarray, band: int = 256) -> np.ndarray:
    """luminance() of a float32 or float16 frame, in float32, the same values bit for bit.

    float16 frames are widened first so the result does not depend on the storage type.
    Row bands are converted in parallel threads (NumPy releases the GIL), and no float32
    copy of the whole colour frame is made."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    img = np.asarray(img)
    if img.ndim == 2:
        return np.asarray(img, np.float32)
    h = img.shape[0]
    out = np.empty(img.shape[:2], np.float32)

    def one(y0: int) -> None:
        out[y0:y0 + band] = luminance(np.asarray(img[y0:y0 + band], np.float32))

    starts = range(0, h, band)
    workers = min(8, os.cpu_count() or 1, len(starts))
    if workers <= 1:
        for y0 in starts:
            one(y0)
    else:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, starts))
    return out


class _Luminance:
    """Luminance of frames loaded on demand; only `keep` frames are held in memory. When
    full, the frame farthest from the one requested is dropped, so passes that move through
    the sequence one frame at a time, forward or backward, read each frame once."""

    def __init__(self, frames: Sequence[np.ndarray], keep: int):
        self.frames, self.keep = frames, max(1, keep)
        self._cache: dict[int, np.ndarray] = {}

    def __call__(self, j: int) -> np.ndarray:
        if j in self._cache:
            return self._cache[j]
        lum = frame_luminance(self.frames[j])
        self._cache[j] = lum
        while len(self._cache) > self.keep:
            del self._cache[max(self._cache, key=lambda k: abs(k - j))]
        return lum


class _Residuals:
    """Residual (frame minus the neighbour median, or minus a background) of any frame or
    crop, computed tile by tile so no stack of full frames is ever built."""

    def __init__(self, frames: Sequence[np.ndarray], window: int,
                 background: np.ndarray | None, tile: int, device: str = "cpu"):
        self.n, self.window, self.tile = len(frames), window, max(16, int(tile))
        self.device = device
        self.lum = _Luminance(frames, 2 * window + 1)
        self.bg = None if background is None else (
            background if background.ndim == 2 else luminance(background)).astype(np.float32)
        self.mask: np.ndarray | None = None  # sky mask at frame size, for exposure levels
        self._levels: dict[int, float] = {}

    def level(self, j: int | None) -> float:
        """Sky level of frame j (None: the background), to match exposures."""
        if j not in self._levels:
            self._levels[j] = sky_level(self.bg if j is None else self.lum(j), self.mask,
                                        self.device)
        return self._levels[j]

    def crop(self, i: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        cur = self.lum(i)
        h, w = cur.shape
        y0, y1, x0, x1 = max(0, y0), min(h, y1), max(0, x0), min(w, x1)
        out = np.empty((max(0, y1 - y0), max(0, x1 - x0)), np.float32)
        nb = _neighbours(i, self.n, self.window)
        for ty in range(y0, y1, self.tile):
            ys = slice(ty, min(y1, ty + self.tile))
            for tx in range(x0, x1, self.tile):
                xs = slice(tx, min(x1, tx + self.tile))
                lv = self.level(i)
                if self.bg is not None:
                    bg = self.bg[ys, xs] * _ratio(lv, self.level(None))
                elif len(nb) == 1:
                    bg = self.lum(nb[0])[ys, xs] * _ratio(lv, self.level(nb[0]))
                else:  # neighbours scaled to this frame's exposure first
                    bg = _median_of([self.lum(j)[ys, xs] * _ratio(lv, self.level(j))
                                     for j in nb])
                out[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = \
                    cur[ys, xs] - bg
        return out

    def full(self, i: int) -> np.ndarray:
        h, w = self.lum(i).shape
        return self.crop(i, 0, h, 0, w)


def detection_margin(h: int, horizon_margin: float = 0.03) -> int:
    """Pixels the sky mask is widened by for detection (a few % of the frame height)."""
    return max(2, int(round(horizon_margin * h)))


def _components(binary: np.ndarray, r: np.ndarray, sky: np.ndarray | None,
                min_length: float, min_straightness: float,
                exclude: np.ndarray | None) -> tuple[list, np.ndarray]:
    """Long, straight connected components of `binary` (inside `sky`), skipping any that
    touch `exclude`. Returns the measured components and a mask of their pixels."""
    if sky is not None:
        binary &= sky
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    found, kept = [], []
    for c in range(1, n_lab):
        if stats[c, cv2.CC_STAT_AREA] < min_length:
            continue
        bx, by = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_TOP]
        bw, bh = stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
        sel = lab[by:by + bh, bx:bx + bw] == c
        if exclude is not None and exclude[by:by + bh, bx:bx + bw][sel].any():
            continue
        ys, xs = np.nonzero(sel)
        ys, xs = ys + by, xs + bx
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
        kept.append(c)
    return found, np.isin(lab, kept)


def meteor_device(device: str | None) -> str:
    """Auto-enable CUDA only. Other accelerators still need explicit selection."""
    import os

    from lumora.accel.device import compute_device

    requested = device if device is not None else os.environ.get("LUMORA_DEVICE") or "auto"
    if device is None and requested.strip().lower() == "torch-cpu":
        return "cpu"  # the torch parity backend requires an explicit call
    dev = compute_device(device)
    if requested.strip().lower() == "auto":
        return "cuda" if dev == "cuda" else "cpu"
    return dev


def detect_streaks(frames: Sequence[np.ndarray], sky_mask: np.ndarray | None = None,
                   k: float = 5.0, min_length: float = 15.0, min_straightness: float = 0.8,
                   window: int = 2, background: np.ndarray | None = None,
                   horizon_margin: float = 0.03, tile: int = 1024,
                   report: dict | None = None, device: str | None = None) -> list[Streak]:
    """Find straight streaks that appear in one frame but not in its neighbours.

    Works at the frames' own resolution, tile by tile, holding only a few luminance frames
    at once (`frames` may load lazily). Any sequence of 2+ frames uses its neighbours as
    background; a single frame needs `background` (e.g. the stack). The sky mask is widened
    by `horizon_margin` of the height for detection only, so a streak touching the horizon
    is kept whole and the review decides. `report`, if given, receives the detection
    resolution, the per-frame residual noise and the margin used. `device` (see
    `lumora.accel.device.compute_device`): auto uses CUDA where available, otherwise CPU.
    Explicit devices override LUMORA_DEVICE. Only full-frame medians run on the GPU."""
    dev = meteor_device(device)
    n = len(frames)
    if n == 0:
        raise ValueError("meteor detection needs at least one frame")
    if n == 1 and background is None:
        raise ValueError("a single frame needs a background (e.g. the stack) to detect "
                         "meteors against")
    res = _Residuals(frames, window, background, tile, dev)
    h, w = res.lum(0).shape
    margin = detection_margin(h, horizon_margin)
    sky = None
    if sky_mask is not None:
        m = sky_mask if sky_mask.shape == (h, w) else cv2.resize(
            sky_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        res.mask = m
        sky = cv2.dilate((m > 0.5).astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (2 * margin + 1, 2 * margin + 1)))
    streaks: list[Streak] = []
    noises: list[float] = []
    passes = {"direct": 0, "matched": 0}
    for i in range(n):
        r = res.full(i)
        noises.append(_noise(r, dev))
        direct = (r > k * noises[i]).astype(np.uint8)
        # second pass, matched to thin lines: a faint streak only a few sigma above the
        # noise in each pixel stands out once its neighbours are averaged in. It only adds
        # streaks that do not touch anything the direct pass found.
        rs = cv2.GaussianBlur(r, (0, 0), 1.0)
        matched = ((rs > k * _noise(rs, dev)) & (r > 0.5 * k * noises[i])).astype(np.uint8)
        del rs
        found, taken = _components(direct, r, sky, min_length, min_straightness, None)
        extra, _ = _components(matched, r, sky, min_length, min_straightness, taken)
        passes["direct"] += len(found)
        passes["matched"] += len(extra)
        found += extra
        del r, direct, matched, taken
        found.sort(key=lambda f: (f[0][0], f[0][1]))
        for j, (p0, p1, length, width, straight, peak, prof) in enumerate(found):
            pk = max(float(prof.max()), 1e-9)
            streaks.append(Streak(
                id=f"f{i}-s{j}", frame=i, x0=float(p0[0]), y0=float(p0[1]), x1=float(p1[0]),
                y1=float(p1[1]), length_px=round(length, 1), width_px=round(width, 2),
                straightness=round(straight, 3), peak=round(peak, 5),
                profile=[round(float(v) / pk, 3) for v in prof],
                snr=round(peak / noises[i], 2),
                flux=round(float(np.clip(prof, 0, None).mean()) * length, 6)))
    for s, c in zip(streaks, _frames_present_all(streaks, res, noises), strict=True):
        s.frames_present = c
    if report is not None:
        report.update(resolution=[w, h], frames=n, noise=[round(v, 7) for v in noises],
                      horizon_margin_px=margin, tile=res.tile,
                      background="stack" if background is not None else "neighbours",
                      candidates=len(streaks), passes=passes, device=dev)
    return streaks


def _frames_present_all(streaks: Sequence[Streak], res: _Residuals,
                        noises: list[float]) -> list[int]:
    """frames_present of every streak: 1 + consecutive neighbouring frames with something on
    the same (extended) line (see `_LineCheck`).

    The walks run through the sequence in frame order, once forward and once backward,
    checking every candidate that has reached frame j while its neighbours are loaded, so
    each frame is read at most once per direction however many candidates there are (a
    walk per candidate re-read up to seven whole frames each, a RAW decode apiece when the
    frames are streamed). Each check is the same as walking one candidate at a time."""
    checks = [_LineCheck(s) for s in streaks]
    counts = [1] * len(streaks)
    for step in (-1, 1):
        due: dict[int, list[int]] = {}
        for k, s in enumerate(streaks):
            if 0 <= s.frame + step < res.n:
                due.setdefault(s.frame + step, []).append(k)
        order = range(res.n - 1, -1, -1) if step < 0 else range(res.n)
        for j in order:
            for k in due.pop(j, []):
                if checks[k](res, noises, j):
                    counts[k] += 1
                    if 0 <= j + step < res.n:
                        due.setdefault(j + step, []).append(k)
    return counts


class _LineCheck:
    """Whether frame j has something on a streak's extended line.

    A neighbour counts only if a streak-length stretch of the extended line is mostly
    above that frame's own sky background, measured on parallel lines beside the track.
    A fixed noise multiple is not enough: real skies (stars, heavy-tailed noise) light up
    15-40% of any line, which made single-frame meteors look like planes. Only the crop
    around the extended line is computed for each neighbour.
    """

    def __init__(self, s: Streak, n: int = 96, min_fill: float = 0.6):
        x0, y0, x1, y1 = s.x0, s.y0, s.x1, s.y1
        self.xs, self.ys = _samples(x0, y0, x1, y1, n, extend=1.0)
        length = max(float(np.hypot(x1 - x0, y1 - y0)), 1e-9)
        self.nx, self.ny = -(y1 - y0) / length, (x1 - x0) / length
        step = max(6.0, 2.0 * s.width_px)
        self.offsets = [k * step for k in (-3, -2, -1, 1, 2, 3)]
        self.win = max(1, round(n / 3))  # the extended line is three streak lengths long
        self.min_fill = min_fill
        pad = int(np.ceil(3 * step)) + 4
        self.box = (int(np.floor(self.ys.min())) - pad, int(np.ceil(self.ys.max())) + pad + 1,
                    int(np.floor(self.xs.min())) - pad, int(np.ceil(self.xs.max())) + pad + 1)

    def __call__(self, res: _Residuals, noises: list[float], j: int) -> bool:
        cy0, cy1, cx0, cx1 = self.box
        xs, ys = self.xs, self.ys
        ox, oy = max(0, cx0), max(0, cy0)
        r = res.crop(j, cy0, cy1, cx0, cx1)
        v = _line_values(r, xs - ox, ys - oy, 2)
        bg = np.concatenate([_line_values(r, xs + o * self.nx - ox, ys + o * self.ny - oy, 2)
                             for o in self.offsets])
        bg = bg[np.isfinite(bg)]
        thr = 4 * noises[j]
        if bg.size:
            thr = max(thr, float(np.quantile(bg, 0.9)))
        valid = np.isfinite(v)
        hit = valid & (np.nan_to_num(v, nan=-np.inf) > thr)
        kern = np.ones(self.win)
        n_hit = np.convolve(hit.astype(float), kern, "valid")
        n_valid = np.convolve(valid.astype(float), kern, "valid")
        ok = n_valid >= self.win / 2
        return bool(ok.any() and (n_hit[ok] / n_valid[ok]).max() >= self.min_fill)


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


def meteor_light(residual: np.ndarray, smask: np.ndarray) -> np.ndarray:
    """The light a meteor adds: the residual (frame minus sky) inside the streak mask,
    never negative.

    Clipping alone would drop the negative half of the noise and count the positive half as
    meteor light, so a faint meteor would come out too bright. The kept pixels are scaled
    per channel (never up) so that their sum is the unclipped sum inside the mask."""
    light = residual * smask[..., None]
    true = light.sum(axis=(0, 1), dtype=np.float64)
    light = np.clip(light, 0, None)
    kept = light.sum(axis=(0, 1), dtype=np.float64)
    share = np.clip(true / np.maximum(kept, 1e-12), 0, 1)
    return light * share.astype(light.dtype)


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

    crops: dict[str, bytes] = {}
    for i in sorted({s.frame for s in streaks}):  # each frame loaded once
        frame = frames[i]
        crops.update({s.id: crop_jpeg(frame, s) for s in streaks if s.frame == i})
        del frame
    return [MeteorCandidate(
        id=s.id, crop_jpeg=crops[s.id], length_px=s.length_px,
        frames_present=s.frames_present, straightness=min(1.0, s.straightness),
        width_px=s.width_px, peak_brightness=round(float(linear_to_srgb(
            np.array([s.peak], np.float32))[0]), 3),
        brightness_profile=s.profile, snr=s.snr, taper=s.taper) for s in streaks]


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
                             on_layer: Callable[[str, int, int, np.ndarray, np.ndarray],
                                                None] | None = None,
                             registration: Literal["rigid", "wide"] = "rigid",
                             lens: Lens | None = None,
                             registered: list[dict] | None = None,
                             ) -> tuple[np.ndarray, list[MeteorPhotometry]]:
    """Blend the chosen meteors onto `base` and report each meteor's photometry.

    `brightness` scales every meteor equally (the only knob a plan has). `overrides` maps
    streak id -> gain set by the user; it replaces the global scale for that meteor.
    `on_layer(id, top, left, pixels, mask)` receives each meteor as a cut-out that, laid over
    what is below it, gives exactly the composite.

    registration "wide" maps each frame to the base through `lens` with a local correction
    field (lumora.multi.skywarp) instead of one rotation and shift; `registered`, if given,
    then receives one row of star offsets per frame. The mapping stretches a wide frame
    unevenly, so meteor light is scaled by the local change of area: its total is kept."""
    from lumora.multi.astro_stack import register_sky
    from lumora.multi.skywarp import SkyWarp, apply_maps, register_sky_wide

    if registration not in ("rigid", "wide"):
        raise ValueError(f"unknown registration {registration!r}")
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

    warps: dict[int, SkyWarp] = {}

    def wide(j: int) -> tuple:  # dense maps are as big as a frame: rebuilt, not kept
        if j not in warps:
            warps[j], rep = register_sky_wide(base, frames[j], sky_mask, lens)
            if registered is not None:
                registered.append({"frame": j, **rep.to_dict()})
        maps = warps[j].maps()
        return maps, SkyWarp.area_scale(maps)[..., None]

    report = []
    for s in keep:
        src = frames[s.frame]
        lv = level(s.frame)
        bg = np.median(np.stack([frames[j] * _ratio(lv, level(j))
                                 for j in _neighbours(s.frame, n, window)]), axis=0)
        smask = streak_mask(s, src.shape[:2])
        meteor = meteor_light(src - bg, smask)
        gain = _ratio(base_level, lv)
        overridden = s.id in overrides
        scale = float(overrides[s.id]) if overridden else float(brightness)
        lum_m = luminance(meteor)
        flux, peak = float(lum_m.sum()), float(lum_m.max())
        if registration == "wide":
            maps, area = wide(s.frame)

            def to_base(img, _maps=maps):
                return apply_maps(img, _maps)
        else:
            warp, area = register_sky(base, src, sky_mask), None

            def to_base(img, _warp=warp):
                return cv2.warpAffine(img, _warp, (w, h), flags=cv2.INTER_LINEAR
                                      | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_CONSTANT)

        layer = to_base(meteor * (gain * scale))
        if area is not None:
            layer *= area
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
        if on_layer is not None:
            touched = np.any(out != before, axis=-1)
            ys, xs = np.nonzero(touched.any(1))[0], np.nonzero(touched.any(0))[0]
            if ys.size:
                cut = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
                on_layer(s.id, int(ys[0]), int(xs[0]), out[cut].copy(),
                         touched[cut].astype(np.float32))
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
                      overrides: Mapping[str, float] | None = None,
                      registration: Literal["rigid", "wide"] = "rigid",
                      lens: Lens | None = None) -> np.ndarray:
    """Blend the chosen meteors onto `base`, each registered to it on the stars."""
    return composite_meteors_report(base, frames, streaks, sky_mask, include, blend,
                                    brightness, window, overrides,
                                    registration=registration, lens=lens)[0]


@dataclass
class MeteorDetection:
    """Everything one detection pass over a sequence of files produced."""
    streaks: list[Streak]  # at the detection resolution (multiply by 1 / scale for full)
    frames: Sequence[np.ndarray]  # frames at the detection resolution, loaded on demand
    thumbs: list[np.ndarray]  # small copies (sky mask, radiant preview)
    sky_mask: np.ndarray  # at thumbnail size
    report: dict
    scale: float  # detection size / full size
    shape: tuple[int, int]  # full-resolution (h, w)

    def full_res_streaks(self) -> list[Streak]:
        return [s.scaled(1 / self.scale) for s in self.streaks]


def detect_in_files(files: Sequence, max_side: int | None = None, sensitivity: float = 5.0,
                    background_path: str | None = None,
                    horizon_margin: float = 0.03,
                    device: str | None = None) -> MeteorDetection:
    """Detect streaks in a sequence of image files exactly as the `detect_meteors` tool
    does (used by the tool and by the meteor benchmark). Streams the files twice: once for
    small copies (sky mask), once at the detection size (full resolution by default).
    `device`: see `detect_streaks`."""
    from pathlib import Path

    from lumora.ai.frames import StreamFrames, downscale
    from lumora.core.raw import load
    from lumora.multi.astro_stack import sky_mask_from_motion

    stream = StreamFrames(files)
    thumbs, full_shape = [], None
    for f in stream:  # pass 1: small copies for the sky mask only
        full_shape = f.shape[:2]
        thumbs.append(downscale(f, 1024))
    if full_shape is None:
        raise ValueError("no frames given")
    h, w = full_shape
    scale = 1.0 if max_side is None else min(1.0, max_side / max(h, w))

    class _Frames(Sequence):  # pass 2: frames at the detection size, loaded on demand
        def __len__(self):
            return len(stream)

        def __getitem__(self, i):
            img = stream[i]
            return img if scale >= 1.0 else downscale(img, max_side)

    frames = _Frames()
    background = None
    if background_path:
        background = load(Path(background_path)).data
        if scale < 1.0:
            background = downscale(background, max_side)
    mask = sky_mask_from_motion(thumbs) if len(thumbs) >= 2 else np.ones(
        thumbs[0].shape[:2], np.float32)
    report: dict = {}
    streaks = detect_streaks(frames, mask, k=sensitivity, background=background,
                             horizon_margin=horizon_margin, report=report, device=device)
    return MeteorDetection(streaks, frames, thumbs, mask, report, scale, (h, w))
