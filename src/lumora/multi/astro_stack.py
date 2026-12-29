"""Astro stacking with separate sky and foreground.

Phase-0 reference: github.com/Wang-Zhiping/geminids-2025-processing (MIT).

- `detect_stars` / `star_quality`: background-subtracted peak detection and second-moment
  star shapes (FWHM, elongation): the measurements for frame selection.
- `register_sky`: phase correlation seed + ECC (rotation + shift) on a star image restricted
  to the sky, so the foreground does not drag the registration.
- `sky_mask_from_motion`: rough sky/ground split from where stars move and the background
  is brighter; the AI can override it with a horizon polyline (lumora.ai.astro).
- `stack_sky_and_ground`: registered, outlier-rejected sky stack; unregistered foreground
  stack; feathered composite.

For heavy datasets, delegate to Siril (lumora.engines.siril). Which frames to keep, the
reference, the rejection method and the horizon are decisions (lumora.ai.astro).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np

from lumora.core.color import luminance

if TYPE_CHECKING:
    from lumora.multi.skymap import Lens
    from lumora.multi.skywarp import SkyWarp

Method = Literal["sigma_clip", "median", "mean"]


def sigma_clip_mean(stack: np.ndarray, kappa: float = 2.5, iters: int = 3) -> np.ndarray:
    """Per-pixel kappa-sigma clipped mean over axis 0. stack: N x H x W x C.

    Statistics are accumulated in float64. Scratch buffers are reused across iterations
    (`combine` calls this per strip, so they stay small)."""
    data = stack.astype(np.float32, copy=False)
    mask = np.ones(data.shape, dtype=bool)
    kept = np.empty(data.shape, np.float32)
    diff = np.empty(data.shape, np.float64)
    sq = np.empty(data.shape, np.float64)
    for _ in range(iters):
        cnt = np.maximum(mask.sum(axis=0), 1)
        kept.fill(0)
        np.copyto(kept, data, where=mask)
        mean = kept.sum(axis=0) / cnt
        np.subtract(data, mean, out=diff)
        np.square(diff, out=sq)
        np.copyto(sq, 0, where=~mask)
        std = np.sqrt(sq.sum(axis=0) / cnt)
        np.abs(diff, out=diff)
        new = diff <= kappa * std + 1e-12
        if (new == mask).all():
            break
        mask = new
    cnt = np.maximum(mask.sum(axis=0), 1)
    kept.fill(0)
    np.copyto(kept, data, where=mask)
    return (kept.sum(axis=0) / cnt).astype(np.float32)


def _combine_block(stack: np.ndarray, method: Method, kappa: float) -> np.ndarray:
    if method == "sigma_clip":
        return sigma_clip_mean(stack, kappa)
    if method == "median":
        return np.median(stack, axis=0).astype(np.float32)
    return stack.mean(axis=0).astype(np.float32)


def _strip_rows(n: int, row_bytes: int, strip_mb: float) -> int:
    """Rows per strip so one N-frame strip stays within `strip_mb`."""
    return max(1, int(strip_mb * 2**20) // max(1, n * row_bytes))


def _combine_rows(fetch: Callable[[int, int, type], np.ndarray], n: int,
                  shape: tuple[int, ...], method: Method, kappa: float, strip_mb: float | None,
                  workers: int | None, device: str | None = None,
                  half: bool = False) -> np.ndarray:
    """Combine N frames strip by strip. `fetch(y0, y1, dtype)` returns the N x rows x ...
    block in `dtype`: float32 for the CPU; float16 for a GPU when the frames are float16
    (`half`), which halves the copy to the device. The device computes in float32.

    Every output pixel depends only on its own column through the stack, so strips are
    independent: the result is identical to combining the whole array, in any order and
    on any number of threads (NumPy and OpenCV release the GIL on large arrays).

    `device` ('cuda', 'mps', 'auto', ...) combines each strip with PyTorch on that device
    (`lumora.accel.stack`, within a tested tolerance of the CPU result); None or 'cpu'
    keeps the NumPy path. 'auto' without an accelerator also stays on NumPy.
    """
    if method not in ("sigma_clip", "median", "mean"):
        raise ValueError(f"unknown stacking method {method!r}")
    from lumora.accel.stack import resolve_device

    dev = resolve_device(device)
    # A mean is one pass over the data: copying it to the GPU costs more than it saves
    # (measured 0.55x on an RTX 3080 Ti), so it always stays on the CPU.
    gpu = dev != "cpu" and method != "mean"
    if gpu:
        from lumora.accel.stack import combine_block as torch_block
        from lumora.accel.stack import release
        from lumora.accel.stack import strip_mb as device_strip_mb
    out = np.empty(shape, np.float32)
    h = shape[0]
    dtype = np.float16 if gpu and half else np.float32
    rows = _strip_rows(n, out[:1].nbytes, strip_mb or (device_strip_mb(dev) if gpu else 32.0))
    spans = [(y0, min(h, y0 + rows)) for y0 in range(0, h, rows)]

    def job(span: tuple[int, int]) -> None:
        y0, y1 = span
        block = fetch(y0, y1, dtype)
        out[y0:y1] = (torch_block(block, method, kappa, dev) if gpu
                      else _combine_block(block, method, kappa))

    # On a GPU, two threads overlap reading the next strip with combining this one.
    workers = workers or (2 if gpu else min(8, os.cpu_count() or 1))
    if workers <= 1 or len(spans) == 1:
        for span in spans:
            job(span)
    else:
        with ThreadPoolExecutor(min(workers, len(spans))) as pool:
            list(pool.map(job, spans))
    if gpu:
        release(dev)
    return out


def combine(frames: np.ndarray | Sequence[np.ndarray], method: Method = "sigma_clip",
            kappa: float = 2.5, *, strip_mb: float | None = None,
            workers: int | None = None, device: str | None = None) -> np.ndarray:
    """Per-pixel combination of N frames (an N x H x ... array or a sequence of frames).

    Works on horizontal strips of at most `strip_mb` (default 32; 256 on a GPU, 64 on an
    Apple one) across all frames, so peak memory is the output plus a few strips per worker
    instead of several copies of every frame. `device`: see `_combine_rows`.
    """
    n = len(frames)
    if n == 0:
        raise ValueError("no frames to combine")

    def fetch(y0: int, y1: int, dtype: type) -> np.ndarray:
        if isinstance(frames, np.ndarray):
            return frames[:, y0:y1].astype(dtype, copy=False)
        return np.stack([np.asarray(f[y0:y1], dtype) for f in frames])

    return _combine_rows(fetch, n, tuple(frames[0].shape), method, kappa, strip_mb, workers,
                         device, half=_all_half(frames))


def _all_half(frames: np.ndarray | Sequence[np.ndarray]) -> bool:
    if isinstance(frames, np.ndarray):
        return frames.dtype == np.float16
    return all(f.dtype == np.float16 for f in frames)


# ---- stars ----------------------------------------------------------------------------------

def _residual(y: np.ndarray, size: int = 9) -> tuple[np.ndarray, np.ndarray, float]:
    """(star residual, background, noise sigma) of a luminance image."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    bg = cv2.GaussianBlur(cv2.morphologyEx(y, cv2.MORPH_OPEN, k), (0, 0), size / 2)
    r = y - bg
    noise = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    return r, bg, max(noise, 1e-7)


def detect_stars(img: np.ndarray, mask: np.ndarray | None = None, k: float = 5.0,
                 max_stars: int = 500) -> np.ndarray:
    """Star positions and peaks, brightest first: N x 3 array of (x, y, peak residual)."""
    y = luminance(img).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    r, _, noise = _residual(y)
    sm = cv2.GaussianBlur(r, (0, 0), 1.0)
    peaks = (sm == cv2.dilate(sm, np.ones((5, 5), np.uint8))) & (r > k * noise)
    edge = 4
    peaks[:edge], peaks[-edge:], peaks[:, :edge], peaks[:, -edge:] = False, False, False, False
    if mask is not None:
        peaks &= mask > 0.5
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-r[ys, xs])[:max_stars]
    return np.stack([xs[order], ys[order], r[ys, xs][order]], axis=1).astype(np.float32) \
        if len(order) else np.zeros((0, 3), np.float32)


def star_quality(img: np.ndarray, mask: np.ndarray | None = None,
                 n_shape: int = 40, half: int = 7) -> dict[str, float]:
    """Star count, median FWHM (px), median elongation (1 = round), background and noise."""
    y = luminance(img).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    r, bg, noise = _residual(y)
    stars = detect_stars(y, mask)
    fwhms, elongs = [], []
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    h, w = y.shape
    for x, yc, _ in stars[:n_shape]:
        x, yc = int(x), int(yc)
        if not (half <= x < w - half and half <= yc < h - half):
            continue
        win = np.clip(r[yc - half:yc + half + 1, x - half:x + half + 1] - 2 * noise, 0, None)
        s = win.sum()
        if s <= 0:
            continue
        mx, my = (win * xx).sum() / s, (win * yy).sum() / s
        ixx = (win * (xx - mx) ** 2).sum() / s
        iyy = (win * (yy - my) ** 2).sum() / s
        ixy = (win * (xx - mx) * (yy - my)).sum() / s
        tr, det = ixx + iyy, ixx * iyy - ixy * ixy
        disc = np.sqrt(max(tr * tr / 4 - det, 0))
        l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-6)
        fwhms.append(2.355 * np.sqrt((l1 + l2) / 2))
        elongs.append(np.sqrt(l1 / l2))
    sel = mask > 0.5 if mask is not None else slice(None)
    return {"stars": int(len(stars)),
            "fwhm_px": round(float(np.median(fwhms)), 3) if fwhms else 0.0,
            "elongation": round(float(np.median(elongs)), 3) if elongs else 0.0,
            "background": round(float(np.median(bg[sel])), 5),
            "noise": round(noise, 6)}


# ---- registration -----------------------------------------------------------------------------

def _star_image(img: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    y = luminance(img).astype(np.float32)
    r, _, noise = _residual(y)
    s = np.sqrt(np.clip(r - 2 * noise, 0, None))
    if mask is not None:
        s = s * (mask > 0.5)
    return cv2.GaussianBlur(s, (0, 0), 1.5)


def _area(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img.astype(np.float32, copy=False), size, interpolation=cv2.INTER_AREA)


def register_sky(ref: np.ndarray, mov: np.ndarray, sky_mask: np.ndarray | None = None,
                 max_side: int = 2000,
                 downscale: Callable[[np.ndarray, tuple[int, int]], np.ndarray] = _area
                 ) -> np.ndarray:
    """2x3 rigid warp mapping reference coordinates to `mov` (use WARP_INVERSE_MAP).

    Registration runs on frames downscaled to `max_side` with `downscale(img, (w, h))`
    (float32 area average; a GPU version saves converting float16 frames on the CPU)."""
    h, w = ref.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        size = (round(w * s), round(h * s))
        ref = downscale(ref, size)
        mov = downscale(mov, size)
        if sky_mask is not None:
            sky_mask = cv2.resize(sky_mask, size, interpolation=cv2.INTER_AREA)
    else:
        ref = ref.astype(np.float32, copy=False)
        mov = mov.astype(np.float32, copy=False)
    a, b = _star_image(ref, sky_mask), _star_image(mov, sky_mask)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    warp = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    m = None if sky_mask is None else (sky_mask > 0.5).astype(np.uint8)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_EUCLIDEAN, criteria, m, 3)
    except cv2.error:
        pass
    warp = warp.astype(np.float32).copy()
    warp[:, 2] /= s
    return warp


# ---- sky / ground -------------------------------------------------------------------------------

def sky_mask_from_motion(frames: Sequence[np.ndarray], max_side: int = 800,
                         min_contrast: float = 0.15) -> np.ndarray:
    """Rough sky mask (H x W, 0..1): per column, the split that best separates the moving,
    brighter sky from the static foreground. All sky when there is no clear split."""
    h, w = frames[0].shape[:2]
    sc = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * sc)), max(1, round(h * sc)))
    res, bgs = [], []
    for f in frames:
        f = f.astype(np.float32, copy=False)  # float16 sequences: one frame at a time
        y = luminance(cv2.resize(f, size, interpolation=cv2.INTER_AREA)).astype(np.float32)
        r, bg, _ = _residual(y)
        res.append(np.clip(r, 0, None))
        bgs.append(bg)
    sigma = max(size) / 60
    motion = cv2.GaussianBlur(np.std(np.stack(res), axis=0), (0, 0), sigma)
    bright = cv2.GaussianBlur(np.median(np.stack(bgs), axis=0), (0, 0), sigma)
    mask = _split_sky(0.5 * _norm(motion) + 0.5 * _norm(bright), h, w, min_contrast)
    return np.ones((h, w), np.float32) if mask is None else mask


def _norm(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, [2, 98])
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)


def _split_sky(score: np.ndarray, h: int, w: int, min_contrast: float,
               edge: np.ndarray | None = None, min_step: float = 0.0
               ) -> np.ndarray | None:
    """Per column, the row that best separates a high-scoring sky (top) from a low-scoring
    foreground (bottom); a feathered H x W mask, or None when there is no clear split.
    With `edge` (a sharp, star-free brightness image at the score's size) each column's
    split is moved to the strongest brightness step near it."""
    hh = score.shape[0]
    csum = np.cumsum(score, axis=0)
    total = csum[-1]
    k = np.arange(1, hh)[:, None]
    above = csum[:-1] / k
    below = (total - csum[:-1]) / (hh - k)
    contrast = above - below
    # Otsu-style between-class variance: a tiny bright segment cannot win on contrast alone
    frac = k / hh
    between = frac * (1 - frac) * np.clip(contrast, 0, None) ** 2
    split = np.argmax(between, axis=0) + 1
    best = contrast[split - 1, np.arange(score.shape[1])]
    if float(np.median(best)) < min_contrast:
        return None
    # Columns without a clear split (e.g. no stars passed there) take their neighbours'.
    cols = np.arange(score.shape[1])
    good = best >= 0.6 * float(np.median(best))
    split = np.interp(cols, cols[good], split[good]) if good.any() else split
    if edge is not None:
        split = _refine_split(edge, split, min_step=min_step)
    win = max(3, (score.shape[1] // 10) | 1)
    pad = win // 2
    padded = np.pad(split.astype(np.float32), pad, mode="edge")
    smooth = np.array([np.median(padded[i:i + win]) for i in range(score.shape[1])])
    horizon = cv2.resize(smooth[None, :] / hh, (w, 1), interpolation=cv2.INTER_LINEAR)[0]
    rows = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / h
    mask = (rows < horizon[None, :]).astype(np.float32)
    return cv2.GaussianBlur(mask, (0, 0), max(1.0, max(h, w) / 400))


def _refine_split(edge: np.ndarray, split: np.ndarray, band: int = 4,
                  min_step: float = 0.0) -> np.ndarray:
    """Move each column's split to the largest brightness step (mean of `band` rows above
    minus `band` rows below, same sign as overall) within a window around it: the lowest
    strong step, since a lit cloud band above the horizon makes a step too."""
    hh, ww = edge.shape
    e = cv2.blur(edge, (5, 1))  # average a few columns against noise
    c = np.vstack([np.zeros((1, ww), np.float32), np.cumsum(e, axis=0, dtype=np.float64)])
    r = max(band + 1, hh // 5)
    out = split.astype(np.float32).copy()
    for j in range(ww):
        s0 = int(round(split[j]))
        lo, hi = max(band, s0 - r), min(hh - band, s0 + r)
        if hi <= lo:
            continue
        ks = np.arange(lo, hi + 1)
        up = (c[ks, j] - c[ks - band, j]) / band
        dn = (c[ks + band, j] - c[ks, j]) / band
        step = up - dn
        sign = 1.0 if (c[s0, j] / max(s0, 1)) >= (c[hh, j] - c[s0, j]) / max(hh - s0, 1) \
            else -1.0
        st = sign * step
        peak = np.r_[st[:-1] >= st[1:], True] & np.r_[True, st[1:] > st[:-1]]
        strong = np.nonzero(peak & (st >= 0.25 * st.max()) & (st > min_step))[0]
        out[j] = ks[strong[-1]] if st.max() > 0 and len(strong) else ks[int(np.argmax(st))]
    return out


def sky_mask_from_image(img: np.ndarray, max_side: int = 800, min_contrast: float = 0.15,
                        min_stars: int = 20) -> tuple[np.ndarray | None, str]:
    """Sky mask (H x W, 0..1) of a single night image and where it came from.

    Per column, the split that best separates the starry, brighter sky from the starless
    foreground. Returns (mask, "auto") when there is a clear split, (all ones, "all_sky")
    when stars fill the frame down to the bottom edge, and (None, "none") when there is no
    evidence of sky at all: callers must not correct the whole frame then.
    """
    h, w = img.shape[:2]
    sc = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * sc)), max(1, round(h * sc)))
    y = luminance(cv2.resize(img, size, interpolation=cv2.INTER_AREA)).astype(np.float32)
    r, bg, noise = _residual(y)
    sm = cv2.GaussianBlur(r, (0, 0), 1.0)
    peaks = ((sm == cv2.dilate(sm, np.ones((5, 5), np.uint8))) & (r > 5 * noise))
    peaks[:4], peaks[-4:], peaks[:, :4], peaks[:, -4:] = False, False, False, False
    if int(peaks.sum()) < min_stars:
        return None, "none"
    # stars are sparse: average them along the horizon, keep the vertical edge sharp
    sx, sy = max(size) / 25, max(size) / 120
    density = cv2.GaussianBlur(peaks.astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy)
    # log: a bright dome must not make the rest of the sky look like ground
    bright = cv2.GaussianBlur(np.log(np.clip(bg, 0, None) + max(noise, 1e-6)), (0, 0),
                              sigmaX=sx, sigmaY=sy)
    # stars removed, the horizon kept sharp
    edge = cv2.medianBlur(cv2.morphologyEx(y, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), 5)
    mask = _split_sky(0.6 * _norm(density) + 0.4 * _norm(bright), h, w, min_contrast, edge,
                      min_step=3 * noise)
    if mask is not None:
        # a foreground has (almost) no stars; a split with stars below it is sky structure
        # such as the Milky Way or a gradient
        ms = cv2.resize(mask, size, interpolation=cv2.INTER_AREA) > 0.5
        above = peaks[ms].mean() if ms.any() else 0.0
        below = peaks[~ms].mean() if (~ms).any() else 0.0
        if below < 0.25 * above:
            return mask, "auto"
    # No foreground: stars all the way down means the frame is all sky.
    rows = peaks.sum(axis=1).astype(np.float32)
    q = max(1, len(rows) // 4)
    top, bottom = rows[:q].sum(), rows[-q:].sum()
    if bottom >= 0.4 * max(top, 1.0):
        return np.ones((h, w), np.float32), "all_sky"
    return None, "none"


def _strip_warp(warp: np.ndarray, y0: int) -> np.ndarray:
    """The inverse-map warp for output rows starting at y0 (dst y = y' + y0)."""
    w = warp.astype(np.float64).copy()
    w[:, 2] += w[:, 1] * y0
    return w


def _source_rows(warp: np.ndarray, y0: int, y1: int, w: int, h: int) -> tuple[int, int]:
    """Source rows an inverse-map warp reads for output rows y0..y1 (bilinear, one row of
    margin), or all rows when it reaches past the frame (border reflection)."""
    xs = np.array([0.0, w - 1.0, 0.0, w - 1.0])
    ys = np.array([y0, y0, y1 - 1.0, y1 - 1.0])
    sy = warp[1, 0] * xs + warp[1, 1] * ys + warp[1, 2]
    lo, hi = int(np.floor(sy.min())) - 1, int(np.ceil(sy.max())) + 2
    if lo < 0 or hi > h:
        return 0, h
    return lo, hi


Registration = Literal["rigid", "wide"]


def register_frames(frames: Sequence[np.ndarray], ref_index: int = 0,
                    seen: np.ndarray | None = None, registration: Registration = "rigid",
                    lens: Lens | None = None, device: str | None = None,
                    report: list[dict[str, Any]] | None = None
                    ) -> list[np.ndarray | SkyWarp | None]:
    """How each frame maps onto the reference (None for the reference itself), for
    `stack_sky_and_ground(warps=...)`. seen: where to look for stars (default: everywhere).

    "rigid": one rotation and shift (`register_sky`). "wide": through `lens` with a field of
    local shifts (`lumora.multi.skywarp`), for lenses whose corners a rigid warp misses;
    `report` then receives one row of star offsets per registered frame."""
    from lumora.accel.stack import downscale_area, release, resolve_device

    if registration not in ("rigid", "wide"):
        raise ValueError(f"unknown registration {registration!r}")
    dev = resolve_device(device)

    def on_device(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        return downscale_area(img, size, dev)

    small = _area if dev == "cpu" else on_device
    # float32 once for all frames when it is not downscaled on a device
    ref = frames[ref_index] if dev != "cpu" else frames[ref_index].astype(np.float32, copy=False)
    if registration == "wide":
        from lumora.multi.skywarp import SkyStars, register_sky_wide

        prepared = SkyStars.of(ref, seen, downscale=small)
    warps: list[np.ndarray | SkyWarp | None] = []
    for i, f in enumerate(frames):
        if i == ref_index:
            warps.append(None)
        elif registration == "rigid":
            warps.append(register_sky(ref, f, seen, downscale=small))
        else:
            warp, row = register_sky_wide(prepared, f, seen, lens, downscale=small)
            warps.append(warp)
            if report is not None:
                report.append({"frame": i, **row.to_dict()})
        release(dev)  # each frame was on the device whole
    return warps


def _wide_rows(warp: SkyWarp, frame: np.ndarray, y0: int, y1: int
               ) -> tuple[np.ndarray | None, tuple[np.ndarray, np.ndarray], np.ndarray]:
    """What output rows y0..y1 of a wide-angle warp read: the source rows (None when the
    frame shows nothing there), the maps into them and where the frame has data. Elsewhere
    the reference's own pixel stands in."""
    mx, my = warp.maps(y0, y1)
    inside = warp.covered((mx, my))
    if not inside.any():
        return None, (mx, my), inside
    b0 = int(np.floor(my[inside].min()))
    b1 = min(frame.shape[0], int(np.ceil(my[inside].max())) + 1)
    return frame[b0:b1], (mx, my - np.float32(b0)), inside


def stack_sky_and_ground(frames: list[np.ndarray], sky_mask: np.ndarray | None,
                         ref_index: int = 0, method: Method = "sigma_clip",
                         kappa: float = 2.5, *, strip_mb: float | None = None,
                         workers: int | None = None, device: str | None = None,
                         register_in: np.ndarray | None = None,
                         warps: Sequence[np.ndarray | SkyWarp | None] | None = None
                         ) -> dict[str, np.ndarray]:
    """Return {'sky', 'ground', 'composite'}. sky_mask: H x W in [0, 1] (1 = sky); None =
    all sky (tracked or sky-only sequences: everything is registered). register_in: where to
    look for stars when registering (default: sky_mask). warps: from `register_frames`, when
    the frames were registered before or need the wide-angle model.

    Registration is measured on whole frames, but each frame is warped strip by strip while
    stacking, so no registered copy of the sequence is ever held in memory. Frames may be
    float16 (`lumora.ai.frames.load_compact`): each strip reads only the source rows its
    warp needs and converts them to float32.

    With a GPU `device` the downscale for registration, the warp and the stack all run on
    the device (`lumora.accel.stack`); only the registration itself (on <= 2000 px
    images) stays on the CPU. Results match the CPU path within a tested tolerance."""
    from lumora.accel.stack import resolve_device

    ref = frames[ref_index]
    h, w = ref.shape[:2]
    m = np.ones((h, w), np.float32) if sky_mask is None else sky_mask.astype(np.float32)
    seen = m if register_in is None else register_in.astype(np.float32)
    dev = resolve_device(device)
    on_device = dev != "cpu" and method != "mean"
    if on_device:
        from lumora.accel.stack import remap_rows, to_device, warp_rows
    if warps is None:
        warps = register_frames(frames, ref_index, seen, device=dev if on_device else "cpu")

    def fetch(y0: int, y1: int, dtype: type) -> Any:
        rows = y1 - y0
        if on_device:
            import torch

            parts = []
            for f, warp in zip(frames, warps, strict=True):
                if warp is None:
                    parts.append(to_device(f[y0:y1], dev))
                    continue
                if not isinstance(warp, np.ndarray):
                    src, maps, inside = _wide_rows(warp, f, y0, y1)
                    own = to_device(ref[y0:y1], dev)
                    parts.append(own if src is None else remap_rows(src, *maps, inside, own, dev))
                    continue
                sw = _strip_warp(warp, y0)
                b0, b1 = _source_rows(sw, 0, rows, w, h)
                sw[1, 2] -= b0
                parts.append(warp_rows(f[b0:b1], sw, rows, w, dev))
            return torch.stack(parts)
        # Warped strips are float32 here: casting them back to float16 would round every
        # sample a second time.
        out = np.empty((len(frames), rows, *ref.shape[1:]), np.float32)
        for i, (f, warp) in enumerate(zip(frames, warps, strict=True)):
            if warp is None:
                out[i] = f[y0:y1]
                continue
            if not isinstance(warp, np.ndarray):
                src, maps, inside = _wide_rows(warp, f, y0, y1)
                out[i] = ref[y0:y1]
                if src is not None:
                    moved = cv2.remap(src.astype(np.float32, copy=False), *maps,
                                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    np.copyto(out[i], moved, where=inside[..., None])
                continue
            sw = _strip_warp(warp, y0)
            b0, b1 = _source_rows(sw, 0, rows, w, h)
            sw[1, 2] -= b0
            out[i] = cv2.warpAffine(f[b0:b1].astype(np.float32, copy=False), sw,
                                    (w, rows), flags=cv2.INTER_LINEAR
                                    | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        return out

    sky = _combine_rows(fetch, len(frames), tuple(ref.shape), method, kappa, strip_mb, workers,
                        device, half=_all_half(frames))
    if sky_mask is None:
        return {"sky": sky, "ground": sky, "composite": sky}
    ground = combine(frames, method, kappa, strip_mb=strip_mb, workers=workers, device=device)
    mm = m[..., None]
    comp = sky * mm
    comp += ground * (1 - mm)
    return {"sky": sky, "ground": ground, "composite": comp.astype(np.float32, copy=False)}


def register_stars(frames: list[np.ndarray], ref_index: int = 0) -> list[np.ndarray]:
    """Register frames on stars with astroalign (`lumora[astro]`), for large rotations."""
    import astroalign as aa

    ref = frames[ref_index]
    ref_l = ref.mean(axis=2)
    out = []
    for i, f in enumerate(frames):
        if i == ref_index:
            out.append(f)
            continue
        tf, _ = aa.find_transform(f.mean(axis=2), ref_l)
        out.append(np.dstack([aa.apply_transform(tf, f[..., c], ref_l)[0] for c in range(3)]))
    return out
