"""The light of some frames, the detail of the whole burst.

A mean lowers noise only when every frame has the same light. In a night burst where
somebody walks around with a lamp, or clouds pass over the sun, no two frames do, and the
frame with the right light is as noisy as any single exposure.

What the frames do share is the scene: under any light, a small patch of it looks like a mix
of a few basic pictures (lit from the left, from the right, from above, not at all). For every
patch `borrow_detail` finds those few pictures from all frames together and asks how much of
each the chosen frames contain. Noise fits none of them and drops out; the patch keeps the
brightness, colour and shading of the chosen frames.

Limits, all measured rather than assumed:
- the camera must not have moved (`lumora.multi.frame_blend.align_to` first);
- what only the chosen frames show (a person, a lamp beam) cannot be learned from the others.
  Where the result disagrees with the chosen frames by more than noise, those frames are used
  as they are (`own_pct`). A faint or slow mover can stay below that test: take such an area
  whole from one frame (`lumora.multi.frame_blend.paste_area`);
- stuck pixels sit at the same place in every frame and would pass for detail, so they are
  found and repaired first.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

PATCH = 40
STEP = 20
MIN_FRAMES = 3
RING = np.pad(np.zeros((3, 3), np.uint8), 1, constant_values=1)  # border of 5 x 5
CLIPPED = 0.9  # linear; a frame with a blown patch says nothing about its detail
SAMPLES = 160  # patches the noise is learned from
MAX_EDGE = 10.0  # white noise measures 2 to 3, blotchy high-ISO noise about 4
MARGIN = 1.1  # over the largest shared picture that chance makes
OWN = 6.0  # noise widths of disagreement before the chosen frames are used directly
BATCH = 24  # patches solved together


def _rough_noise(p: np.ndarray) -> np.ndarray:
    """Starting guess of the noise of B x K x T x T x 3 patches, B x K x 3: finest detail."""
    d = p[..., :-1, :-1, :] - p[..., 1:, :-1, :] - p[..., :-1, 1:, :] + p[..., 1:, 1:, :]
    return np.maximum(np.median(np.abs(d), axis=(2, 3)) * 0.741, 1e-6)


def learn_noise(patches: np.ndarray) -> tuple[np.ndarray, float]:
    """The burst's own noise, from B x K x T x T x 3 sample patches.

    Demosaicing makes noise blotchy and links the colours, so no textbook formula fits. What
    is left of a patch after its main pictures are taken out is noise as this camera makes
    it; scrambled (every frame shifted on its own), it also shows how much pure chance can
    look like a shared picture.

    Returns (K x 3 x 2 gain and floor: variance = gain * brightness + floor, and the largest
    eigenvalue of scrambled noise relative to `_floor`)."""
    b, k, t = patches.shape[:3]
    mean = patches.mean((2, 3))  # B K 3
    rough = _rough_noise(patches)
    x = ((patches - mean[:, :, None, None]) / rough[:, :, None, None]).transpose(0, 1, 4, 2, 3)
    x = x.reshape(b, 3 * k, t * t).astype(np.float32)
    val, vec = np.linalg.eigh((x @ x.transpose(0, 2, 1)).astype(np.float64) / t ** 2)
    top = vec[:, :, -max(1, min(8, 3 * k // 5)):].astype(np.float32)  # the main pictures
    rest = (x - top @ (top.transpose(0, 2, 1) @ x)).reshape(b, k, 3, t, t)
    rest *= rough[..., None, None]
    var = rest.var((3, 4)) / (1 - top.shape[2] / (3 * k))
    model = np.empty((k, 3, 2))
    for i in range(k):
        for c in range(3):
            groups = np.array_split(np.argsort(mean[:, i, c]), max(1, min(10, b // 8)))
            model[i, c] = _line(
                np.array([max(float(np.median(mean[g, i, c])), 0) for g in groups]),
                np.array([float(np.median(var[g, i, c])) for g in groups]))
    sd = _width(model, mean)
    rng = np.random.default_rng(0)
    chance = np.empty((b, k, 3, t, t), np.float32)
    for j in range(b):
        for i in range(k):
            chance[j, i] = np.roll(rest[j, i], rng.integers(0, t, 2), axis=(1, 2))
    chance = (chance / sd[..., None, None]).reshape(b, 3 * k, t * t).astype(np.float32)
    val = np.linalg.eigvalsh((chance @ chance.transpose(0, 2, 1)).astype(np.float64) / t ** 2)
    edge = float(np.percentile(val[:, -1] / _floor(val), 90))
    return model, min(edge, MAX_EDGE)  # without noise the ratio means nothing


def _width(noise: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Noise (standard deviation) at brightness `mean`; never below what a half float keeps."""
    m = np.maximum(mean, 0)
    return np.sqrt(noise[..., 0] * m + noise[..., 1] + (3e-4 * m) ** 2)


def _floor(val: np.ndarray) -> np.ndarray:
    """Size of the noise in ascending eigenvalues (B x 3K): the pictures sit at the top end,
    the lower half is noise."""
    return np.maximum(np.median(val[:, :max(1, val.shape[1] // 2)], axis=1), 1e-9)


def _line(m: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """gain, floor >= 0 of v = gain * m + floor, relative errors weighted equally."""
    w = 1 / np.maximum(v, 1e-12)
    a = np.stack([m, np.ones_like(m)], 1) * w[:, None]
    gain, floor = np.linalg.lstsq(a, v * w, rcond=None)[0]
    if gain < 0:
        gain, floor = 0.0, float(np.median(v))
    elif floor < 0:
        gain, floor = float(np.median(v / np.maximum(m, 1e-9))), 0.0
    return float(gain), max(float(floor), 1e-12)


def find_stuck_pixels(frames: Sequence[np.ndarray]) -> np.ndarray:
    """H x W bool: dots of a single colour at the same place in the whole burst."""
    acc, total = None, 0.0
    for f in frames:
        f = np.asarray(f, np.float32)
        w = 1 / max(float(f[::4, ::4].mean()), 1e-5) ** 0.5  # dark frames show them best
        acc = f * w if acc is None else acc + f * w
        total += w
    return _spikes(acc / total)[0].any(2)


def _spikes(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """H x W x 3 bool: dots of one colour among neighbours of another; and the image without
    them (the neighbours' colour at the pixel's own brightness)."""
    grey = np.maximum(m.mean(2), 1e-5)
    bad = np.zeros(m.shape, bool)
    calm = m.copy()
    for c in range(3):
        rest = (m.sum(2) - m[..., c]) / 2
        tint = ((m[..., c] - rest) / grey).astype(np.float32)
        usual = cv2.medianBlur(tint, 5)
        d = np.abs(tint - usual)
        spread = 1.25 * cv2.blur(np.minimum(d, 0.3), (41, 41))
        # a dot differs from everything around it, the corner of a coloured thing does not
        over = tint - cv2.dilate(tint, RING)
        under = cv2.erode(tint, RING) - tint
        bad[..., c] = (d > np.maximum(6 * spread, 0.05)) & (np.maximum(over, under) > d / 2)
        q = bad[..., c]
        calm[..., c][q] = np.maximum(rest + usual * grey, 0)[q]
    return bad, calm


def _repair(block: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> None:
    """Median of the 5 x 5 neighbourhood at (ys, xs) of every frame, in place."""
    h, w = block.shape[1:3]
    dy, dx = (g.ravel() for g in np.mgrid[-2:3, -2:3])
    yy = np.clip(ys[:, None] + dy, 0, h - 1)
    xx = np.clip(xs[:, None] + dx, 0, w - 1)
    for f in block:
        f[ys, xs] = np.median(f[yy, xx], axis=1)


def _cut(block: np.ndarray, xs: np.ndarray, t: int) -> np.ndarray:
    """Patches of a K x T x W x 3 strip, one per x: B x K x T x T x 3."""
    return np.stack([block[:, :, x:x + t] for x in xs])


def _solve(p: np.ndarray, light: np.ndarray, noise: np.ndarray, edge: float
           ) -> tuple[np.ndarray, np.ndarray]:
    """p: B patches x K frames x N pixels x 3. Returns the B x N x 3 patches in the light of
    frames `light`, and how much of their noise is left (B, as a share of the variance)."""
    b, k, n, _ = p.shape
    mean = p.mean(2)  # B K 3
    sd = _width(noise, mean)
    x = (p - mean[:, :, None]) / sd[:, :, None]
    x = x.transpose(0, 1, 3, 2).reshape(b, 3 * k, n).astype(np.float32)
    val, vec = np.linalg.eigh((x @ x.transpose(0, 2, 1)).astype(np.float64) / n)
    keep = val > (_floor(val) * edge)[:, None]
    keep[:, -1] = True
    level = np.where(keep, 0, val).sum(1) / np.maximum((~keep).sum(1), 1)  # mean noise, B
    weight = np.where(keep, np.maximum(1 - level[:, None] / np.maximum(val, 1e-12), 0), 0)
    # the chosen frames' share of every basic picture, averaged over those frames
    out = np.empty((b, n, 3), np.float32)
    left = np.zeros(b)
    own = np.zeros(b)
    for c in range(3):
        rows = 3 * light + c
        a = (vec[:, rows] * sd[:, light, c][..., None]).mean(1) * weight  # B x 3K
        mix = np.einsum("bi,bji->bj", a, vec)  # weights of the frames in the result
        out[..., c] = np.einsum("bj,bjn->bn", mix.astype(np.float32), x) \
            + mean[:, light, c].mean(1)[:, None].astype(np.float32)
        left += (mix ** 2).sum(1)
        own += (sd[:, light, c] ** 2).sum(1) / len(light) ** 2
    return out, left / own


def borrow_detail(frames: Sequence[np.ndarray], light: Sequence[int], *,
                  rows: int | None = None, workers: int | None = None
                  ) -> tuple[np.ndarray, dict[str, Any]]:
    """A picture in the light of frames `light` (the mean of several) with the noise lowered
    by every frame of the burst. Linear H x W x 3 frames of one view, aligned.

    Returns (image, info): info.noise_lowered = how many times less grain than the chosen
    frames alone, own_pct = share of the picture taken from the chosen frames directly because
    the others do not show the same thing there, stuck_pixels = repaired dots.
    rows: picture rows per job (memory: about frames x rows x width x 12 bytes per worker).
    """
    k = len(frames)
    if k < MIN_FRAMES:
        raise ValueError(f"borrowing detail needs at least {MIN_FRAMES} frames")
    chosen = np.array(sorted(set(light)), int)
    if not len(chosen) or chosen[0] < 0 or chosen[-1] >= k:
        raise ValueError(f"light needs frame indices 0..{k - 1}")
    h, w = frames[0].shape[:2]
    if any(f.shape != frames[0].shape for f in frames):
        raise ValueError("the frames differ in size")
    t = min(PATCH, h, w)
    step = min(STEP, max(1, t // 2))
    tops = sorted({*range(0, h - t, step), h - t})
    lefts = np.array(sorted({*range(0, w - t, step), w - t}))
    workers = workers or min(8, os.cpu_count() or 1)
    per_job = max(1, ((rows or 200) - t) // step + 1)
    jobs = [tops[i:i + per_job] for i in range(0, len(tops), per_job)]

    with ThreadPoolExecutor(workers) as pool:
        stuck = find_stuck_pixels(frames)
        ys, xs = np.nonzero(stuck)
        ramp = np.hanning(t + 2)[1:-1]
        win = (ramp[:, None] * ramp + 1e-3).astype(np.float32)

        def fetch(y0: int, y1: int, which: Sequence[int] | None = None) -> np.ndarray:
            a, b = max(0, y0 - 2), min(h, y1 + 2)
            block = np.stack([np.asarray(frames[i][a:b], np.float32)
                              for i in (range(k) if which is None else which)])
            q = (ys >= a) & (ys < b)
            if q.any():
                _repair(block, ys[q] - a, xs[q])
            return block[:, y0 - a:y1 - a]

        side = max(1, round((SAMPLES * h / w) ** 0.5))
        sy = np.unique(np.linspace(0, h - t, side).astype(int))
        sx = np.unique(np.linspace(0, w - t, max(1, round(SAMPLES / side))).astype(int))
        sample = np.concatenate(list(pool.map(
            lambda y: _cut(fetch(y, y + t), sx, t), sy)))
        clear = (sample > CLIPPED).mean((1, 2, 3, 4)) < 0.01
        noise, edge = learn_noise(sample[clear] if clear.any() else sample)
        edge *= MARGIN

        def job(part: list[int]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, list[float]]:
            y0, y1 = part[0], part[-1] + t
            block = fetch(y0, y1)
            total = np.zeros((y1 - y0, w, 3), np.float32)
            weight = np.zeros((y1 - y0, w), np.float32)
            left: list[float] = []
            for top in part:
                strip = block[:, top - y0:top - y0 + t]
                for i in range(0, len(lefts), BATCH):
                    xx = lefts[i:i + BATCH]
                    p = _cut(strip, xx, t).reshape(len(xx), k, -1, 3)
                    use = (p > CLIPPED).mean((2, 3)) < 0.01
                    use[:, chosen] = True
                    for pattern in np.unique(use, axis=0):
                        of = np.flatnonzero((use == pattern).all(1))
                        idx = np.flatnonzero(pattern)
                        z, r = _solve(p[of][:, idx], np.searchsorted(idx, chosen), noise[idx],
                                      edge)
                        left.extend(r)
                        for j, patch in zip(of, z, strict=True):
                            x = xx[j]
                            total[top - y0:top - y0 + t, x:x + t] += \
                                patch.reshape(t, t, 3) * win[..., None]
                            weight[top - y0:top - y0 + t, x:x + t] += win
            return y0, total, weight, fetch(y0, y1, chosen).mean(0), left

        out = np.zeros((h, w, 3), np.float32)
        weight = np.zeros((h, w), np.float32)
        ref = np.empty((h, w, 3), np.float32)
        left: list[float] = []
        for y0, part, wgt, own, r in pool.map(job, jobs):
            out[y0:y0 + len(part)] += part
            weight[y0:y0 + len(part)] += wgt
            ref[y0:y0 + len(part)] = own
            left.extend(r)
    out /= weight[..., None]
    out = _spikes(np.maximum(out, 0))[1]  # stuck pixels too faint to show before
    share = _only_there(out, ref, noise[chosen].mean(0) / len(chosen))
    out += (ref - out) * share[..., None]
    np.maximum(out, 0, out=out)
    return out, {"noise_lowered": round(float(np.clip(np.median(left), 1e-6, 1)) ** -0.5, 1),
                 "own_pct": round(100 * float((share > 0.5).mean()), 2),
                 "stuck_pixels": int(stuck.sum())}


def _only_there(out: np.ndarray, ref: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """0..1: where the chosen frames show something that the burst does not explain."""
    sd = _width(noise.astype(np.float32), out)
    z = ((ref - out) / sd).mean(2)
    hit = np.zeros(z.shape, np.uint8)
    for sigma in (2.5, 6.0):
        s = np.abs(cv2.GaussianBlur(z, (0, 0), sigma))
        # half of a normal distribution lies within 0.674 widths; never below what
        # independent noise would give
        width = max(float(np.median(s[::2, ::2])) / 0.674, 0.3 / (2 * sigma))
        hit |= (s > OWN * width).astype(np.uint8)
    hit = cv2.morphologyEx(hit, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(cv2.dilate(hit, np.ones((9, 9), np.uint8)).astype(np.float32),
                            (0, 0), 2.0)
