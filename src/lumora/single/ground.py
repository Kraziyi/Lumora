"""Take tracks, stains and debris off sand or snow (part of #123).

    out = clean_ground(img, area, amount, debris=0.0)

Trodden ground is hard to heal spot by spot: a track crosses the whole picture and there is
often no clean place of the same light beside it. Here the light on the ground is found
first, from the ground alone: what is clearly darker or lighter than its surroundings is
left out of the average, and so is every large dark thing with its shadow, so no pale rim
grows round it. Shapes between that light and the grain (tracks, stains, broken crust) are
taken away. Where the grain itself is rougher than clean ground at the same height (prints),
it is replaced by grain from another place in the same rows, limited to the usual strength,
so nothing is recognisably repeated.

Real ground is replaced by rebuilt ground: contests and documentary work often forbid it.

A large photo is cleaned on a copy of at most SIDE pixels and the change is carried over,
which keeps memory small and makes the export look like the preview.
"""

from __future__ import annotations

import cv2
import numpy as np

SIDE = 2600
LIGHT_SCALE = 0.03  # of the diagonal: the light on the ground is smoother than this
THING_SHARE = 0.0035  # of the frame: a solid dark shape larger than this is a thing, not a stain
THING_DEPTH = 0.2  # natural log below the ground's light
GRAIN_SCALE = 0.002  # of the diagonal: finer than this is grain and ripples, and stays
ROUGH = 1.25  # times the grain of clean ground
SHIFTS = (0.11, 0.17, 0.23, 0.31, 0.4, 0.5, 0.62, 0.75)  # of the width, both ways
STRIP = 800
GONE = 0.3  # natural log: a print or track is lighter than this, a thing or deep stain is not
GONE_LENGTH = 0.006  # of the diagonal: shorter is a grain, a twig or a flake
_W = np.array([0.2627, 0.678, 0.0593], np.float32)


def _blur(a: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), s)


def _log(a: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(a, 1e-5)).astype(np.float32)


def _disc(d: float) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(d)) | 1,) * 2)


def _mean(a: np.ndarray, use: np.ndarray, s: float) -> np.ndarray:
    n = np.maximum(_blur(use, s), 1e-4)
    return _blur(a * use, s) / n if a.ndim == 2 else _blur(a * use[..., None], s) / n[..., None]


def _surface(y: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Smooth fit of the ground's brightness that dark things do not pull down."""
    h, w = y.shape
    v, u = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    terms = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, u ** 4], -1)
    a, b = terms[use][::7], y[use][::7]
    good = np.ones(len(b), bool)
    c = np.zeros(terms.shape[-1], np.float32)
    for _ in range(8):
        if good.sum() < 50:
            break
        c = np.linalg.lstsq(a[good], b[good], rcond=None)[0]
        e = b - a @ c
        mid = np.median(e[good])
        sd = 1.4826 * np.median(np.abs(e[good] - mid))
        good = (e > -max(2 * sd, 0.05)) & (e < max(3 * sd, 0.1))
    return (terms @ c).astype(np.float32)


def _light(lg: np.ndarray, area: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(log light on the ground, 0..1 things standing on it), at full size of `lg`."""
    h, w = area.shape
    f = 4 if np.hypot(h, w) > 2200 else 2
    size = (max(1, w // f), max(1, h // f))
    small = cv2.resize(lg, size, interpolation=cv2.INTER_AREA)
    y = small @ _W
    d = float(np.hypot(*y.shape))
    s = LIGHT_SCALE * d
    ground = cv2.resize(area, size, interpolation=cv2.INTER_AREA) > 0.5
    if ground.sum() < 200:
        return np.zeros_like(lg), np.ones_like(area)
    solid = cv2.dilate((y - _surface(y, ground) < -0.18).astype(np.uint8), np.ones((3, 3)))
    base = ground.astype(np.float32) * (1 - solid)
    light, use = _mean(y, base, 1.5 * s), base
    for _ in range(3):
        e = y - light
        sd = 1.4826 * float(np.median(np.abs(e[base > 0]))) if base.any() else 0.0
        use = base * (e > -2 * sd) * (e < 2.5 * sd)
        light = _mean(y, use, s)
    dark = (y - light < -THING_DEPTH).astype(np.uint8)
    core = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3))),
                            cv2.MORPH_OPEN, _disc(0.0075 * d))
    thing = core.copy()
    for _ in range(int(0.03 * d)):  # out along thin parts: legs, poles, the shadow's tip
        thing = cv2.dilate(thing, np.ones((3, 3))) & dark | core
    _, label, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(thing, np.ones((5, 5))))
    large = stats[:, cv2.CC_STAT_AREA] > THING_SHARE * thing.size
    large[0] = False
    thing = cv2.dilate(thing & large[label].astype(np.uint8),
                       np.ones((max(3, int(0.002 * d)) | 1,) * 2))
    light3 = _mean(small, use * (1 - thing), s)
    return (cv2.resize(light3, (w, h), interpolation=cv2.INTER_CUBIC),
            cv2.resize(thing.astype(np.float32), (w, h)))


def _regrain(fine: np.ndarray, on: np.ndarray, diag: float) -> tuple[np.ndarray, np.ndarray]:
    """(grain with the rough places replaced, 0..1 where)."""
    h, w = on.shape
    s = max(6.0, 0.0025 * diag)  # fewer pixels would call chance variation rough
    ok = on > 0.95
    n = np.maximum(_blur(ok.astype(np.float32), s), 1e-3)
    rough = np.sqrt(_blur((fine @ _W) ** 2 * ok, s) / n)
    usual = np.array([np.percentile(r[k], 25) if k.sum() > 0.1 * w else np.nan
                      for r, k in zip(rough, ok, strict=True)])
    known = np.isfinite(usual)
    if not known.any():
        return fine, np.zeros_like(on)
    usual = np.interp(np.arange(h), np.flatnonzero(known), usual[known]).astype(np.float32)
    usual = np.maximum(_blur(usual[:, None], 0.01 * diag)[:, :1], 1e-5)
    bad = cv2.dilate((rough > ROUGH * usual).astype(np.uint8), np.ones((5, 5))) & ok
    bad = np.clip(1.6 * _blur(bad.astype(np.float32), 0.0015 * diag), 0, 1)
    good = ok & (rough < 1.2 * usual)
    need = bad > 0.02
    new = fine * np.minimum(1, usual / np.maximum(rough, 1e-5))[..., None]
    for step in (int(sign * q * w) for q in SHIFTS for sign in (1, -1)):
        if not need.any():
            break
        source = np.roll(good, step, 1)
        source[:, slice(None, step) if step > 0 else slice(step, None)] = False
        take = need & source
        new[take] = np.roll(fine, step, 1)[take]
        need &= ~take
    limit = 2.5 * usual[..., None]
    return limit * np.tanh(new / limit), bad


def _debris(lg: np.ndarray, zone: np.ndarray, things: np.ndarray, diag: float) -> np.ndarray:
    """Small dark bits lying about are filled from the ground round them."""
    y = _blur(lg @ _W, max(0.7, 0.0004 * diag))
    dent = cv2.morphologyEx(y, cv2.MORPH_CLOSE, _disc(0.0045 * diag)) - y
    # ripples dent the ground everywhere: only what is far darker than the dents round it
    usual = np.sqrt(_blur(np.minimum(dent, 0.1) ** 2, 0.02 * diag))
    free = things < 0.1
    bits = (dent > np.maximum(0.13, 3.2 * usual)) & (zone > 0) & free
    bits = cv2.dilate(bits.astype(np.uint8), _disc(0.0022 * diag)).astype(np.float32)
    use = (1 - bits) * free
    s = max(1.0, 0.004 * diag)
    known = _blur(use, s)
    a = np.clip(1.3 * _blur(bits, max(0.5, 0.0006 * diag)), 0, 1) * zone * (known > 0.02)
    grain = np.clip(lg - _blur(lg, max(0.8, 0.0009 * diag)), -0.02, 0.02)
    return lg + (_mean(lg, use, s) + grain - lg) * a[..., None]


def _clean(img: np.ndarray, area: np.ndarray, amount: float, debris: float) -> np.ndarray:
    diag = float(np.hypot(*area.shape))
    lg = _log(img)
    light, thing = _light(lg, area)
    on = np.clip(area * (1 - _blur(thing, max(0.5, 0.0012 * diag))), 0, 1)
    on = _blur(on * (1 - np.clip(2 * thing, 0, 1)), max(0.5, 0.0008 * diag))
    on = np.minimum(on * (1 - np.clip(thing, 0, 1)), area)
    out = lg
    if amount and (on > 0.95).any():
        # a dark thing must not darken the average beside it: its edge would turn pale
        near = np.clip(3 * thing, 0, 1)
        shape = _mean(lg, 1 - near, max(0.8, GRAIN_SCALE * diag))
        fine = lg - shape
        grain, bad = _regrain(fine, on, diag)
        rebuilt = light + fine + (grain - fine) * bad[..., None]
        out = lg + (rebuilt - lg) * (amount * on)[..., None]
    if debris:
        near = cv2.dilate(thing, np.ones((max(3, int(0.006 * diag)) | 1,) * 2))
        out = _debris(out, area * debris, near, diag)
    changed = (out != lg).any(-1, keepdims=True)
    return np.where(changed, np.exp(out), img).astype(np.float32)


def _carry(full: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Give a large photo the change made to its small copy, strip by strip."""
    height, width = full.shape[:2]
    h, w = before.shape[:2]
    k = width / w
    change = _log(after) - _log(before)
    size = _blur(cv2.dilate(np.abs(change @ _W), np.ones((3, 3))), 1.2)
    # where something was taken away its finest detail, unseen in the small copy, goes too
    gone = np.clip((size - 0.025) / 0.05, 0, 1).astype(np.float32)
    xs = ((np.arange(width, dtype=np.float32) + 0.5) / width * w - 0.5)[None]
    pad = int(np.ceil(max(48, 3 * k)))
    out = full.copy()
    for top in range(0, height, STRIP):
        a, b = max(0, top - pad), min(height, top + STRIP + pad)
        end = min(height, top + STRIP)
        ys = ((np.arange(a, b, dtype=np.float32) + 0.5) / height * h - 0.5)[:, None]
        maps = np.tile(xs, (b - a, 1)), np.tile(ys, (1, width))
        shift = cv2.remap(change, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if not shift.any():
            continue
        g = np.clip(cv2.remap(gone, *maps, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE), 0, 1)
        lg = _log(full[a:b])
        coarse = _blur(lg, max(0.5, 0.55 * k))
        fine = lg - coarse
        keep = 1 - g + 1e-3
        limit = np.clip(2.2 * _mean(np.abs(fine @ _W), keep, 60), 0.004, 0.08)[..., None]
        fine += (limit * np.tanh(fine / limit) - fine) * g[..., None]
        done = np.where((shift != 0).any(-1, keepdims=True), np.exp(coarse + shift + fine),
                        full[a:b])
        out[top:end] = done[top - a:end - a]
    return out


def removed(img: np.ndarray, area: np.ndarray, amount: float,
            debris: float = 0.0) -> list[tuple[float, float, float, float]]:
    """What stood out clearly and is gone after cleaning, largest first: boxes (x, y, w, h)
    in 0..1. Prints and tracks are softer than this; a deep stain, a board, a pole or a
    branch is not, and which of them it is takes a look at the picture."""
    if (not amount and not debris) or not (area > 0.5).any():
        return []
    f = min(1.0, SIDE / max(img.shape[:2]))
    size = tuple(max(1, round(n * f)) for n in img.shape[1::-1])
    small = cv2.resize(np.asarray(img, np.float32), size, interpolation=cv2.INTER_AREA)
    on = cv2.resize(np.asarray(area, np.float32), size, interpolation=cv2.INTER_AREA)
    after = _clean(small, np.clip(on, 0, 1), amount, debris)
    diag = float(np.hypot(*size))
    change = np.abs(_blur((_log(after) - _log(small)) @ _W, max(0.7, 0.0004 * diag)))
    # parts of one thing, such as the ends of a board, are one place
    join = _disc(GONE_LENGTH * diag)
    seen = (change > GONE).astype(np.uint8)
    _, label, stats, _ = cv2.connectedComponentsWithStats(seen)
    long = stats[:, 2:4].max(1) >= GONE_LENGTH * diag
    long[0] = False
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(long[label].astype(np.uint8), join))
    boxes = sorted(stats[1:].tolist(), key=lambda b: -b[4])
    return [(x / size[0], y / size[1], w / size[0], h / size[1]) for x, y, w, h, _ in boxes]


def clean_ground(img: np.ndarray, area: np.ndarray, amount: float,
                 debris: float = 0.0) -> np.ndarray:
    """Take tracks and stains (`amount`) and small dark bits (`debris`), both 0..1, off the
    ground inside `area` (H x W, 0..1) of linear `img`; returns `img` itself when nothing is
    asked for. Large dark things and their shadows stay; leave plants out of `area`."""
    if (not amount and not debris) or not (area > 0.5).any():
        return img
    img = np.asarray(img, np.float32)
    area = np.clip(np.asarray(area, np.float32), 0, 1)
    h, w = img.shape[:2]
    if max(h, w) <= SIDE:
        return _clean(img, area, amount, debris)
    f = SIDE / max(h, w)
    size = (max(1, round(w * f)), max(1, round(h * f)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    a = cv2.resize(area, size, interpolation=cv2.INTER_AREA)
    return _carry(img, small, _clean(small, a, amount, debris))
