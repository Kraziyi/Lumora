"""The camera's own look as the starting point of a RAW (real-photo test, 2026-12-21).

A RAW rendered neutrally is flat and grey next to what the photographer saw on the camera and
what a RAW editor's profile shows. The camera's JPEG is inside the file, so its rendering can
be measured: `fit_camera_look` finds the tone curve (brightness and contrast in one) and the
colour matrix that take the neutral picture to it. They become `EditParams.base`, all other
settings stay at 0, and an edit only has to add what the photo needs. The exposure the
photographer chose is kept: dusk stays dusk.

The curve is fitted on the distribution of lightness, not pixel by pixel, because the
camera also corrects the lens and may trim the edges. A fit that does not look like the
JPEG (another crop, a picture style with local tone mapping, black and white) is refused.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from lumora.core.color import luminance, rgb_to_lab, srgb_to_work
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.core.params import BaseParams
from lumora.single.base import GENERAL_CURVE, HUES, apply_base, colour_terms, hue_strength

SIDE = 512
GRID = (0.03, 0.06, 0.1, 0.15, 0.2, 0.28, 0.36, 0.45, 0.55, 0.65, 0.75, 0.85, 0.93)
MIN_LIKE = 0.8  # correlation of the coarse picture with the camera's
MAX_OFF = 0.08  # mean difference of the coarse lightness
RIDGE = 0.01  # how much evidence it takes to change colours
MAX_MIX = 0.35
# Price of moving colours. Bolder steps are taken while colours in general move by no more than
# SHIFT_REACH (encoded, root mean square). From 0.4 on, colour noise in the shadows of real
# dusks grew; below 0.2, their pink stayed pale (35 landscapes, 2026-12-22).
SHIFT_CARE = (0.001, 0.0003, 0.0001, 0.00003)
SHIFT_REACH = 0.3
SEEN_SHARE = 0.001  # of the patches makes a colour one the fit has seen
MIXES = (0.0, 0.35, 0.7, 1.0)  # of the curve acting channel by channel
GENERAL_MIX = 0.7
# BaseParams.calm. Chosen at full size on a noisy dusk photo: at 0.06 the surf has the fine
# colour of the camera's JPEG; above it the real pink light in it goes with the noise.
CALMS = (0.0, 0.03, 0.06)
GRAIN = 1.15  # of the camera's fine colour is as calm as the camera


def _fit_size(img: np.ndarray, side: int = SIDE) -> np.ndarray:
    s = side / max(img.shape[:2])
    if s >= 1:
        return np.asarray(img, np.float32)
    return cv2.resize(np.asarray(img, np.float32), None, fx=s, fy=s,
                      interpolation=cv2.INTER_AREA)


def _same_frame(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both cut around the centre to the aspect ratio they share."""
    ra, rb = a.shape[1] / a.shape[0], b.shape[1] / b.shape[0]

    def cut(img: np.ndarray, ratio: float) -> np.ndarray:
        h, w = img.shape[:2]
        nw, nh = min(w, round(h * ratio)), min(h, round(w / ratio))
        y, x = (h - nh) // 2, (w - nw) // 2
        return img[y:y + nh, x:x + nw]

    return (cut(a, rb), b) if ra > rb else (a, cut(b, ra)) if rb > ra * 1.002 else (a, b)


def _light(img: np.ndarray) -> np.ndarray:
    return linear_to_srgb(np.clip(luminance(img), 0, 1)).astype(np.float32)


def _coarse(x: np.ndarray) -> np.ndarray:
    return cv2.resize(x, (24, 24), interpolation=cv2.INTER_AREA)


def _curve(src: np.ndarray, dst: np.ndarray) -> list[tuple[float, float]]:
    """Monotone (in, out) points taking the distribution of `src` to that of `dst`."""
    q = np.linspace(0.2, 99.8, 400)
    xs, ys = np.percentile(src, q), np.percentile(dst, q)
    lo, hi = float(xs[0]), float(xs[-1])
    pts = []
    for x in GRID:
        if lo + 0.005 < x < hi - 0.005:
            pts.append((x, float(np.interp(x, xs, ys))))
    ends = [(lo, float(ys[0])), (hi, float(ys[-1]))]
    pts = sorted(pts + [e for e in ends if 0.004 < e[0] < 0.985])
    out = [(0.0, 0.0)]
    for x, y in pts:
        if x - out[-1][0] >= 0.012:
            out.append((round(x, 4), round(float(np.clip(max(y, out[-1][1]), 0, 1)), 4)))
    return [*out, (1.0, 1.0)]


def _tiny(img: np.ndarray, side: int = 48) -> np.ndarray:
    """Small enough that the camera's lens correction does not matter."""
    return cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA).reshape(-1, 3)


def _colors(a: np.ndarray, cam: np.ndarray, base: BaseParams) -> list[tuple[float, ...]]:
    """Matrix (greys unchanged) from the RAW's colours to the camera's, before the curve."""
    xs, ys = np.array(base.curve).T
    ys = np.maximum.accumulate(ys + np.arange(len(ys)) * 1e-6)
    src, dst = _tiny(a), _tiny(cam)
    # where the camera's colours come from: its picture taken back through the curve
    enc = linear_to_srgb(np.clip(dst, 0, 1))
    back = srgb_to_linear(np.interp(enc, ys, xs).astype(np.float32))
    use = (enc.max(axis=1) < 0.95) & (enc.max(axis=1) > 0.08)
    if use.sum() < 100:
        return []
    src, back = src[use], back[use]
    weight = 1 / np.maximum(src.max(axis=1), 0.01)[:, None]  # by ratio, not brightness
    m = np.eye(3)
    for c in range(3):
        o1, o2 = (i for i in range(3) if i != c)
        d = np.stack([src[:, o1] - src[:, c], src[:, o2] - src[:, c]], axis=1) * weight
        t = ((back - src)[:, c:c + 1] * weight)
        ridge = RIDGE * len(src) * np.eye(2)
        k = np.clip(np.linalg.solve(d.T @ d + ridge, d.T @ t)[:, 0], -MAX_MIX, MAX_MIX)
        m[c, o1], m[c, o2], m[c, c] = k[0], k[1], 1 - k.sum()
    return [tuple(round(float(v), 4) for v in row) for row in m]


def _patches(img: np.ndarray, side: int = 96) -> np.ndarray:
    """N x 3 small averages, soft enough that the camera's lens correction hardly matters."""
    soft = cv2.GaussianBlur(np.clip(img, 0, 1), (0, 0), max(img.shape[:2]) / 250)
    return cv2.resize(soft, (side, side), interpolation=cv2.INTER_AREA).reshape(-1, 3)


def _attention(cam: np.ndarray) -> np.ndarray:
    """Weight per patch: half the same for all, half by how far its colour is from the rest.
    A narrow pink band on the horizon counts for more than its area."""
    ab = rgb_to_lab(cam[None])[0, :, 1:]
    away = np.hypot(*(ab - np.median(ab, axis=0)).T)
    w = 0.5 + 0.5 * away / max(float(away.mean()), 1e-3)
    return w / w.sum()


def _color_error(img: np.ndarray, cam: np.ndarray) -> float:
    a, b = _patches(img), _patches(cam)
    off = np.hypot(*(rgb_to_lab(a[None])[0] - rgb_to_lab(b[None])[0])[:, 1:].T)
    return float((off * _attention(b)).sum())


@lru_cache(maxsize=1)
def _any_colour() -> np.ndarray:
    """9 x 9: how much `colour_terms` weights move colours in general, squared."""
    v = np.linspace(0.02, 0.95, 12, dtype=np.float32)
    f = colour_terms(np.stack(np.meshgrid(v, v, v, indexing="ij"), -1).reshape(-1, 3))
    return (f.T.astype(np.float64) @ f) / len(f)


def _shift(img: np.ndarray, cam: np.ndarray) -> list[tuple[float, ...]]:
    """Weights of `colour_terms` that take the colours of `img` to the camera's. One matrix
    cannot: a camera turns the glow of one sunset yellow and that of another one pink.

    What the fit pays for is how far it moves colours in general, not the size of its
    weights: that kept strange colours calm too, but left the pink snow of a pale evening
    half way, as all terms are small in pale pictures. It moves them as far as SHIFT_REACH
    allows: how much care that takes differs from photo to photo."""
    a, b = _patches(img), _patches(cam)
    w = _attention(b) * len(b)
    s, t = np.sqrt(a), np.sqrt(b)
    f = colour_terms(s).astype(np.float64)
    fw = f * w[:, None]
    general, k = _any_colour(), None
    for care in SHIFT_CARE:
        bolder = np.linalg.solve(fw.T @ f + care * len(f) * general, fw.T @ (t - s))
        if k is not None and np.trace(bolder.T @ general @ bolder) / 3 > SHIFT_REACH ** 2:
            break
        k = bolder
    return [tuple(round(float(v), 4) for v in row) for row in k]


def _seen(img: np.ndarray) -> list[float]:
    """The strongest colour of the patches in each hue direction (BaseParams.shift_seen)."""
    strength, hue = hue_strength(np.sqrt(_patches(img)))
    k = np.round(hue).astype(int) % HUES
    few = max(1, int(SEEN_SHARE * len(hue)))  # fewer patches than that prove nothing
    out = []
    for i in range(HUES):
        s = np.sort(strength[k == i])[::-1]
        out.append(round(float(s[few]), 3) if len(s) > few else 0.0)
    return out


def _tone(a: np.ndarray, want: np.ndarray, color: list, mix: float = 0.0) -> BaseParams:
    src = _light(a)
    curve = _curve(src, want)
    q = np.linspace(0.2, 99.8, 400)
    # the curve acts on the largest and smallest channel: correct for coloured pictures
    for _ in range(2):
        got = _light(apply_base(a, BaseParams(profile="camera", curve=curve, color=color,
                                               per_channel=mix)))
        curve = _curve(src, np.interp(_curve_y(curve, src), np.percentile(got, q),
                                      np.percentile(want, q)))
    return BaseParams(profile="camera", curve=curve, color=color, per_channel=mix)


def fit_camera_look(img: np.ndarray, camera: np.ndarray) -> tuple[BaseParams | None, dict]:
    """(base look, info) that takes the neutral linear picture `img` to `camera` (sRGB
    display values, upright). None with the reason in info["note"] when they do not match."""
    a, cam = _same_frame(_fit_size(img), _fit_size(camera))
    cam = srgb_to_work(srgb_to_linear(np.clip(cam, 0, 1)).astype(np.float32))
    cam = cv2.resize(cam, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    a = np.maximum(a, 0)
    want = _light(cam)
    if float(want.std()) < 0.01 or float(_light(a).std()) < 0.002:
        return None, {"note": "no contrast to fit"}
    base, error = BaseParams(), np.inf
    for mix in MIXES:
        plain = _tone(a, want, [], mix)
        tries = [plain]
        if color := _colors(a, cam, plain):
            tries.append(_tone(a, want, color, mix))
        for tried in tries:
            now = _color_error(apply_base(a, tried), cam)
            if now < 0.95 * error:  # only for a visible gain: simpler looks come first
                base, error = tried, now
    out = apply_base(a, base)
    if shift := _shift(out, cam):
        better = base.model_copy(update={"shift": shift, "shift_seen": _seen(out)})
        now = _color_error(apply_base(a, better), cam)
        if now < 0.95 * error:
            base, error = better, now
    calm, before, after = _calm(a, cam, base)
    base = base.model_copy(update={"calm": calm})
    got = _coarse(_light(apply_base(a, base)))
    ref = _coarse(want)
    like = float(np.corrcoef(got.ravel(), ref.ravel())[0, 1])
    off = float(np.abs(got - ref).mean())
    info: dict[str, Any] = {"match": round(like, 3), "off": round(off, 3),
                            "color_off": round(error, 2),
                            "grain": [round(before, 2), round(after, 2)]}
    if not np.isfinite(like) or like < MIN_LIKE or off > MAX_OFF:
        return None, {**info, "note": "the camera's JPEG does not look like the RAW"}
    return base, info


def _fine_colour(img: np.ndarray) -> float:
    """How much colour differs from its close surroundings, a* and b* together."""
    ab = rgb_to_lab(img)[..., 1:]
    return float(np.sqrt(((ab - cv2.GaussianBlur(ab, (0, 0), 2)) ** 2).mean()))


def _calm(a: np.ndarray, cam: np.ndarray, base: BaseParams) -> tuple[float, float, float]:
    """(BaseParams.calm, fine colour of the start without and with it). The look is as steep
    as the camera's colours need, so it makes grain and glitter stronger as well; a camera
    smooths colour first. As little of it as makes the start as calm as the camera's JPEG."""
    want = GRAIN * _fine_colour(cam)
    got = [_fine_colour(apply_base(a, base))]
    if got[0] <= want:
        return 0.0, got[0], got[0]
    for calm in CALMS[1:]:
        got.append(_fine_colour(apply_base(a, base.model_copy(update={"calm": calm}))))
        if got[-1] <= want:
            break
    # what the last steps hardly change is not grain
    i = next(i for i, g in enumerate(got) if g <= max(want, 1.03 * got[-1]))
    return CALMS[i], got[0], got[i]


def _curve_y(curve: list[tuple[float, float]], x: np.ndarray) -> np.ndarray:
    xs, ys = zip(*curve, strict=True)
    return np.interp(x, xs, ys)


def start_look(img: np.ndarray, camera: np.ndarray | None) -> tuple[BaseParams, dict]:
    """The base look a RAW starts from, and how it was found."""
    if camera is not None:
        base, info = fit_camera_look(img, camera)
        if base is not None:
            return base, {"decided_by": "camera", **info}
    else:
        info = {"note": "the file has no camera JPEG"}
    return BaseParams(profile="camera", per_channel=GENERAL_MIX), {"decided_by": "general", **info}


__all__ = ["GENERAL_CURVE", "fit_camera_look", "start_look"]
