"""Technical measurements of one photo for culling (issues #50, #6, #139, #183).

Everything is deterministic and measured on a copy of at most MEASURE_SIDE pixels:

- `focus`: how sharp the *sharpest part* of the photo is (share of fine detail in the
  best textured tiles, noise removed), so a portrait or a bird on a blurred background is
  not punished for its background. A blurred frame of the same scene always scores lower.
- `motion`: direction and strength of a one-directional blur.
- `exposure`: clipped, crushed, median; with a face, how far the skin is from a normal
  portrait exposure, so a backlit portrait is judged on the face, not on the sky.
- `faces`: per face sharpness, eyes open (0..1) and smile (mouth width / eye distance).
- `bird` (when one is found): sharpness of its eye, head and body, see lumora.cull.bird.
- `astro` (night exposures): star count, FWHM, elongation and stars per tile (clouds are
  found by comparing the tiles across the frames of a group).

`score` turns them into 0..1 for ranking and for the rule fallback. Aesthetics are a
model's job (lumora.ai.cull).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import Frame, linear_to_srgb

MEASURE_SIDE = 1600
TILES = 12
SKIN_TARGET = 0.22  # linear luminance of well exposed skin (about zone 5.5-6)
EYE_CONTRAST = 0.2  # an eye this much darker than the skin can be judged
BLURRED = 0.35  # focus_score of a photo blurred by 4 px or more
EYE_OPEN = 0.5  # at or above: the eyes count as open


# ---- sharpness -----------------------------------------------------------------------------

def _tiles(a: np.ndarray, n: int = TILES) -> np.ndarray:
    """Mean of `a` over an n x n grid (area averaging)."""
    h, w = a.shape
    return cv2.resize(a, (min(n, w), min(n, h)), interpolation=cv2.INTER_AREA)


def focus_map(y: np.ndarray, tiles: int = TILES) -> tuple[np.ndarray, np.ndarray]:
    """(sharpness, texture) per tile of display luminance `y`: the finest detail relative to
    slightly coarser detail, noise removed, and how strong the texture under it is. The
    ratio hardly depends on the scene: crisp photos measure 1.0-1.5, a Gaussian blur of
    1 px about 0.8, 2 px about 0.5, 4 px and more about 0.34."""
    y = y.astype(np.float32)
    g1 = cv2.GaussianBlur(y, (0, 0), 0.8)
    g2 = cv2.GaussianBlur(g1, (0, 0), 1.6)
    g4 = cv2.GaussianBlur(g2, (0, 0), 3.2)
    fine = _tiles((g1 - g2) ** 2, tiles)
    coarse = _tiles((g2 - g4) ** 2, tiles)
    var = _noise_variance(np.abs(y - g1), y, fine.shape)
    fine = np.maximum(fine - 0.067 * var, 0)  # gains of unit white noise in each band
    coarse = np.maximum(coarse - 0.0116 * var, 0)
    ratio = np.sqrt(fine / np.maximum(coarse, 1e-7))
    texture = np.maximum(np.sqrt(coarse) - 0.35 * np.sqrt(var), 0)  # well above the noise
    return np.clip(ratio, 0, 1.5), texture


def _noise_variance(resid: np.ndarray, y: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Noise variance per tile of `shape`, from the flattest tiles of similar brightness
    (display noise depends on brightness; texture only ever adds)."""
    r, b = _tiles(resid, 24).ravel(), _tiles(y, 24).ravel()
    floor = float(np.percentile(r, 8))
    mean = cv2.resize(y, shape[::-1], interpolation=cv2.INTER_AREA)
    out = np.empty(shape, np.float32)
    for i, v in np.ndenumerate(mean):
        near = r[np.abs(b - v) < 0.08]
        out[i] = min(float(np.percentile(near, 8)), 2.5 * floor) if near.size >= 24 else floor
    return (out / 0.618) ** 2  # mean absolute high-pass residual of unit white noise


def focus_score(y: np.ndarray, weight: np.ndarray | None = None) -> float | None:
    """Sharpness of the sharpest well textured part of `y` (see focus_map), None without
    any texture to judge (fog, a plain sky). `weight` (H x W, 0..1) limits it to an area
    such as a face or a bird."""
    sharp, tex = focus_map(y)
    w = np.maximum(tex - 0.004, 0)
    if weight is not None:
        w = w * (_tiles(weight.astype(np.float32)) > 0.25)
    if w.sum() <= 0:
        return None
    order = np.argsort(sharp.ravel())[::-1]
    s, ww = sharp.ravel()[order], np.minimum(w.ravel()[order], 0.05)
    c = np.cumsum(ww)
    # mean of the sharpest tiles holding a sixth of the texture
    k = max(1, int(np.searchsorted(c, c[-1] / 6.0)) + 1)
    return float(np.average(s[:k], weights=ww[:k]))


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 3)


def quality(sharp: float | None) -> float:
    """A focus_score as 0..1: 0 = blurred by 4 px or more, 1 = crisp at this size; 0.4 when
    there was nothing to judge."""
    return 0.4 if sharp is None else float(np.clip((sharp - BLURRED) / 0.85, 0, 1))


def motion_blur(y: np.ndarray, weight: np.ndarray | None = None) -> dict[str, float]:
    """One-directional blur from the gradient structure tensor: {'deg' (0..180, direction of
    the movement, counter-clockwise from the image's x axis), 'strength' 0..1}. Along the
    movement fine gradients vanish, across it they stay."""
    y = y.astype(np.float32)
    d = y - cv2.GaussianBlur(y, (0, 0), 2.0)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    w = np.ones_like(y) if weight is None else weight.astype(np.float32)
    jxx, jyy, jxy = (float((w * a).sum()) for a in (gx * gx, gy * gy, gx * gy))
    tr = jxx + jyy
    if tr <= 1e-9:
        return {"deg": 0.0, "strength": 0.0}
    disc = float(np.hypot(jxx - jyy, 2 * jxy))
    # eigenvector of the *smaller* eigenvalue = direction with the least change
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    return {"deg": round(float(np.degrees(-theta)) % 180.0, 1),
            "strength": round(disc / tr, 3)}


# ---- faces ---------------------------------------------------------------------------------

def eyes_open(y: np.ndarray, face) -> list[float]:
    """How open each eye of `face` (lumora.masks.portrait.Face) is, 0 closed .. 1 open.

    `y` is display luminance. An open eye shows a dark iris about a tenth of the eye
    distance high; closed lids leave skin with at most a thin lash line. Flare and backlight
    lift the iris towards the skin, so dark means nearer to the darkest part of the eye than
    to the skin, as long as the eye stands out at all."""
    from lumora.masks.portrait import _frame

    h, w = y.shape
    f = _frame(face.landmarks, w, h)
    out = []
    n = 48
    lx, ly = np.meshgrid(np.linspace(-0.24, 0.24, n), np.linspace(-0.2, 0.2, n))
    for side in (-0.5, 0.5):
        px = f.cx + f.iod * ((lx + side) * f.ux - ly * f.uy)
        py = f.cy + f.iod * ((lx + side) * f.uy + ly * f.ux)
        patch = cv2.remap(y.astype(np.float32), px.astype(np.float32), py.astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        skin = float(np.percentile(patch, 70))
        deep = float(np.percentile(patch, 2))
        limit = 0.55 * skin
        if deep < (1 - EYE_CONTRAST) * skin:
            limit = max(limit, 0.5 * (skin + deep))
        dark = patch < limit
        # tallest dark run over the columns, lashes across the whole eye do not add height
        run = np.zeros(n, int)
        best = np.zeros(n, int)
        for row in dark:
            run = np.where(row, run + 1, 0)
            best = np.maximum(best, run)
        tall = float(np.sort(best)[-6:].mean()) / n * 0.4  # in eye distances
        out.append(float(np.clip((tall - 0.045) / 0.07, 0, 1)))
    return out


def smile(face) -> float:
    """Mouth width relative to the eye distance; a smile widens it (about 0.75 neutral)."""
    m = face.landmarks
    a = np.subtract(m["eye_right"], m["eye_left"])
    b = np.subtract(m["mouth_right"], m["mouth_left"])
    return float(np.hypot(*b) / max(np.hypot(*a), 1e-6))


def _face_metrics(y_lin: np.ndarray, y: np.ndarray, face) -> dict[str, Any]:
    from lumora.masks.portrait import _ellipse, _frame

    h, w = y.shape
    f = _frame(face.landmarks, w, h)
    r = 1.8 * f.iod
    x0, x1 = int(max(0, f.cx - r)), int(min(w, f.cx + r))
    y0, y1 = int(max(0, f.cy - r)), int(min(h, f.cy + 2 * r))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return {"iod_px": round(f.iod, 1)}
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
    lx, ly = f.local(xx, yy)
    core = _ellipse(lx, ly, 0.0, 0.4, 0.9, 1.2, 0.05)
    eyes = eyes_open(y, face)
    skin = y_lin[y0:y1, x0:x1][(core > 0.5)]
    return {"iod_px": round(f.iod, 1), "eyes_open": round(min(eyes), 2),
            "sharp": _round(focus_score(y[y0:y1, x0:x1], core)),
            "smile": round(smile(face), 2),
            "skin": round(float(np.median(skin)), 4) if skin.size else None,
            "cut": bool(face.box[0] < 0 or face.box[1] < 0 or face.box[0] + face.box[2] > 1
                        or face.box[1] + face.box[3] > 1)}


# ---- night skies ---------------------------------------------------------------------------

def _astro_metrics(img: np.ndarray, grid: tuple[int, int] = (6, 8)) -> dict[str, Any]:
    from lumora.multi.astro_stack import detect_stars, star_quality

    y = luminance(img).astype(np.float32)
    q = star_quality(img)
    h, w = y.shape
    counts = np.zeros(grid, int)
    for x, yc, _ in detect_stars(y, None):
        counts[min(grid[0] - 1, int(yc / h * grid[0])), min(grid[1] - 1, int(x / w * grid[1]))] += 1
    return {"stars": q["stars"], "fwhm_px": q["fwhm_px"], "elongation": q["elongation"],
            "background": q["background"], "tiles": counts.ravel().tolist()}


def is_night(exif: dict[str, Any]) -> bool:
    return bool((exif.get("exposure_time") or 0) >= 2 and (exif.get("iso") or 0) >= 800)


# ---- the whole photo -----------------------------------------------------------------------

def measure(frame: Frame, faces: list | None = None, night: bool | None = None,
            bird: dict[str, Any] | None = None) -> dict[str, Any]:
    """All measurements of one photo. faces: detected faces ([] or None = none); bird: what
    lumora.cull.bird measured on the main bird."""
    from lumora.core.frames import downscale

    img = downscale(frame.data, MEASURE_SIDE)
    lin = np.clip(luminance(img), 0, None).astype(np.float32)
    y = linear_to_srgb(lin).astype(np.float32)
    top = img.max(axis=2)
    out: dict[str, Any] = {
        "focus": _round(focus_score(y)), "motion": motion_blur(y),
        "exposure": {"median": round(float(np.median(y)), 3),
                     "p99": round(float(np.percentile(y, 99)), 3),
                     "clipped_pct": round(float((top >= 0.99).mean() * 100), 2),
                     "crushed_pct": round(float((y <= 0.02).mean() * 100), 2)}}
    if faces:
        out["faces"] = [_face_metrics(lin, y, f) for f in faces[:12]]
    if night if night is not None else is_night(frame.exif):
        out["astro"] = _astro_metrics(img)
    if bird:
        out["bird"] = bird
    out["score"] = round(score(out), 3)
    return out


def score(m: dict[str, Any]) -> float:
    """0..1 technical score used to rank frames of a group when no model decides."""
    if "astro" in m:
        a = m["astro"]
        if not a["stars"]:
            return 0.05
        s = 1.0 - np.exp(-a["stars"] / 60.0)
        s *= np.clip(1.6 - 0.6 * max(a["elongation"], 1.0), 0.1, 1.0)
        return float(np.clip(s, 0, 1))
    s = quality(m["focus"])
    ex = m["exposure"]
    faces = [f for f in m.get("faces", []) if "sharp" in f]
    if faces:
        s = 0.3 * s + 0.7 * min(quality(f["sharp"]) for f in faces)
        skin = [f["skin"] for f in faces if f["skin"]]
        if skin:
            off = abs(np.log2(max(float(np.median(skin)), 1e-4) / SKIN_TARGET))
            s *= float(np.clip(1.15 - 0.15 * off, 0.4, 1.0))
        closed = sum(f["eyes_open"] < EYE_OPEN for f in faces) / len(faces)
        s *= 1.0 - 0.6 * closed
        s *= 0.97 + 0.03 * float(np.clip((np.mean([f["smile"] for f in faces]) - 0.7) / 0.3, 0, 1))
    else:
        s -= 0.012 * max(0.0, ex["clipped_pct"] - 1.0) + 0.006 * max(0.0, ex["crushed_pct"] - 15)
    s *= 1.0 - 0.5 * float(np.clip((m["motion"]["strength"] - 0.6) / 0.4, 0, 1))
    if "bird" in m:
        b = m["bird"]
        s = min(quality(b["eye_sharpness"]), quality(b["body_sharpness"]))
        s *= 0.5 + 0.5 * b["subject_sharp_frac"]
        s *= 1.0 if b["eye_visible"] else 0.4
        s *= 1.0 - 0.6 * float(np.clip(b.get("white_clip_pct", 0) / 20.0, 0, 1))
    return float(np.clip(s, 0.0, 1.0))


def rejects(m: dict[str, Any]) -> str | None:
    """Reason to reject a photo outright, or None. Conservative: only frames nobody keeps."""
    ex = m["exposure"]
    if "astro" in m:
        return None  # judged against the rest of its sequence
    if ex["p99"] < 0.06:
        return "black frame"
    if ex["clipped_pct"] > 60:
        return "blown out"
    if m["focus"] is not None and m["focus"] < BLURRED + 0.02 and "bird" not in m:
        return "nothing in focus"
    return None


# ---- fast previews -------------------------------------------------------------------------

def load_preview(path: Path) -> Frame:
    """The photo for measuring: a RAW's embedded JPEG when it is large enough (no full
    decode), else the photo itself (RAW at half size)."""
    from lumora.core.raw import is_raw, load

    path = Path(path)
    if is_raw(path):
        fr = _embedded(path)
        if fr is not None:
            return fr
    return load(path, half_size=True)


def _embedded(path: Path, min_side: int = 1200) -> Frame | None:
    try:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            t = raw.extract_thumb()
            flip = raw.sizes.flip
        if t.format != rawpy.ThumbFormat.JPEG:
            return None
        bgr = cv2.imdecode(np.frombuffer(t.data, np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except Exception:  # noqa: BLE001 - no usable preview: decode the RAW instead
        return None
    if bgr is None or max(bgr.shape[:2]) < min_side:
        return None
    turn = {3: cv2.ROTATE_180, 5: cv2.ROTATE_90_COUNTERCLOCKWISE, 6: cv2.ROTATE_90_CLOCKWISE}
    if flip in turn:
        bgr = cv2.rotate(bgr, turn[flip])
    from lumora.core.color import srgb_to_work
    from lumora.core.exif import read_exif
    from lumora.core.image import srgb_to_linear

    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    return Frame(srgb_to_work(srgb_to_linear(rgb).astype(np.float32)), path, read_exif(path))
