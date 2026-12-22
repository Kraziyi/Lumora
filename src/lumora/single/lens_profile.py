"""Lens corrections measured by the lensfun project, matched by EXIF (issue #131).

`lookup` finds the camera and lens of a photo in the lensfun database (through lensfunpy, the
optional `lens` extra) and turns the calibration at its focal length and aperture into a
`LensProfile`: plain numbers stored in the edit. Everything that can go wrong (no extra, no
lens in EXIF, lens unknown) gives no profile and a sentence that says why.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np

from lumora.core.params import LensProfile

DISTANCE_M = 100.0  # subject distance is not in EXIF; vignetting barely depends on it
_SIDE = 900  # analysed picture size; the result does not depend on it
_DEGREE = 6
_NEGLIGIBLE = 2e-5  # radial error: 0.1 px at 24 MP


@lru_cache(maxsize=1)
def _database():
    import lensfunpy

    return lensfunpy.Database()


_N = r"(\d+(?:\.\d+)?)"
_FOCAL = re.compile(rf"{_N}(?:\s*-\s*{_N})?\s*mm", re.I)
_APERTURE = re.compile(rf"f\s*/?\s*{_N}(?:\s*-\s*{_N})?", re.I)
_CONVERTER = re.compile(r"\d\.?\d*x\b|extender|converter|\bTC-", re.I)


def _numbers(name: str) -> tuple:
    """Focal range, aperture range and whether a teleconverter is on, from a lens name."""
    spec = []
    for pattern in (_FOCAL, _APERTURE):
        m = pattern.search(name)
        spec.append((float(m[1]), float(m[2] or m[1])) if m else None)
    return (*spec, bool(_CONVERTER.search(name)))


def _generation(name: str) -> str:
    m = re.search(r"\b(II|III|IV|VI?)\b", name)
    return m.group(1) if m else ""


def _same_lens(wanted: str, found: str) -> bool:
    """The database search is fuzzy and returns a neighbour when it lacks a lens; numbers and
    generation have to agree."""
    return _numbers(wanted) == _numbers(found) and _generation(wanted) == _generation(found)


def _by_numbers(db, cam, lens: str) -> tuple[Any, str]:
    """For EXIF that gives only "14.0-24.0 mm f/2.8": the one lens with those numbers."""
    words = {x.model: x for x in db.find_lenses(cam)
             if _numbers(lens)[0] and _numbers(lens) == _numbers(x.model)}
    if re.search(r"[a-z]{3}", re.sub(r"\d|mm", "", lens.lower())) or len(words) != 1:
        hint = f"; close: {', '.join(sorted(words)[:4])}" if words else ""
        return None, f"lens {lens!r} is not in the lens database{hint}"
    return next(iter(words.values())), ""


def _find(db, make: str, camera: str, lens: str, focal: float):
    """(camera, lens, reason)."""
    cams = db.find_cameras(make or None, camera)
    if not cams:
        return None, None, f"camera {camera!r} is not in the lens database"
    cam = cams[0]
    if lens:
        found = [x for x in db.find_lenses(cam, None, lens) if _same_lens(lens, x.model)]
    else:
        found = []
    if not found:  # a camera with a built-in lens: its mount belongs to it alone
        found = [x for x in db.find_lenses(cam) if cam.mount[:1].islower()
                 and ", with " not in x.model]
    if not found:
        if not lens:
            return cam, None, "the photo does not say which lens was used"
        only, why = _by_numbers(db, cam, lens)
        if only is None:
            return cam, None, why
        found = [only]
    fits = [x for x in found if x.min_focal * 0.97 <= focal <= x.max_focal * 1.03]
    if not fits:
        return cam, None, f"{found[0].model} has no measurements at {focal:g} mm"
    return cam, fits[0], ""


def _fit(r: np.ndarray, v: np.ndarray) -> tuple[float, ...]:
    c = np.polynomial.polynomial.polyfit(r, v, _DEGREE)
    return tuple(float(x) for x in np.round(c, 9))


def _profile(cam, lens, focal: float, aperture: float, w: int, h: int, name: str
             ) -> LensProfile | None:
    import lensfunpy

    s = _SIDE / max(w, h)
    # odd sizes, so one pixel is the exact centre
    sw, sh = max(3, round(w * s)) // 2 * 2 + 1, max(3, round(h * s)) // 2 * 2 + 1
    mod = lensfunpy.Modifier(lens, cam.crop_factor, sw, sh)
    mod.initialize(focal, aperture, DISTANCE_M, scale=1.0, targeom=lens.type,
                   pixel_format=np.float32)
    # along the horizontal axis and the diagonal, which together cover every radius
    half = np.hypot(sw / 2, sh / 2)
    cx, cy = (sw - 1) / 2, (sh - 1) / 2
    t = np.linspace(0.05, 1.0, 200)
    xi, yi = np.round(cx + t * cx).astype(int), np.round(cy + t * cy).astype(int)
    r = np.hypot(xi - cx, yi - cy) / half
    kw: dict[str, Any] = {}
    maps = mod.apply_subpixel_geometry_distortion()
    if maps is None:
        plain = mod.apply_geometry_distortion()
        maps = None if plain is None else np.repeat(plain[:, :, None], 3, axis=2)
    if maps is not None:
        at = maps[yi, xi].astype(np.float64)
        ratio = np.hypot(at[..., 0] - cx, at[..., 1] - cy) / half / r[:, None]
        if np.isfinite(ratio).all() and np.abs(ratio - 1).max() > _NEGLIGIBLE:
            kw = {c: _fit(r, ratio[:, i]) for i, c in enumerate(("red", "green", "blue"))}
    if aperture:
        light = np.ones((sh, sw, 3), np.float32)
        if mod.apply_color_modification(light):
            gain = light[yi, xi, 1].astype(np.float64)
            if np.isfinite(gain).all() and (gain > 0).all():
                kw["vignetting_ev"] = _fit(r, np.log2(gain))
    return LensProfile(name=name, **kw) if kw else None


def lookup(exif: dict[str, Any], w: int, h: int, lens: str | None = None, db=None
           ) -> tuple[LensProfile | None, str]:
    """The profile for a photo of w x h pixels (any scale) and a sentence about it.

    lens: the lens name, when EXIF has none or a wrong one."""
    make, camera = str(exif.get("make") or ""), str(exif.get("camera") or "")
    name = (lens or str(exif.get("lens") or "")).strip()
    focal = exif.get("focal_length")
    if not camera or not focal:
        return None, "no lens correction: the photo does not say which camera and focal " \
                     "length it was taken with"
    if db is None:
        try:
            db = _database()
        except ImportError:
            return None, "no lens correction: the lens database is not installed (pip " \
                         "install 'lumora[lens]')"
    focal, aperture = float(focal), float(exif.get("f_number") or 0)
    cam, found, why = _find(db, make, camera, name, focal)
    if found is None:
        return None, f"no lens correction: {why}"
    label = f"{found.maker} {found.model}" if not found.model.startswith(found.maker) \
        else found.model
    label += f" at {focal:g} mm" + (f" f/{aperture:g}" if aperture else "")
    p = _profile(cam, found, focal, aperture, w, h, label)
    if p is None:
        return None, f"no lens correction: no measurements for {label}"
    parts = [n for n, on in (
        ("distortion", len(p.green) > 1),
        ("lateral colour", not p.red == p.green == p.blue),
        ("vignetting", len(p.vignetting_ev) > 1)) if on]
    return p, f"{label}: {', '.join(parts)} corrected"
