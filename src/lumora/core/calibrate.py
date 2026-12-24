"""Dark and flat frames, applied to the sensor data of a RAW before demosaicing.

- Darks (lens cap on, same exposure time and ISO as the photos, same evening) hold what the
  sensor adds by itself: dark current, amplifier glow, hot pixels. They are averaged and
  subtracted; a pixel too hot to be measured is taken from its neighbours of the same colour.
- Flats (an evenly lit white surface, same lens, aperture, focal length and focus) hold what
  the lens and the dust on the sensor take away. They are averaged, smoothed a little and
  divided out. The brightest part of the lens keeps its light, so clipped stars stay white.

This has to happen before demosaicing, which would smear every hot pixel over its
neighbours. Bias frames are not needed: the black level comes with the file.

Several sets can be given together, each photo finds its own. Flats of another aperture or focal
length are not used. Darks of another exposure time or ISO still help: hot pixels stay where
they are, and the smooth part (glow) grows with time and ISO, so it is scaled as long as that
is not too far. `Calibration.warnings()` says all of this.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

EXPOSURE_TOL = 0.1  # relative difference up to which a dark's exposure time still fits
HOT = 0.01  # of the sensor's range: dark signal above which a pixel is replaced
MAX_HOT_SHARE = 0.01  # more hot pixels than this is glow, not defects
LIGHT_IN_DARK = 0.05  # of the range: a "dark" brighter than this has seen light
MIN_FLAT, MAX_FLAT = 0.03, 0.9  # of the range: usable level of a flat
MAX_GAIN = 8.0
REACH = 8.0  # how many times the darks' time x ISO their glow is still scaled to
FEW = 5  # fewer frames than this add visible noise of their own


class CalibrationError(ValueError):
    """Dark or flat frames that cannot be used."""


def _open(path: Path):
    from lumora.core.raw import is_raw

    if not path.is_file():
        raise CalibrationError(f"file not found: {path}")
    if not is_raw(path):
        raise CalibrationError(f"{path.name}: dark and flat frames work on RAW files only")
    import rawpy

    try:
        return rawpy.imread(str(path))
    except rawpy.LibRawError as e:
        raise CalibrationError(f"{path.name}: unsupported RAW format ({e})") from e


def _colours(raw) -> np.ndarray:
    """Which of red 0, green 1, blue 2 every pixel sees (both greens alike)."""
    c = raw.raw_colors_visible
    return np.where(c == 3, 1, c).astype(np.uint8)


def _black(raw) -> np.ndarray:
    return np.asarray(raw.black_level_per_channel, np.float32)[raw.raw_colors_visible]


def _mosaic(raw, name: str) -> np.ndarray:
    data = raw.raw_image_visible
    if data is None or data.ndim != 2:
        raise CalibrationError(f"{name}: this RAW holds no sensor mosaic (a reduced or already "
                               "converted RAW), so dark and flat frames cannot be applied")
    return data


def _average(files: Sequence[Path]) -> tuple[np.ndarray, np.ndarray, float]:
    """(mean signal above black, colours, range) of equal frames, one in memory at a time. With
    four or more, the highest value of every pixel is left out (cosmic rays, planes)."""
    total = peak = colours = None
    for f in files:
        with _open(f) as raw:
            x = _mosaic(raw, f.name).astype(np.float32) - _black(raw)
            if total is None:
                total, peak, colours = np.zeros_like(x), np.full_like(x, -np.inf), _colours(raw)
                span = float(raw.white_level) - float(np.mean(raw.black_level_per_channel))
            elif x.shape != total.shape:
                raise CalibrationError(f"{f.name} has another size than {files[0].name}")
            total += x
            np.maximum(peak, x, out=peak)
    n = len(files)
    return ((total - peak) / (n - 1) if n >= 4 else total / n), colours, span


def _smooth_flat(flat: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """What the lens lets through, 0..1 (1 where it lets through most), per colour, without
    the noise of the flats. Works for any colour pattern."""
    out = np.ones_like(flat)
    for c in range(3):
        on = (colours == c).astype(np.float32)
        if not on.any():
            continue
        weight = np.maximum(cv2.GaussianBlur(on, (0, 0), 3.0), 1e-6)
        level = cv2.GaussianBlur(flat * on, (0, 0), 3.0) / weight
        # what one pass flattens, at the borders and in dust specks, is put back
        level += cv2.GaussianBlur((flat - level) * on, (0, 0), 3.0) / weight
        top = float(np.percentile(level, 99.9))
        out = np.where(on > 0, np.clip(level / max(top, 1e-6), 1 / MAX_GAIN, 1), out)
    return out.astype(np.float32)


def _repair(x: np.ndarray, bad: np.ndarray, colours: np.ndarray) -> None:
    """Replace `bad` pixels by the median of good ones of the same colour within 2 px."""
    yy, xx = np.nonzero(bad)
    if not len(yy):
        return
    h, w = x.shape
    near = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            y, z = np.clip(yy + dy, 0, h - 1), np.clip(xx + dx, 0, w - 1)
            ok = (colours[y, z] == colours[yy, xx]) & ~bad[y, z]
            near.append(np.where(ok, x[y, z], np.nan))
    near = np.stack(near)
    some = np.isfinite(near).any(axis=0)
    x[yy[some], xx[some]] = np.nanmedian(near[:, some], axis=0)


def _known(*values: Any) -> bool:
    return all(v is not None and v != 0 for v in values)


class Calibration:
    """Dark and flat frames for a set of photos. `apply` corrects an opened RAW in place."""

    def __init__(self, darks: Sequence[str | Path] = (), flats: Sequence[str | Path] = ()):
        from lumora.core.exif import read_exif
        from lumora.core.raw import is_raw

        self.sets: dict[str, list[tuple[Path, dict[str, Any]]]] = {"darks": [], "flats": []}
        for kind, files in (("darks", darks), ("flats", flats)):
            for f in map(Path, files):
                if not f.is_file():
                    raise CalibrationError(f"file not found: {f}")
                if not is_raw(f):
                    raise CalibrationError(f"{f.name}: dark and flat frames must be RAW files")
                self.sets[kind].append((f, read_exif(f)))
        self._made: dict[tuple, Any] = {}
        self._used: dict[str, set[Path]] = {"darks": set(), "flats": set()}
        self._hot = 0
        self._notes: list[str] = []
        self._without: dict[str, list[str]] = {}  # what was done instead: for which settings

    def __bool__(self) -> bool:
        return any(self.sets.values())

    def _note(self, text: str) -> None:
        if text not in self._notes:
            self._notes.append(text)

    def _other_dark(self, exif: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray]:
        """(glow scaled to this photo or None, hot pixels) from darks of other settings: those
        nearest in time x ISO, longer ones first because they show more."""
        want = (exif.get("exposure_time") or 0) * (exif.get("iso") or 0)
        groups: dict[float, list[Path]] = {}
        for f, e in self.sets["darks"]:
            groups.setdefault((e.get("exposure_time") or 0) * (e.get("iso") or 0), []).append(f)
        have = min(groups, key=lambda g: (not g, g < want, abs(g - want)))
        files = groups[have]
        dark, hot = self._dark(files)
        photo = f"{exif.get('exposure_time') or 0:g} s ISO {exif.get('iso') or 0:g}"

        def told(instead: str) -> None:
            if photo not in self._without.setdefault(instead, []):
                self._without[instead].append(photo)

        if not want or not have or want / have > REACH:
            told("from the given ones only the hot pixels are used")
            return None, hot
        told("the glow of the given ones is scaled to them; darks of the same time and ISO "
             "are better")
        key = ("glow", *files)
        if key not in self._made:
            plain = np.where(hot, cv2.medianBlur(dark, 5), dark)
            glow = cv2.GaussianBlur(plain, (0, 0), 3.0)
            self._made[key] = glow + cv2.GaussianBlur(plain - glow, (0, 0), 3.0)
        return self._made[key] * np.float32(want / have), hot

    def _darks_for(self, exif: dict[str, Any]) -> list[Path]:
        t, iso = exif.get("exposure_time"), exif.get("iso")
        out = []
        for f, e in self.sets["darks"]:
            td, isod = e.get("exposure_time"), e.get("iso")
            if (_known(t, td) and abs(td / t - 1) > EXPOSURE_TOL) or (
                    _known(iso, isod) and iso != isod):
                continue
            out.append(f)
            if not _known(t, td, iso, isod):
                self._note("exposure time or ISO of the darks or photos is unknown, so whether "
                           "they fit was not checked")
        return out

    def _flats_for(self, exif: dict[str, Any]) -> list[Path]:
        n, mm = exif.get("f_number"), exif.get("focal_length")
        out, others = [], set()
        for f, e in self.sets["flats"]:
            nf, mmf = e.get("f_number"), e.get("focal_length")
            if (_known(n, nf) and abs(nf / n - 1) > 0.05) or (
                    _known(mm, mmf) and abs(mmf / mm - 1) > 0.05):
                others.add(f"f/{nf or 0:g} {mmf or 0:g} mm")
                continue
            out.append(f)
        if self.sets["flats"] and not out:
            self._note(f"no flats for photos at f/{n or 0:g} {mm or 0:g} mm (given: "
                       f"{', '.join(sorted(others))}): not used there")
        return out

    def _dark(self, files: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        key = ("dark", *files)
        if key not in self._made:
            dark, _, span = _average(files)
            if float(np.median(dark)) > LIGHT_IN_DARK * span:
                raise CalibrationError(f"{files[0].name}: these darks have seen light (the "
                                       "lens cap must be on)")
            level = max(HOT * span, float(np.quantile(dark, 1 - MAX_HOT_SHARE)))
            around = cv2.medianBlur(dark, 5)
            hot = dark - around > level
            self._made[key] = (dark, hot)
            if len(files) < FEW:
                self._note(f"only {len(files)} darks: they add noise of their own; 10 or more "
                           "are better")
        return self._made[key]

    def _flat(self, files: list[Path]) -> np.ndarray:
        key = ("flat", *files)
        if key not in self._made:
            flat, colours, span = _average(files)
            level = [float(np.percentile(flat[colours == c], 99)) / span for c in range(3)
                     if (colours == c).any()]
            if max(level) > MAX_FLAT:
                raise CalibrationError(f"{files[0].name}: the flats are overexposed")
            if min(level) < MIN_FLAT:
                raise CalibrationError(f"{files[0].name}: the flats are too dark")
            self._made[key] = _smooth_flat(flat, colours)
        return self._made[key]

    def apply(self, raw, exif: dict[str, Any], name: str = "") -> None:
        """Correct the opened RAW `raw` (rawpy) in place, before it is developed."""
        darks, flats = self._darks_for(exif), self._flats_for(exif)
        if not self.sets["darks"] and not flats:
            return
        data = _mosaic(raw, name)
        black, white = _black(raw), float(raw.white_level)
        x = data.astype(np.float32)
        full = x >= 0.99 * white  # nothing is known about clipped pixels: they stay white
        x -= black
        hot = None
        if self.sets["darks"]:
            dark, hot = self._dark(darks) if darks else self._other_dark(exif)
            if hot.shape != x.shape:
                raise CalibrationError(f"the darks have another size than {name}")
            if dark is not None:
                x -= dark
            self._used["darks"].update(darks)
        if flats:
            flat = self._flat(flats)
            if flat.shape != x.shape:
                raise CalibrationError(f"the flats have another size than {name}")
            x /= flat
            self._used["flats"].update(flats)
        x += black
        x[full] = white
        if hot is not None:
            self._hot = max(self._hot, int(hot.sum()))
            _repair(x, hot, _colours(raw))
        data[:] = np.clip(x + 0.5, 0, white).astype(data.dtype)

    def report(self) -> dict[str, int]:
        return {"darks_used": len(self._used["darks"]), "flats_used": len(self._used["flats"]),
                "hot_pixels": self._hot}

    def warnings(self) -> list[str]:
        return [*self._notes, *(f"no darks for photos of {', '.join(photos)}: {instead}"
                                for instead, photos in self._without.items())]
