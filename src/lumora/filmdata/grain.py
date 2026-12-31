"""Read grain from film scans: candidate areas, noise power per frequency band, levels.

Works on the numbers stored in the file, before any colour conversion. Frequencies are
cycles per mm on the film. With two scans of the same frame the power comes from the cross
spectrum between them: grain is the same in both, scanner noise is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lumora.filmdata.schema import BAND_EDGES, BANDS

AREA_MM = 2.0  # side of a measured area on the film
WINDOW_MM = 1.0  # side of a Fourier window
MIN_AREA_PX = 64
CELL_MM = 0.1  # areas are compared on means this large, which hides grain, not clouds
TEXTURE_MAX = 4.0  # above this no area can be grain, whoever looks
PER_FRAME = 4  # candidates per frame, each of another lightness
MAX_CANDIDATES = 24
STEP = 0.12  # difference in lightness between two candidates of one frame
SAME_LEVEL = {"positive": 0.08, "density": 0.15}  # areas this close in every channel are one
DARKEST = 1e-5  # transmittance below this is read as this (density 5)


@dataclass(frozen=True)
class Scan:
    """Stored values 0..1 (H x W x 3), unchanged, and what the file is."""

    values: np.ndarray
    bits: int
    file: str


@dataclass
class Area:
    frame: int
    x: int
    y: int
    size: int
    mean: tuple[float, float, float]  # stored values, 0..1
    texture: float  # variation of large cells, in units of what grain alone would leave
    flat_blocks: float
    clipped: float


def read_scan(path: Path | str) -> Scan:
    """The file's own numbers: no colour profile, no curve, no rotation."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    kind = {".tif": "tiff", ".tiff": "tiff", ".png": "png", ".jpg": "jpeg",
            ".jpeg": "jpeg"}.get(path.suffix.lower())
    if kind is None:
        raise ValueError(f"{path.name}: give the scan as TIFF, PNG or JPEG (a raw file: "
                         "convert it to a linear 16-bit TIFF, everything else off)")
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
    if img is not None:
        img = img[..., None] if img.ndim == 2 else img[..., 2::-1]  # without alpha or infrared
    elif kind == "tiff":
        import tifffile

        img = tifffile.imread(path)
        img = img[..., None] if img.ndim == 2 else img[..., :3]
    if img is None or img.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{path.name}: not a readable 8 or 16-bit image")
    if img.shape[2] != 3:
        img = np.repeat(img[..., :1], 3, axis=2)
    bits = 8 if img.dtype == np.uint8 else 16
    if bits == 16 and not (img[::7, ::7] % 257).any():
        bits = 8  # an 8-bit picture saved as 16-bit
    return Scan((img / np.float32(np.iinfo(img.dtype).max)).astype(np.float32), bits, kind)


def area_px(um_per_px: float) -> int:
    """Side of an area in pixels: a multiple of 8, so JPEG blocks line up."""
    return max(MIN_AREA_PX, int(np.ceil(AREA_MM * 1000 / um_per_px / 8)) * 8)


def _flat_blocks(a: np.ndarray, bits: int) -> float:
    """Share of 8x8 blocks that hardly vary. In 8 bits two steps count as nothing: that is
    all that is left of grain after strong compression or noise reduction."""
    h, w = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8
    b = a[:h, :w].reshape(h // 8, 8, w // 8, 8, 3)
    span = (b.max((1, 3)) - b.min((1, 3))).max(-1)
    return float((span <= (2.01 / 255 if bits == 8 else 0)).mean())


def _clipped(a: np.ndarray, top: float) -> float:
    return float(((a <= 0) | (a >= top)).any(-1).mean())


def _detrend(p: np.ndarray, order: int) -> np.ndarray:
    h, w = p.shape[:2]
    y, x = np.mgrid[0:h, 0:w] / max(h, w) - 0.5
    basis = np.stack([x**i * y**j for i in range(order + 1) for j in range(order + 1 - i)], -1)
    basis = basis.reshape(h * w, -1)
    flat = p.reshape(h * w, -1).astype(np.float64)
    fit = np.linalg.lstsq(basis, flat, rcond=None)[0]
    return (flat - basis @ fit).reshape(p.shape)


def find_areas(scan: Scan, frame: int, um_per_px: float) -> list[Area]:
    """The smoothest area of each lightness, best first."""
    v, size = scan.values, area_px(um_per_px)
    cell = max(1, round(CELL_MM * 1000 / um_per_px))
    n = max(4, size // cell)
    h, w = v.shape[0] // cell, v.shape[1] // cell
    if v.shape[0] < size or v.shape[1] < size or h < n or w < n:
        raise ValueError(f"the scan is smaller than one area of {AREA_MM:g} mm on the film; "
                         "check um_per_px")
    means = cv2.resize(v[:h * cell, :w * cell], (w, h), interpolation=cv2.INTER_AREA)
    # Variation inside each window after taking out its slope, from sums over the window
    k = np.arange(n) - (n - 1) / 2
    box, ramp = np.ones(n) / n, k / np.sqrt((k**2).mean()) / n

    def win(a, kx, ky):
        out = cv2.sepFilter2D(a.astype(np.float64), -1, kx, ky, anchor=(0, 0),
                              borderType=cv2.BORDER_CONSTANT)
        return out[:h - n + 1, :w - n + 1]

    mean = win(means, box, box)
    var = (win(means.astype(np.float64)**2, box, box) - mean**2
           - win(means, ramp, box)**2 - win(means, box, ramp)**2)
    rough = np.sqrt(np.maximum(var, 0).mean(-1))
    light = mean.mean(-1)
    out: list[Area] = []
    order = np.argsort(rough, axis=None)[:200_000]
    seen: list[float] = []
    for y, x in zip(*np.unravel_index(order, rough.shape), strict=True):
        lum = float(light[y, x]) ** (1 / 2.2 if scan.bits == 16 and light.max() < 0.5 else 1)
        if any(abs(lum - s) < STEP for s in seen):
            continue
        py = min(int(y) * cell // 8 * 8, (v.shape[0] - size) // 8 * 8)
        px = min(int(x) * cell // 8 * 8, (v.shape[1] - size) // 8 * 8)
        a = v[py:py + size, px:px + size]
        clip = _clipped(a, 1.0)
        if clip > 0.5:  # an empty black or white area is not film grain
            seen.append(lum)
            continue
        seen.append(lum)
        out.append(Area(frame, px, py, size, tuple(float(c) for c in a.mean((0, 1))),
                        _texture(a, um_per_px), _flat_blocks(a, scan.bits), clip))
        if len(out) == PER_FRAME:
            break
    return out


def _texture(a: np.ndarray, um: float) -> float:
    """Power at 2-4 cycles/mm over 6-9: 1 to 1.5 for grain, much more for cloud or cloth."""
    c, _ = band_matrix(_detrend(a, 3), um)
    lo, hi = c[0], c[2]
    if lo is None or hi is None:
        return 0.0
    return float(np.trace(lo) / max(np.trace(hi), 1e-30))


def _windows(r: np.ndarray, um: float) -> tuple[np.ndarray, int]:
    """Fourier transforms of half-overlapping Hann windows: windows x N x N x 3."""
    h, w = r.shape[:2]
    n = min(h, w, max(32, round(WINDOW_MM * 1000 / um)))
    hann = np.hanning(n + 1)[:n]
    taper = np.outer(hann, hann)
    taper /= np.sqrt((taper**2).mean())
    starts = [np.unique(np.linspace(0, s - n, max(1, round(2 * (s - n) / n)) + 1).astype(int))
              for s in (h, w)]
    f = [np.fft.fft2(r[y:y + n, x:x + n] * taper[..., None], axes=(0, 1))
         for y in starts[0] for x in starts[1]]
    return np.stack(f), n


def band_matrix(r: np.ndarray, um: float, other: np.ndarray | None = None
                ) -> tuple[list[np.ndarray | None], int]:
    """Per band the 3x3 matrix of cross power (value^2 mm^2) between the channels of `r`, or
    between `r` and a second scan `other`; None for bands the pixels cannot resolve."""
    f, n = _windows(r, um)
    g = f if other is None else _windows(other, um)[0]
    c = np.einsum("kyxi,kyxj->yxij", f, g.conj()).real / len(f) / n**2 * (um / 1000) ** 2
    c = (c + c.swapaxes(-1, -2)) / 2
    q = np.fft.fftfreq(n, um / 1000)
    fr = np.hypot(q[:, None], q[None])
    out: list[np.ndarray | None] = []
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:], strict=True):
        ring = (fr >= lo) & (fr < hi)
        out.append(c[ring].mean(0) if hi <= 500 / um and ring.any() else None)
    return out, len(f)


def _without_dust(r: np.ndarray) -> np.ndarray:
    """Dust and scratches (over 5 robust deviations once pixels are averaged) set to zero."""
    s = cv2.blur(r.mean(-1), (3, 3))
    sd = 1.4826 * np.median(np.abs(s - np.median(s)))
    bad = (np.abs(s) > 5 * sd).astype(np.uint8) if sd > 0 else np.zeros(s.shape, np.uint8)
    if not bad.any():
        return r
    keep = cv2.dilate(bad, np.ones((7, 7), np.uint8)) == 0
    return r * keep[..., None] / np.sqrt(max(keep.mean(), 0.5))


def to_route(a: np.ndarray, route: str, zero: tuple[float, float, float]) -> np.ndarray:
    if route == "positive":
        return a.astype(np.float64)
    return -np.log10(np.maximum(a / np.asarray(zero, np.float64), DARKEST))


def align(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """(dx, dy, peak): how far `b` is displaced against `a`, found from the grain itself."""
    taper = cv2.createHanningWindow(a.shape[1::-1], cv2.CV_64F)
    (dx, dy), peak = cv2.phaseCorrelate(a.mean(-1), b.mean(-1), taper)
    return dx, dy, peak


def _shift(b: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Move by a part of a pixel without softening (a phase ramp in frequency)."""
    h, w = b.shape[:2]
    ramp = np.exp(2j * np.pi * (np.fft.fftfreq(h)[:, None] * dy + np.fft.fftfreq(w)[None] * dx))
    return np.fft.ifft2(np.fft.fft2(b, axes=(0, 1)) * ramp[..., None], axes=(0, 1)).real


MIN_PEAK = 0.03  # weaker agreement between two scans is chance
MAX_SHIFT_MM = 0.5


@dataclass
class Reading:
    """One area measured."""

    area: Area
    mean: np.ndarray
    bands: list[np.ndarray | None]
    lag1: float
    noise_removed: bool
    note: str | None = None


def measure_area(scan: Scan, area: Area, um: float, route: str,
                 zero: tuple[float, float, float] = (1.0, 1.0, 1.0),
                 repeat: Scan | None = None) -> Reading:
    s, y, x = area.size, area.y, area.x
    a = to_route(scan.values[y:y + s, x:x + s], route, zero)
    r = _without_dust(_detrend(a, 3))
    lum = r.mean(-1)
    lag1 = float(((lum[:, 1:] * lum[:, :-1]).mean() + (lum[1:] * lum[:-1]).mean()) / 2
                 / max(lum.var(), 1e-30))
    bands, _ = band_matrix(r, um)
    second, note = None, None
    if repeat is not None:
        second, note = _second(repeat, area, r, um, route, zero)
    if second is not None:
        bands = band_matrix(r, um, second)[0]
        # A band where the two scans share nothing holds no film: leave it out
        bands = [b if b is not None and (np.diag(b) > 0).all() else None for b in bands]
    return Reading(area, a.mean((0, 1)), bands, float(np.clip(lag1, -1, 1)),
                   second is not None, note)


def _second(repeat: Scan, area: Area, r: np.ndarray, um: float, route: str,
            zero: tuple[float, float, float]) -> tuple[np.ndarray | None, str | None]:
    """The same area of a second scan, moved onto the first."""
    s, h, w = area.size, *repeat.values.shape[:2]
    y, x = area.y, area.x
    limit = MAX_SHIFT_MM * 1000 / um
    for _ in range(3):  # whole pixels first, by cutting elsewhere
        if y < 0 or x < 0 or y + s > h or x + s > w:
            return None, "the second scan does not cover this area"
        b = _without_dust(_detrend(to_route(repeat.values[y:y + s, x:x + s], route, zero), 3))
        dx, dy, peak = align(r, b)
        if peak < MIN_PEAK or max(abs(x + dx - area.x), abs(y + dy - area.y)) > limit:
            return None, "the second scan does not match: not the same frame, or it moved"
        if max(abs(dx), abs(dy)) <= 0.5:
            return _shift(b, dx, dy), None
        x, y = x + round(dx), y + round(dy)
    return _shift(b, dx, dy), None


def _power(r: Reading) -> float:
    """One number for the strength of the grain: mean log power of 4-19 cycles/mm."""
    p = [np.log(np.trace(b)) for b in r.bands[1:5] if b is not None and np.trace(b) > 0]
    return float(np.exp(np.mean(p))) if p else float("nan")


def group_levels(readings: list[Reading], route: str) -> list[list[Reading]]:
    """Areas of nearly the same value in every channel belong to one level, darkest first."""
    groups = [[r] for r in readings]
    limit = SAME_LEVEL[route]
    while len(groups) > 1:
        best = min(((max(float(np.abs(a.mean - b.mean).max()) for a in p for b in q), i, j)
                    for i, p in enumerate(groups) for j, q in enumerate(groups) if i < j),
                   default=None)
        if best is None or best[0] > limit:
            break
        groups[best[1]] += groups.pop(best[2])
    return sorted(groups, key=lambda g: float(np.mean([r.mean.mean() for r in g])))


def level_record(group: list[Reading], shape: dict[int, tuple[int, int]], um: float) -> dict:
    """A `GrainLevel` as plain data: the median over frames, one vote per frame."""
    frames = sorted({r.area.frame for r in group})
    per_frame = [[r for r in group if r.area.frame == f] for f in frames]
    bands: list[dict | None] = []
    for k in range(BANDS):
        rows = [np.mean([r.bands[k] for r in rs], 0) for rs in per_frame
                if all(r.bands[k] is not None for r in rs)]
        if not rows:
            bands.append(None)
            continue
        power = np.median([np.diag(m) for m in rows], 0)
        corr = np.median([m / np.sqrt(np.outer(np.diag(m), np.diag(m))) for m in rows], 0)
        bands.append({"power": [float(f"{p:.4g}") for p in power],
                      "corr": [round(float(np.clip(c, -1, 1)), 3)
                               for c in (corr[0, 1], corr[1, 2], corr[0, 2])]})
    strength = [float(np.mean([_power(r) for r in rs])) for rs in per_frame]
    agree = max(strength) / min(strength) if len(frames) > 1 else None
    regions = []
    for r in group:
        h, w = shape[r.area.frame]
        a = r.area
        regions.append({"frame": a.frame, "box": [
            round(a.x / w, 5), round(a.y / h, 5), round((a.x + a.size) / w, 5),
            round((a.y + a.size) / h, 5)]})
    return {
        "mean": [round(float(v), 4) for v in np.mean([r.mean for r in group], 0)],
        "bands": bands, "scanner_noise_removed": all(r.noise_removed for r in group),
        "lag1": round(float(np.mean([r.lag1 for r in group])), 3),
        "flat_blocks": round(max(r.area.flat_blocks for r in group), 4),
        "clipped": round(max(r.area.clipped for r in group), 4),
        "area_mm2": round(sum((r.area.size * um / 1000) ** 2 for r in group), 3),
        "frames_agree": round(agree, 3) if agree and np.isfinite(agree) else None,
        "regions": regions}
