"""Small pictures and measurements of a photo or a set of frames (HDR brackets, focus stacks,
astro sub-exposures, timelapse sequences), and loading long sequences. What a model is shown
is made here: only downscaled, metadata-free JPEGs leave the machine."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from lumora.core.image import Frame

if TYPE_CHECKING:
    from lumora.core.calibrate import Calibration

THUMB_MAX_SIDE = 384


def downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def encode_jpeg(display: np.ndarray, quality: int = 85) -> bytes:
    """sRGB-encoded float [0, 1] RGB -> JPEG bytes (no metadata)."""
    u8 = (np.clip(display, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return enc.tobytes()


def thumbnail_jpeg(img: np.ndarray, max_side: int = THUMB_MAX_SIDE) -> bytes:
    """Linear working-space image -> small sRGB JPEG (no metadata)."""
    from lumora.core.io import to_display

    return encode_jpeg(to_display(downscale(img, max_side)))


def overlay_jpeg(img: np.ndarray, mask: np.ndarray, color=(1.0, 0.1, 0.1),
                 max_side: int = THUMB_MAX_SIDE) -> bytes:
    """Thumbnail of `img` with `mask` (H x W, 0..1) tinted, e.g. detected motion."""
    from lumora.core.io import to_display

    disp = to_display(downscale(img, max_side))
    m = downscale(mask.astype(np.float32), max_side)[..., None] * 0.6
    return encode_jpeg(disp * (1 - m) + np.asarray(color, np.float32) * m)


def exposure_measures(img: np.ndarray, max_side: int = 512) -> dict[str, float]:
    """Mean display luma and the share of clipped / crushed pixels, in percent."""
    from lumora.core.io import to_display

    d = to_display(downscale(img, max_side))
    y = 0.2126 * d[..., 0] + 0.7152 * d[..., 1] + 0.0722 * d[..., 2]  # display luma
    return {"mean_luma": round(float(y.mean()), 4),
            "clipped_pct": round(float((d.max(axis=2) >= 0.99).mean() * 100), 2),
            "crushed_pct": round(float((y <= 0.03).mean() * 100), 2)}


def load_frames(files: Sequence[str | Path], half_size: bool = False,
                calibration: Calibration | None = None) -> list[Frame]:
    from lumora.core.raw import load

    frames = [load(Path(f), half_size=half_size, calibration=calibration) for f in files]
    shapes = {f.shape for f in frames}
    if len(shapes) > 1:
        raise ValueError(f"frames differ in size: {sorted(shapes)}")
    return frames


def load_compact(files: Sequence[str | Path], half_size: bool = False,
                 calibration: Calibration | None = None) -> tuple[list[np.ndarray], list[Path]]:
    """Long sequences for stacking: each file is decoded on its own and kept as an
    H x W x 3 float16 array (half the memory of float32 Frames; owner decision 2026-12-15).
    float16 keeps ~3 significant digits at every brightness, far below sensor noise;
    stacking converts strips back to float32 to compute. Returns (arrays, source paths)."""
    from lumora.core.raw import load

    data, paths, shape = [], [], None
    for f in files:
        frame = load(Path(f), half_size=half_size, calibration=calibration)
        if shape is not None and frame.data.shape != shape:
            raise ValueError(f"frames differ in size: {shape[:2]} and {frame.shape}")
        shape = frame.data.shape
        data.append(frame.data.astype(np.float16))
        paths.append(Path(f))
        del frame
    return data, paths


def exif_exposures(frames: Sequence[Frame]) -> list[float] | None:
    """Exposure times from EXIF, or None unless every frame has one. When the bracket was made
    with ISO or aperture, these are the times that would have given the same brightness at the
    settings of the first frame."""
    ts = [f.exposure_seconds for f in frames]
    if not all(ts):
        return None
    out = [float(t) for t in ts]
    for field, power in (("iso", 1), ("aperture", -2)):
        vals = [getattr(f, field) for f in frames]
        if all(vals) and len(set(vals)) > 1:
            out = [t * (float(v) / float(vals[0])) ** power
                   for t, v in zip(out, vals, strict=True)]
    return out


def stretch(img: np.ndarray, target_median: float = 0.04) -> np.ndarray:
    """Auto-stretch a dark linear (night) image for viewing only: black point at the 0.5th
    percentile, white at the 99.9th, then a midtone transfer putting the median at
    `target_median` (linear, about 0.22 after sRGB encoding). Never used for output."""
    y = img.mean(axis=2) if img.ndim == 3 else img
    lo, hi = np.percentile(y, [0.5, 99.9])
    x = np.clip((img - lo) / max(hi - lo, 1e-9), 0, 1)
    med = float(np.clip(np.median(np.clip((y - lo) / max(hi - lo, 1e-9), 0, 1)), 1e-6, 0.999))
    t = target_median
    if med >= t:
        return x.astype(np.float32)
    # midtone transfer function MTF(m, x) with MTF(m, med) = t
    m = med * (t - 1) / (2 * t * med - t - med)
    return ((m - 1) * x / ((2 * m - 1) * x - m)).astype(np.float32)


def contact_sheet(images: Sequence[np.ndarray], labels: Sequence[str] | None = None,
                  tile: int = 192, max_tiles: int = 30) -> tuple[bytes, list[int]]:
    """Grid of labelled thumbnails as one JPEG. Returns (jpeg, indices shown); with more
    images than `max_tiles`, an even sample is shown."""
    from lumora.core.io import to_display

    n = len(images)
    shown = sorted({round(i * (n - 1) / (max_tiles - 1)) for i in range(max_tiles)}) \
        if n > max_tiles else list(range(n))
    cols = int(np.ceil(np.sqrt(len(shown))))
    rows = int(np.ceil(len(shown) / cols))
    h, w = images[0].shape[:2]
    s = tile / max(h, w)
    th, tw = max(1, round(h * s)), max(1, round(w * s))
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for k, i in enumerate(shown):
        r, c = divmod(k, cols)
        t = to_display(cv2.resize(images[i], (tw, th), interpolation=cv2.INTER_AREA))
        t8 = np.ascontiguousarray((np.clip(t, 0, 1) * 255 + 0.5).astype(np.uint8))
        text = labels[i] if labels else str(i)
        cv2.putText(t8, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 60), 1,
                    cv2.LINE_AA)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t8
    return encode_jpeg(sheet.astype(np.float32) / 255.0), shown


class LazyFrames(Sequence):
    """Frames loaded from files on first access and cached (for tools that touch only a few
    frames of a long sequence)."""

    def __init__(self, files: Sequence[str | Path], half_size: bool = False):
        self.files = [Path(f) for f in files]
        self.half_size = half_size
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i):  # type: ignore[override]
        from lumora.core.raw import load

        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i not in self._cache:
            self._cache[i] = load(self.files[i], half_size=self.half_size).data
        return self._cache[i]


class StreamFrames(Sequence):
    """Frames loaded from files on every access, never cached (for passes that read a long
    full-resolution sequence once in order)."""

    def __init__(self, files: Sequence[str | Path], half_size: bool = False):
        self.files = [Path(f) for f in files]
        self.half_size = half_size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i):  # type: ignore[override]
        from lumora.core.raw import load

        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return load(self.files[i], half_size=self.half_size).data


def save_mask(mask: np.ndarray, path: Path) -> Path:
    ok, enc = cv2.imencode(".png", (np.clip(mask, 0, 1) * 255 + 0.5).astype(np.uint8))
    if not ok:
        raise ValueError("cannot encode mask")
    enc.tofile(str(path))
    return path


def read_mask(path: Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    m = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    m = m.astype(np.float32) / 255.0
    if shape is not None and m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return m
