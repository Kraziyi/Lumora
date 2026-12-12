"""Shared helpers for AI tasks that look at a set of frames (HDR brackets, focus stacks,
astro sub-exposures, timelapse sequences): small thumbnails, per-frame measurements and
where request folders live. Only downscaled, metadata-free JPEGs leave the machine."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from lumora.core.image import Frame

THUMB_MAX_SIDE = 384


def downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def thumbnail_jpeg(img: np.ndarray, max_side: int = THUMB_MAX_SIDE) -> bytes:
    """Linear working-space image -> small sRGB JPEG (no metadata)."""
    from lumora.ai.request import encode_jpeg
    from lumora.core.io import to_display

    return encode_jpeg(to_display(downscale(img, max_side)))


def overlay_jpeg(img: np.ndarray, mask: np.ndarray, color=(1.0, 0.1, 0.1),
                 max_side: int = THUMB_MAX_SIDE) -> bytes:
    """Thumbnail of `img` with `mask` (H x W, 0..1) tinted, e.g. detected motion."""
    from lumora.ai.request import encode_jpeg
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


def load_frames(files: Sequence[str | Path], half_size: bool = False) -> list[Frame]:
    from lumora.core.raw import load

    frames = [load(Path(f), half_size=half_size) for f in files]
    shapes = {f.shape for f in frames}
    if len(shapes) > 1:
        raise ValueError(f"frames differ in size: {sorted(shapes)}")
    return frames


def exif_exposures(frames: Sequence[Frame]) -> list[float] | None:
    """Exposure times from EXIF, or None unless every frame has one."""
    ts = [f.exposure_seconds for f in frames]
    return [float(t) for t in ts] if all(ts) else None


def requests_root(files: Sequence[str | Path]) -> Path:
    """Request folders for a set of files live next to the first one, like edit requests."""
    return Path(files[0]).resolve().parent / ".lumora" / "requests"
