"""Minimal EXIF reader returning the fields the pipelines use."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


def _ratio(v: Any) -> float | None:
    try:
        if hasattr(v, "num"):
            return v.num / v.den if v.den else None
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def read_exif(path: Path) -> dict[str, Any]:
    """Return capture time, exposure, ISO, aperture, focal length, camera, lens.

    Uses exifread when installed; returns an empty dict otherwise.
    """
    try:
        import exifread
    except ImportError:
        return {}
    with open(path, "rb") as fh:
        tags = exifread.process_file(fh, details=False)

    def first(*keys: str) -> Any:
        for k in keys:
            if k in tags:
                vals = tags[k].values
                return vals[0] if isinstance(vals, list) and vals else vals
        return None

    out: dict[str, Any] = {
        "exposure_time": _ratio(first("EXIF ExposureTime")),
        "f_number": _ratio(first("EXIF FNumber")),
        "iso": _ratio(first("EXIF ISOSpeedRatings", "EXIF PhotographicSensitivity")),
        "focal_length": _ratio(first("EXIF FocalLength")),
        "camera": str(first("Image Model") or ""),
        "lens": str(first("EXIF LensModel") or ""),
    }
    ts = first("EXIF DateTimeOriginal")
    if ts:
        try:
            out["captured_at"] = datetime.strptime(str(ts), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            pass
    return {k: v for k, v in out.items() if v not in (None, "")}
