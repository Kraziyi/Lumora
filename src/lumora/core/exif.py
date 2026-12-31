"""Minimal EXIF reader returning the fields the pipelines use.

- Canon CR3 (ISO-BMFF): EXIF lives in TIFF blocks inside the CMT1/CMT2 boxes; parsed here
  directly, no extra dependency (exifread does not support CR3).
- Everything else (TIFF-based RAW such as CR2/NEF/ARW/3FR/DNG, JPEG, TIFF): exifread when
  installed (`lumora[raw]`), otherwise an empty dict.
"""

from __future__ import annotations

import struct
from datetime import datetime
from pathlib import Path
from typing import Any

# EXIF tag ids
MAKE, MODEL = 0x010F, 0x0110
EXPOSURE_TIME, F_NUMBER, ISO, DATETIME_ORIGINAL = 0x829A, 0x829D, 0x8827, 0x9003
FOCAL_LENGTH, LENS_MODEL = 0x920A, 0xA434
FOCAL_LENGTH_35MM = 0xA405
BASELINE_EXPOSURE = 0xC62A  # DNG, IFD0
SOFTWARE = 0x0131  # IFD0: what wrote the file (a phone app, a scanner, an editor)

_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 11: 4, 12: 8}


def _ratio(v: Any) -> float | None:
    try:
        if hasattr(v, "num"):
            return v.num / v.den if v.den else None
        if isinstance(v, tuple) and len(v) == 2:
            return v[0] / v[1] if v[1] else None
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def parse_tiff_ifd(buf: bytes) -> dict[int, Any]:
    """Parse the first IFD of a TIFF byte block into {tag: value} (scalars and strings)."""
    if len(buf) < 8:
        return {}
    order = {b"II": "<", b"MM": ">"}.get(buf[:2])
    if order is None:
        return {}
    (off,) = struct.unpack(order + "I", buf[4:8])
    if off + 2 > len(buf):
        return {}
    (n,) = struct.unpack(order + "H", buf[off:off + 2])
    out: dict[int, Any] = {}
    for i in range(n):
        e = off + 2 + 12 * i
        if e + 12 > len(buf):
            break
        tag, typ, count = struct.unpack(order + "HHI", buf[e:e + 8])
        size = _TYPE_SIZE.get(typ, 0) * count
        if size == 0:
            continue
        if size <= 4:
            data = buf[e + 8:e + 8 + size]
        else:
            (ptr,) = struct.unpack(order + "I", buf[e + 8:e + 12])
            data = buf[ptr:ptr + size]
            if len(data) < size:
                continue
        try:
            if typ == 2:
                out[tag] = data.split(b"\0", 1)[0].decode("utf-8", "replace").strip()
            elif typ == 3:
                out[tag] = struct.unpack(order + "H", data[:2])[0]
            elif typ == 4:
                out[tag] = struct.unpack(order + "I", data[:4])[0]
            elif typ in (5, 10):
                fmt = order + ("II" if typ == 5 else "ii")
                out[tag] = struct.unpack(fmt, data[:8])
        except struct.error:
            continue
    return out


def _cr3_blocks(path: Path, limit: int = 4 << 20) -> dict[int, Any]:
    """Merge the TIFF tags found in a CR3's CMT1 (IFD0) and CMT2 (EXIF IFD) boxes."""
    with open(path, "rb") as fh:
        head = fh.read(limit)
    tags: dict[int, Any] = {}
    for kind in (b"CMT1", b"CMT2"):
        i = head.find(kind)
        if i < 4:
            continue
        (size,) = struct.unpack(">I", head[i - 4:i])
        tags.update(parse_tiff_ifd(head[i + 4:i - 4 + size]))
    return tags


def _normalise(make, model, exposure, f_number, iso, focal, lens, when, baseline,
               focal_35mm=None, software=None) -> dict:
    out: dict[str, Any] = {
        "make": str(make or "").strip(),
        "camera": str(model or "").strip(),
        "exposure_time": _ratio(exposure),
        "f_number": _ratio(f_number),
        "iso": _ratio(iso),
        "focal_length": _ratio(focal),
        "focal_length_35mm": _ratio(focal_35mm) or None,  # 0 = unknown
        "lens": str(lens or "").strip(),
        "baseline_exposure_ev": _ratio(baseline),
        "software": str(software or "").strip()[:64],
    }
    if when:
        try:
            out["captured_at"] = datetime.strptime(str(when).strip(), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            pass
    return {k: v for k, v in out.items() if v not in (None, "")}


def exif_stream(path: Path):
    """A binary file object exifread can parse for PATH: the file itself, or for HEIC/HEIF
    its EXIF block (pillow-heif) as an in-memory TIFF. None when there is nothing to read."""
    import io

    from lumora.core.heif import is_heif

    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(16)
    if is_heif(path, head):
        try:
            from lumora.core.heif import read_heif_exif

            tiff = read_heif_exif(path)
        except Exception:  # noqa: BLE001 - metadata must not break decoding
            return None
        return io.BytesIO(tiff) if tiff else None
    return open(path, "rb")  # noqa: SIM115 - the caller closes it


def read_exif(path: Path) -> dict[str, Any]:
    """Return capture time, exposure, ISO, aperture, focal length (also as its 35 mm
    equivalent), make, camera, lens, (DNG) baseline exposure and the software that wrote the
    file (a phone app, a film scanner, an editor: a hint of what the photo was taken with).
    Missing fields are left out."""
    path = Path(path)
    if path.suffix.lower() == ".cr3":
        t = _cr3_blocks(path)
        return _normalise(t.get(MAKE), t.get(MODEL), t.get(EXPOSURE_TIME), t.get(F_NUMBER),
                          t.get(ISO), t.get(FOCAL_LENGTH), t.get(LENS_MODEL),
                          t.get(DATETIME_ORIGINAL), None, t.get(FOCAL_LENGTH_35MM),
                          t.get(SOFTWARE))
    try:
        import exifread
    except ImportError:
        return {}
    try:
        fh = exif_stream(path)
        if fh is None:
            return {}
        with fh:
            tags = exifread.process_file(fh, details=False)
    except Exception:  # noqa: BLE001 - unreadable metadata must not break decoding
        return {}

    def first(*keys: str) -> Any:
        for k in keys:
            if k in tags:
                vals = tags[k].values
                return vals[0] if isinstance(vals, list) and vals else vals
        return None

    return _normalise(
        first("Image Make"), first("Image Model"), first("EXIF ExposureTime"),
        first("EXIF FNumber"), first("EXIF ISOSpeedRatings", "EXIF PhotographicSensitivity"),
        first("EXIF FocalLength"), first("EXIF LensModel"), first("EXIF DateTimeOriginal"),
        first("Image BaselineExposure", "Image Tag 0xC62A"),
        first("EXIF FocalLengthIn35mmFilm"), first("Image Software"),
    )
