"""HEIC / HEIF / HIF input (phones, Canon HIF) through the optional `heif` extra.

libheif (via pillow-heif) decodes 8 or 10-bit pixels and applies the file's rotation and
mirroring itself, so EXIF orientation must not be applied again. Colour: an embedded ICC
profile (iPhones: Display P3) wins; otherwise the nclx colour box gives primaries and
transfer. HDR transfers (PQ, HLG) are refused with a clear message for now.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUFFIXES = {".heic", ".heif", ".hif"}
_BRANDS = (b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1")
_SDR_TRANSFERS = {1, 6, 13, 14, 15}  # BT.709 family and sRGB: decoded with the sRGB curve
_HDR = {16: "PQ", 18: "HLG"}


def is_heif(path: Path, head: bytes = b"") -> bool:
    if Path(path).suffix.lower() in SUFFIXES:
        return True
    return head[4:8] == b"ftyp" and head[8:12] in _BRANDS


def _module():
    try:
        import pillow_heif
    except ImportError as e:
        raise ImportError("reading HEIC/HEIF files needs the heif extra: "
                          "pip install 'lumora[heif]'") from e
    if pillow_heif is None:  # blocked (tests)
        raise ImportError("reading HEIC/HEIF files needs the heif extra: "
                          "pip install 'lumora[heif]'")
    return pillow_heif


@dataclass
class HeifImage:
    encoded: np.ndarray  # H x W x 3 float32 in [0, 1], upright
    icc: bytes | None
    nclx: dict | None
    exif: bytes | None  # TIFF bytes (no "Exif\0\0" prefix)


def read_heif(path: Path) -> HeifImage:
    ph = _module()
    f = ph.open_heif(str(path), convert_hdr_to_8bit=False)
    arr = np.asarray(f)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    arr = arr[..., :3]
    scale = 65535.0 if arr.dtype == np.uint16 else 255.0
    exif = f.info.get("exif") or None
    if exif and exif[:6] == b"Exif\0\0":
        exif = exif[6:]
    return HeifImage(arr.astype(np.float32) / np.float32(scale), f.info.get("icc_profile") or None,
                     f.info.get("nclx_profile"), exif)


def nclx_profile(nclx: dict | None, name: str):
    """An input Profile for an nclx colour box, or None for plain sRGB."""
    from lumora.core.color import SRGB_TO_WORK, XYZ_TO_RGB, xy_to_xyz
    from lumora.core.icc import Profile, _srgb_eotf

    if not nclx:
        return None
    tc = int(nclx.get("transfer_characteristics", 13))
    if tc in _HDR:
        raise ValueError(f"{name}: HDR HEIF ({_HDR[tc]} transfer) is not supported yet; "
                         "export it as SDR or 16-bit TIFF")
    if tc == 8:
        def curve(x):
            return x
    elif tc in _SDR_TRANSFERS or tc == 2:
        def curve(x):
            return _srgb_eotf(np.clip(x, 0, 1)).astype(np.float32)
    else:
        raise ValueError(f"{name}: unsupported HEIF transfer characteristics {tc}")
    try:
        xy = [(nclx[f"color_primary_{c}_x"], nclx[f"color_primary_{c}_y"])
              for c in ("red", "green", "blue", "white")]
    except KeyError:
        xy = None
    if xy is None or int(nclx.get("color_primaries", 1)) in (1, 2):
        to_work = SRGB_TO_WORK
    else:
        m = np.stack([xy_to_xyz(*p) for p in xy[:3]], axis=1)
        m = m * np.linalg.solve(m, xy_to_xyz(*xy[3]))
        to_work = XYZ_TO_RGB @ m  # relative colorimetric: the white maps to D65
    is_srgb = bool(np.allclose(to_work, SRGB_TO_WORK, atol=3e-3)) and tc != 8
    return Profile(f"nclx primaries {nclx.get('color_primaries')} transfer {tc}",
                   [curve] * 3, to_work, is_srgb)


def read_heif_exif(path: Path) -> bytes | None:
    """The EXIF block of a HEIF file as TIFF bytes, without decoding pixels."""
    ph = _module()
    exif = ph.open_heif(str(path)).info.get("exif") or None
    return exif[6:] if exif and exif[:6] == b"Exif\0\0" else exif
