"""Image read/write: 16-bit TIFF, 8-bit previews, layered PSD."""

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np

from lumora.core.color import srgb_to_work, work_to_srgb
from lumora.core.image import Frame, linear_to_srgb, srgb_to_linear


def read_image(path: Path) -> Frame:
    """Read an 8/16-bit sRGB image (TIFF/JPEG/PNG) into the linear working space, turned
    upright by its EXIF orientation, with its capture metadata in `Frame.exif`."""
    from lumora.core.exif import read_exif
    from lumora.core.metadata import apply_orientation, orientation

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    from lumora.core.heif import is_heif

    with open(path, "rb") as fh:
        head = fh.read(16)
    if is_heif(path, head):
        return _read_heif(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        linear = _read_linear_tiff(path)
        if linear is not None:
            return Frame(data=linear, path=path, exif=read_exif(path))
    # np.fromfile + imdecode instead of imread: imread cannot open non-ASCII paths on Windows.
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH) if buf.size else None
    if img is None:
        raise ValueError(f"{path.name}: unsupported or unreadable image format")
    img = np.ascontiguousarray(apply_orientation(
        img if img.ndim == 3 else img[..., None], orientation(path, bytes(buf[:1 << 17]))))
    if img.shape[2] == 1:
        img = img[..., 0]
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    encoded = img.astype(np.float32) / scale
    exif = read_exif(path)
    profile = _input_profile(path, bytes(buf))
    if profile is not None:
        exif["color_profile"] = profile.description
    if profile is not None and not profile.is_srgb:
        data = profile.decode(encoded)
    else:
        data = srgb_to_work(srgb_to_linear(encoded).astype(np.float32))
    return Frame(data=data, path=path, exif=exif)


def _read_heif(path: Path) -> Frame:
    from lumora.core.exif import read_exif
    from lumora.core.heif import nclx_profile, read_heif
    from lumora.core.icc import UnsupportedProfile, parse_profile

    h = read_heif(path)
    exif = read_exif(path)
    profile = None
    if h.icc:
        try:
            profile = parse_profile(h.icc)
        except (UnsupportedProfile, struct.error, IndexError) as e:
            import warnings

            warnings.warn(f"{path.name}: colour profile not supported ({e}); reading it as "
                          "sRGB", UserWarning, stacklevel=3)
    if profile is None and not h.icc:
        profile = nclx_profile(h.nclx, path.name)
    if profile is not None:
        exif["color_profile"] = profile.description
    if profile is not None and not profile.is_srgb:
        data = profile.decode(h.encoded)
    else:
        data = srgb_to_work(srgb_to_linear(h.encoded).astype(np.float32))
    return Frame(data=data, path=path, exif=exif)


def _input_profile(path: Path, data: bytes):
    """The embedded colour profile of an input file, or None (= sRGB). A profile Lumora
    cannot read is reported with a warning and the file is read as sRGB."""
    import warnings

    from lumora.core.icc import UnsupportedProfile, embedded_profile, parse_profile

    icc = embedded_profile(path, data)
    if not icc:
        return None
    try:
        return parse_profile(icc)
    except (UnsupportedProfile, struct.error, IndexError) as e:
        warnings.warn(f"{path.name}: colour profile not supported ({e}); reading it as sRGB",
                      UserWarning, stacklevel=3)
        return None


def to_display(data: np.ndarray) -> np.ndarray:
    """Working space -> gamut-mapped, sRGB-encoded values in [0, 1]."""
    return linear_to_srgb(work_to_srgb(data))


def encode_display(data: np.ndarray, dtype=np.uint16, rows: int | None = None,
                   gamma: bool = True) -> np.ndarray:
    """`(to_display(data) * max + 0.5).astype(dtype)`, computed in strips of rows so a large
    export needs only the integer output plus one strip of float temporaries.
    gamma=False: linear sRGB values instead (clipped, not gamut mapped)."""
    from lumora.core.image import _LUT_MIN_SIZE

    h, w = data.shape[:2]
    scale = np.float32(np.iinfo(dtype).max)
    out = np.empty((h, w, 3), dtype)
    if rows is None:
        rows = max(16, -(-_LUT_MIN_SIZE // max(3 * w, 1)) + 1)
    y = 0
    while y < h:
        y1 = h if h - y < 2 * rows else y + rows  # the last strip takes the remainder
        part = data[y:y1]
        enc = to_display(part) if gamma else np.clip(work_to_srgb(part), 0, 1)
        if part.size < _LUT_MIN_SIZE <= data.size and gamma:
            from lumora.core.image import _lookup

            enc = _lookup(work_to_srgb(part), "encode", sqrt_index=True)
        enc *= scale
        enc += np.float32(0.5)
        out[y:y1] = enc
        y = y1
    return out


def _source_meta(source: Path | str | None, strip_gps: bool) -> tuple[dict, dict]:
    """Capture metadata and GPS of the file an export was made from."""
    if source is None:
        return {}, {}
    from lumora.core.exif import read_exif
    from lumora.core.metadata import read_gps

    return read_exif(Path(source)), ({} if strip_gps else read_gps(source))


def write_tiff16(frame: Frame | np.ndarray, path: Path, gamma: bool = True,
                 source: Path | str | None = None, strip_gps: bool = False) -> Path:
    """Write a 16-bit TIFF for other apps: sRGB-encoded (gamma=True, what PS/LR expect) with
    an sRGB ICC profile, deflate-compressed, with the capture metadata of `source`."""
    import tifffile

    from lumora.core.metadata import srgb_icc, tiff_append_exif, tiff_extratags

    data = frame.data if isinstance(frame, Frame) else frame
    out = encode_display(data, np.uint16, gamma=gamma)
    meta, gps = _source_meta(source, strip_gps)
    tifffile.imwrite(str(path), out, photometric="rgb",
                     compression="zlib", predictor=True,
                     iccprofile=srgb_icc() if gamma else None,
                     software="Lumora", extratags=tiff_extratags(meta, bool(gps)),
                     metadata=None)
    tiff_append_exif(Path(path), meta, gps)
    return Path(path)


LINEAR_TAG = "lumora:linear-working-space"


def write_linear_tiff(frame: Frame | np.ndarray, path: Path,
                      source: Path | str | None = None) -> Path:
    """Write a 32-bit float TIFF in the linear working space, values above 1 kept.

    This is the lossless hand-off format between Lumora tools (a merge feeding the grader):
    `read_image` reads it back bit-exact, with the capture metadata of `source` (so a merge
    keeps its camera, lens and exposure). Other apps see unmanaged linear float data.
    """
    import tifffile

    from lumora.core.metadata import tiff_append_exif, tiff_extratags

    data = frame.data if isinstance(frame, Frame) else frame
    meta, gps = _source_meta(source, strip_gps=False)
    tifffile.imwrite(str(path), np.ascontiguousarray(data, dtype=np.float32),
                     photometric="rgb", description=LINEAR_TAG, metadata=None,
                     extratags=tiff_extratags(meta, bool(gps)))
    tiff_append_exif(Path(path), meta, gps)
    return Path(path)


def _read_linear_tiff(path: Path) -> np.ndarray | None:
    import tifffile

    try:
        with tifffile.TiffFile(str(path)) as tf:
            page = tf.pages[0]
            if page.description != LINEAR_TAG or page.dtype != np.float32:
                return None
            data = page.asarray()
    except (tifffile.TiffFileError, ValueError, IndexError):
        return None
    if data.ndim != 3 or data.shape[2] != 3:
        return None
    return data.astype(np.float32, copy=False)


def write_output(frame: Frame | np.ndarray, path: Path, linear: bool = True,
                 source: Path | str | None = None) -> Path:
    """Write a tool result, format chosen by suffix, with the capture metadata of `source`
    (usually the first input file).

    .tif/.tiff: linear float TIFF (default, lossless input for further Lumora steps) or,
    with linear=False, a 16-bit sRGB TIFF for other apps. Anything else: 8-bit image at
    full size with an sRGB profile.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = frame.data if isinstance(frame, Frame) else frame
    if path.suffix.lower() in (".tif", ".tiff"):
        return (write_linear_tiff(data, path, source) if linear
                else write_tiff16(data, path, source=source))
    return write_preview(data, path, max_side=max(data.shape[:2]), source=source, icc=True)


def write_preview(frame: Frame | np.ndarray, path: Path, max_side: int = 2048,
                  source: Path | str | None = None, quality: int = 95, icc: bool = False,
                  strip_gps: bool = False) -> Path:
    """Write an 8-bit JPEG/PNG. Without `source` and `icc` the file carries no metadata at
    all (what AI previews need); exports pass `source` for EXIF and get an sRGB profile."""
    data = frame.data if isinstance(frame, Frame) else frame
    h, w = data.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        data = cv2.resize(data, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = encode_display(data, np.uint8)
    suffix = (Path(path).suffix or ".jpg").lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)] if suffix in (".jpg", ".jpeg") else []
    cv2.cvtColor(out, cv2.COLOR_RGB2BGR, dst=out)
    ok, enc = cv2.imencode(suffix, out, params)
    if not ok:
        raise ValueError(f"cannot encode {path}")
    if suffix in (".jpg", ".jpeg") and (source is not None or icc):
        from lumora.core.metadata import exif_tiff, jpeg_add, srgb_icc

        meta, gps = _source_meta(source, strip_gps)
        Path(path).write_bytes(jpeg_add(enc.tobytes(), exif_tiff(meta, gps), srgb_icc()))
        return Path(path)
    enc.tofile(str(path))
    return Path(path)


def write_layered_psd(layers: dict[str, np.ndarray], path: Path) -> Path:
    """Write named layers (bottom first) to a PSD. Requires `lumora[psd]`.

    TODO(phase-2): masks per layer, 16-bit depth, groups.
    """
    from PIL import Image
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer

    first = next(iter(layers.values()))
    h, w = first.shape[:2]
    psd = PSDImage.new(mode="RGB", size=(w, h))
    for name, arr in layers.items():
        img = Image.fromarray((to_display(arr) * 255 + 0.5).astype(np.uint8))
        psd.append(PixelLayer.frompil(img, psd, name))
    psd.save(str(path))
    return Path(path)
