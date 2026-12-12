"""Image read/write: 16-bit TIFF, 8-bit previews, layered PSD."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from lumora.core.color import srgb_to_work, work_to_srgb
from lumora.core.image import Frame, linear_to_srgb, srgb_to_linear


def read_image(path: Path) -> Frame:
    """Read an 8/16-bit sRGB image (TIFF/JPEG/PNG) into the linear working space."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        linear = _read_linear_tiff(path)
        if linear is not None:
            return Frame(data=linear, path=path)
    # np.fromfile + imdecode instead of imread: imread cannot open non-ASCII paths on Windows.
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH) if buf.size else None
    if img is None:
        raise ValueError(f"{path.name}: unsupported or unreadable image format")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    data = srgb_to_work(srgb_to_linear(img.astype(np.float32) / scale).astype(np.float32))
    return Frame(data=data, path=path)


def to_display(data: np.ndarray) -> np.ndarray:
    """Working space -> gamut-mapped, sRGB-encoded values in [0, 1]."""
    return linear_to_srgb(work_to_srgb(data))


def write_tiff16(frame: Frame | np.ndarray, path: Path, gamma: bool = True) -> Path:
    """Write a 16-bit TIFF. gamma=True stores sRGB-encoded values (what PS/LR expect)."""
    import tifffile

    data = frame.data if isinstance(frame, Frame) else frame
    out = to_display(data) if gamma else np.clip(work_to_srgb(data), 0, 1)
    tifffile.imwrite(str(path), (out * 65535.0 + 0.5).astype(np.uint16), photometric="rgb")
    return Path(path)


LINEAR_TAG = "lumora:linear-working-space"


def write_linear_tiff(frame: Frame | np.ndarray, path: Path) -> Path:
    """Write a 32-bit float TIFF in the linear working space, values above 1 kept.

    This is the lossless hand-off format between Lumora tools (a merge feeding the grader):
    `read_image` reads it back bit-exact. Other apps see unmanaged linear float data.
    """
    import tifffile

    data = frame.data if isinstance(frame, Frame) else frame
    tifffile.imwrite(str(path), np.ascontiguousarray(data, dtype=np.float32),
                     photometric="rgb", description=LINEAR_TAG, metadata=None)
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


def write_output(frame: Frame | np.ndarray, path: Path, linear: bool = True) -> Path:
    """Write a tool result, format chosen by suffix.

    .tif/.tiff: linear float TIFF (default, lossless input for further Lumora steps) or,
    with linear=False, a 16-bit sRGB TIFF for other apps. Anything else: 8-bit preview at
    full size.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = frame.data if isinstance(frame, Frame) else frame
    if path.suffix.lower() in (".tif", ".tiff"):
        return write_linear_tiff(data, path) if linear else write_tiff16(data, path)
    return write_preview(data, path, max_side=max(data.shape[:2]))


def write_preview(frame: Frame | np.ndarray, path: Path, max_side: int = 2048) -> Path:
    data = frame.data if isinstance(frame, Frame) else frame
    h, w = data.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        data = cv2.resize(data, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = (to_display(data) * 255.0 + 0.5).astype(np.uint8)
    ok, enc = cv2.imencode(Path(path).suffix or ".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError(f"cannot encode {path}")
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
