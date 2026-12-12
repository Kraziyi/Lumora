"""Image read/write: 16-bit TIFF, 8-bit previews, layered PSD."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from lumora.core.image import Frame, linear_to_srgb, srgb_to_linear


def read_image(path: Path) -> Frame:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    data = srgb_to_linear(img.astype(np.float32) / scale).astype(np.float32)
    return Frame(data=data, path=Path(path))


def write_tiff16(frame: Frame | np.ndarray, path: Path, gamma: bool = True) -> Path:
    """Write a 16-bit TIFF. gamma=True stores sRGB-encoded values (what PS/LR expect)."""
    import tifffile

    data = frame.data if isinstance(frame, Frame) else frame
    out = linear_to_srgb(data) if gamma else np.clip(data, 0, 1)
    tifffile.imwrite(str(path), (out * 65535.0 + 0.5).astype(np.uint16), photometric="rgb")
    return Path(path)


def write_preview(frame: Frame | np.ndarray, path: Path, max_side: int = 2048) -> Path:
    data = frame.data if isinstance(frame, Frame) else frame
    h, w = data.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        data = cv2.resize(data, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = (linear_to_srgb(data) * 255.0 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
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
        img = Image.fromarray((linear_to_srgb(arr) * 255 + 0.5).astype(np.uint8))
        psd.append(PixelLayer.frompil(img, psd, name))
    psd.save(str(path))
    return Path(path)
