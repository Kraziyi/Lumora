"""RAW decoding via rawpy (LibRaw). Install with `pip install lumora[raw]`.

Later, a Swift build can swap this for macOS Core Image RAW (CIRAWFilter).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lumora.core.exif import read_exif
from lumora.core.image import Frame

RAW_SUFFIXES = {".cr2", ".cr3", ".nef", ".arw", ".raf", ".dng", ".orf", ".rw2", ".pef"}


def is_raw(path: Path) -> bool:
    return path.suffix.lower() in RAW_SUFFIXES


def decode(path: Path, half_size: bool = False) -> Frame:
    """Decode a RAW file to linear float32 RGB with camera white balance."""
    import rawpy  # optional dependency

    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            gamma=(1, 1),
            output_bps=16,
            half_size=half_size,
        )
    data = rgb.astype(np.float32) / 65535.0
    return Frame(data=data, path=path, exif=read_exif(path))


def load(path: Path, half_size: bool = False) -> Frame:
    """Load RAW or 8/16-bit TIFF/JPEG/PNG into a linear Frame."""
    path = Path(path)
    if is_raw(path):
        return decode(path, half_size=half_size)
    from lumora.core.io import read_image

    return read_image(path)
