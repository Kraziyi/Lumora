"""RAW decoding via rawpy (LibRaw). Install with `pip install lumora[raw]`.

Output is linear sRGB with the camera's as-shot white balance applied. The as-shot white
is also converted to (temperature K, tint) and stored in `Frame.exif` as
`as_shot_temperature_k` / `as_shot_tint`, so `WhiteBalanceParams` can re-balance at
render time without decoding again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from lumora.core.exif import read_exif
from lumora.core.image import Frame

RAW_SUFFIXES = {".cr2", ".cr3", ".nef", ".arw", ".raf", ".dng", ".orf", ".rw2", ".pef"}

Highlight = Literal["clip", "blend", "reconstruct"]
Demosaic = Literal["ahd", "aahd", "dht", "linear"]


def is_raw(path: Path) -> bool:
    return path.suffix.lower() in RAW_SUFFIXES


def as_shot_white(cam_xyz: np.ndarray, multipliers: np.ndarray) -> tuple[float, float] | None:
    """Estimate (temperature K, tint) of the as-shot white from LibRaw metadata.

    cam_xyz: camera-from-XYZ matrix (rawpy `rgb_xyz_matrix`, first three rows).
    multipliers: as-shot channel multipliers (rawpy `camera_whitebalance`, R G B).
    """
    from lumora.core.color import xy_to_temperature_tint

    m = np.asarray(cam_xyz, np.float64)[:3, :3]
    mult = np.asarray(multipliers, np.float64)[:3]
    if not np.any(m) or np.any(mult <= 0):
        return None
    cam_white = 1.0 / mult  # camera response to the illuminant the multipliers neutralise
    xyz, *_ = np.linalg.lstsq(m, cam_white, rcond=None)
    s = xyz.sum()
    if s <= 0:
        return None
    return xy_to_temperature_tint(xyz[0] / s, xyz[1] / s)


def decode(path: Path, half_size: bool = False, highlight: Highlight = "clip",
           demosaic: Demosaic = "ahd") -> Frame:
    """Decode a RAW file to linear float32 sRGB with camera white balance."""
    import rawpy  # optional dependency

    hl = {"clip": rawpy.HighlightMode.Clip, "blend": rawpy.HighlightMode.Blend,
          "reconstruct": rawpy.HighlightMode.Reconstruct(5)}[highlight]
    algo = {"ahd": rawpy.DemosaicAlgorithm.AHD, "aahd": rawpy.DemosaicAlgorithm.AAHD,
            "dht": rawpy.DemosaicAlgorithm.DHT, "linear": rawpy.DemosaicAlgorithm.LINEAR}[demosaic]
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            gamma=(1, 1),
            output_bps=16,
            output_color=rawpy.ColorSpace.sRGB,
            highlight_mode=hl,
            demosaic_algorithm=algo,
            half_size=half_size,
        )
        try:
            white = as_shot_white(raw.rgb_xyz_matrix, raw.camera_whitebalance)
        except Exception:  # noqa: BLE001 - metadata is best effort
            white = None
    data = rgb.astype(np.float32) / 65535.0
    exif = read_exif(path)
    if white:
        exif["as_shot_temperature_k"], exif["as_shot_tint"] = white
    return Frame(data=data, path=path, exif=exif)


def load(path: Path, half_size: bool = False, **kw) -> Frame:
    """Load RAW or 8/16-bit TIFF/JPEG/PNG into a linear Frame."""
    path = Path(path)
    if is_raw(path):
        return decode(path, half_size=half_size, **kw)
    from lumora.core.io import read_image

    return read_image(path)
