"""RAW decoding via rawpy (LibRaw). Install with `pip install lumora[raw]`.

Decoding keeps full precision and gamut: LibRaw demosaics and white-balances in camera
space (16-bit, no colour conversion, no gamma), then the camera -> sRGB matrix and
sRGB -> working space (Rec.2020) conversion are applied in float, so colours outside sRGB
are not clipped. The DefaultCrop / inset crop from the file is applied, so sensor margins
(black borders on many Sony and Canon files) are removed.

`Frame.exif` gains:
- raw: True (selects the RAW base look in the renderer)
- as_shot_temperature_k / as_shot_tint: the as-shot white, for absolute white balance
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from lumora.core.exif import read_exif
from lumora.core.image import Frame

if TYPE_CHECKING:
    from lumora.core.calibrate import Calibration

RAW_SUFFIXES = {
    ".3fr", ".fff",  # Hasselblad
    ".cr2", ".cr3", ".crw",  # Canon
    ".nef", ".nrw",  # Nikon
    ".arw", ".srf", ".sr2",  # Sony
    ".raf",  # Fujifilm
    ".dng",
    ".orf",  # OM System / Olympus
    ".rw2",  # Panasonic
    ".pef",  # Pentax
    ".iiq",  # Phase One
    ".srw",  # Samsung
    ".x3f",  # Sigma
    ".rwl",  # Leica
    ".erf", ".kdc", ".mos", ".mrw",
}

Highlight = Literal["clip", "blend", "reconstruct"]
Demosaic = Literal["ahd", "aahd", "dht", "linear"]


def is_raw(path: Path) -> bool:
    return Path(path).suffix.lower() in RAW_SUFFIXES


def as_shot_white(rgb_cam: np.ndarray, daylight_mult, as_shot_mult) -> tuple[float, float] | None:
    """Estimate (temperature K, tint) of the as-shot white from LibRaw metadata.

    rgb_cam: camera -> linear sRGB matrix (rawpy `color_matrix`), valid for camera values
        balanced with the daylight multipliers.
    daylight_mult / as_shot_mult: rawpy `daylight_whitebalance` / `camera_whitebalance`.
    The illuminant the as-shot multipliers neutralise has raw response 1/as_shot; expressed
    in daylight-balanced camera space that is daylight/as_shot.
    """
    from lumora.core.color import SRGB_TO_XYZ, xy_to_temperature_tint

    m = np.asarray(rgb_cam, np.float64)[:3, :3]
    day = np.asarray(daylight_mult, np.float64)[:3]
    shot = np.asarray(as_shot_mult, np.float64)[:3]
    if not np.any(m) or np.any(day <= 0) or np.any(shot <= 0):
        return None
    xyz = SRGB_TO_XYZ @ (m @ (day / shot))
    s = xyz.sum()
    if s <= 0 or xyz[1] <= 0:
        return None
    return xy_to_temperature_tint(xyz[0] / s, xyz[1] / s)


def _crop_box(sizes, shape: tuple[int, int], half: bool, old: bool = False
              ) -> tuple[int, int, int, int] | None:
    """Default crop (left, top, width, height) in output orientation, or None.

    LibRaw counts the crop from the edge of the sensor, but decodes only the lit area, which
    starts `left_margin`, `top_margin` further in. old: without that, as before 2026-12-29."""
    cw, ch = getattr(sizes, "crop_width", 0), getattr(sizes, "crop_height", 0)
    if not cw or not ch:
        return None
    cl, ct = sizes.crop_left_margin, sizes.crop_top_margin
    if not old:
        cl, ct = max(0, cl - sizes.left_margin), max(0, ct - sizes.top_margin)
    if half:
        cl, ct, cw, ch = cl // 2, ct // 2, cw // 2, ch // 2
    full_w, full_h = (sizes.iwidth, sizes.iheight) if half else (sizes.width, sizes.height)
    flip = sizes.flip
    # LibRaw flip codes: 0 none, 3 rotate 180, 5 rotate 90 CCW, 6 rotate 90 CW
    if flip == 3:
        cl, ct = full_w - cl - cw, full_h - ct - ch
    elif flip == 5:
        cl, ct, cw, ch = ct, full_w - cl - cw, ch, cw
    elif flip == 6:
        cl, ct, cw, ch = full_h - ct - ch, cl, ch, cw
    h, w = shape
    cl, ct = max(0, cl), max(0, ct)
    cw, ch = min(cw, w - cl), min(ch, h - ct)
    if cw <= 0 or ch <= 0 or (cw, ch) == (w, h):
        return None
    return cl, ct, cw, ch


def decode(path: Path, half_size: bool = False, highlight: Highlight = "clip",
           demosaic: Demosaic = "ahd", calibration: Calibration | None = None,
           old_area: bool = False) -> Frame:
    """Decode a RAW file to linear float32 in the working space with camera white balance.
    `calibration`: dark and flat frames, applied to the sensor data first. `old_area`: the
    crop that edits made before 2026-12-29 were placed on (see `_crop_box`)."""
    import rawpy  # optional dependency

    from lumora.core.color import SRGB_TO_WORK

    hl = {"clip": rawpy.HighlightMode.Clip, "blend": rawpy.HighlightMode.Blend,
          "reconstruct": rawpy.HighlightMode.Reconstruct(5)}[highlight]
    algo = {"ahd": rawpy.DemosaicAlgorithm.AHD, "aahd": rawpy.DemosaicAlgorithm.AAHD,
            "dht": rawpy.DemosaicAlgorithm.DHT, "linear": rawpy.DemosaicAlgorithm.LINEAR}[demosaic]
    try:
        raw = rawpy.imread(str(path))
    except rawpy.LibRawError as e:
        raise ValueError(f"{Path(path).name}: unsupported RAW format ({e})") from e
    exif = read_exif(path)
    with raw:
        if calibration:
            calibration.apply(raw, exif, Path(path).name)
        cam = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            gamma=(1, 1),
            output_bps=16,
            output_color=rawpy.ColorSpace.raw,
            highlight_mode=hl,
            demosaic_algorithm=algo,
            half_size=half_size,
        )
        rgb_cam = np.asarray(raw.color_matrix, np.float64)[:3, :3]
        if not np.any(rgb_cam):
            rgb_cam = np.eye(3)
        try:
            white = as_shot_white(rgb_cam, raw.daylight_whitebalance, raw.camera_whitebalance)
        except Exception:  # noqa: BLE001 - metadata is best effort
            white = None
        box = _crop_box(raw.sizes, cam.shape[:2], half_size, old_area)
    if box is not None:
        x, y, w, h = box
        cam = cam[y:y + h, x:x + w]
    m = (SRGB_TO_WORK @ rgb_cam).astype(np.float32) / np.float32(65535.0)
    data = (cam.reshape(-1, 3).astype(np.float32) @ m.T).reshape(cam.shape)
    exif["raw"] = True
    if white:
        exif["as_shot_temperature_k"], exif["as_shot_tint"] = white
    return Frame(data=data, path=Path(path), exif=exif)


def load(path: Path, half_size: bool = False, **kw) -> Frame:
    """Load a RAW or 8/16-bit TIFF/JPEG/PNG into a linear working-space Frame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if is_raw(path):
        return decode(path, half_size=half_size, **kw)
    from lumora.core.io import read_image

    kw.pop("old_area", None)
    if kw.pop("calibration", None):
        from lumora.core.calibrate import CalibrationError

        raise CalibrationError(f"{path.name}: dark and flat frames work on RAW files only")
    try:
        return read_image(path)
    except ValueError:
        # Unknown extension: LibRaw may still recognise it.
        try:
            return decode(path, half_size=half_size, **kw)
        except (ImportError, ValueError):
            pass
        raise


def embedded_preview(path: Path) -> np.ndarray | None:
    """The camera's own JPEG preview inside a RAW file, as sRGB display values (0..1,
    H x W x 3), upright like `load`; None when the file has none or it cannot be read."""
    try:
        import io

        import rawpy
        from PIL import Image

        with rawpy.imread(str(path)) as raw:
            thumb = raw.extract_thumb()
            flip = raw.sizes.flip
        if thumb.format != rawpy.ThumbFormat.JPEG:
            return None
        from lumora.core.metadata import apply_orientation

        img = Image.open(io.BytesIO(thumb.data))
        turn = int(img.getexif().get(0x0112, 1) or 1)
        if turn == 1:  # most previews are stored as the sensor sees them, without a tag
            turn = {3: 3, 5: 8, 6: 6}.get(flip, 1)
        out = np.asarray(img.convert("RGB"), np.float32) / 255.0
        return np.ascontiguousarray(apply_orientation(out, turn))
    except Exception:  # noqa: BLE001 - no usable preview is a normal case
        return None
