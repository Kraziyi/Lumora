"""File-level helpers around the renderer: load, render, write."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from lumora.core.io import write_preview, write_tiff16
from lumora.core.params import EditParams
from lumora.core.raw import load
from lumora.single.lut import bake, write_cube
from lumora.single.render import render, render_global_color


def render_file(src: Path | str, params: EditParams, dst: Path | str,
                masks: dict[str, np.ndarray] | None = None,
                max_side: int | None = None, auto: bool = False, quality: int = 95,
                strip_gps: bool = False, *, device=None) -> Path:
    """Load, render and write an export: .tif = 16-bit, .jpg/.png = 8-bit, both with an sRGB
    profile and the source's capture metadata (GPS too unless strip_gps). auto=True fills
    tone fields the params leave at 0 with per-image values from `auto_tone`."""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("refusing to overwrite the source image")
    frame = load(src)
    img = frame.data
    if max_side:
        h, w = img.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    if auto:
        from lumora.single.grading import auto_tone, merge_auto_tone

        params = merge_auto_tone(params, auto_tone(img))
    out = render(img, params, masks=masks, meta=frame.exif, device=device)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.suffix.lower() in (".tif", ".tiff"):
        return write_tiff16(out, dst, source=src, strip_gps=strip_gps)
    return write_preview(out, dst, max_side=max(out.shape[:2]), source=src, quality=quality,
                         icc=True, strip_gps=strip_gps)


def bake_look(params: EditParams, dst: Path | str, size: int = 33) -> Path:
    lut = bake(lambda x: render_global_color(x, params), size)
    return write_cube(lut, dst, title="Lumora look")
