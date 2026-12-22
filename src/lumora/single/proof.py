"""Which colours a printer cannot reproduce (issue #130): a soft proof of a finished edit with
the printer's ICC profile, computed by LittleCMS through Pillow."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np


def out_of_gamut(img: np.ndarray, printer_icc: bytes | Path | str) -> np.ndarray:
    """H x W bool: working-space pixels outside the printer's gamut."""
    try:
        from PIL import Image, ImageCms
    except ImportError as e:
        raise RuntimeError("soft proofing needs Pillow: pip install 'lumora[proof]'") from e

    from lumora.core.io import encode_display
    from lumora.core.metadata import space_icc

    data = printer_icc if isinstance(printer_icc, bytes) else Path(printer_icc).read_bytes()
    try:
        printer = ImageCms.ImageCmsProfile(io.BytesIO(data))
        # Rec.2020 in, so that nothing is cut off before the printer is asked
        src = ImageCms.ImageCmsProfile(io.BytesIO(space_icc("rec2020")))
        lab = ImageCms.createProfile("LAB")
        # The alarm colour LittleCMS paints is not ours to choose, so compare instead:
        # through the printer and back, a colour it can print returns as it was.
        there = ImageCms.buildTransform(
            src, printer, "RGB", _mode(printer),
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        back = ImageCms.buildTransform(
            printer, lab, _mode(printer), "LAB",
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        straight = ImageCms.buildTransform(
            src, lab, "RGB", "LAB",
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        im = Image.fromarray(encode_display(img, np.uint8, space="rec2020"))
        a = np.asarray(ImageCms.applyTransform(im, straight))
        b = np.asarray(ImageCms.applyTransform(ImageCms.applyTransform(im, there), back))
    except (ImageCms.PyCMSError, OSError) as e:
        raise ValueError(f"cannot use this printer profile: {e}") from e

    def lab_of(x: np.ndarray) -> np.ndarray:
        return np.stack([x[..., 0] * (100 / 255), x[..., 1].astype(np.int8),
                         x[..., 2].astype(np.int8)], -1).astype(np.float32)

    d = lab_of(a) - lab_of(b)
    # Paper is never as white or black as a screen; that is expected and not a warning.
    # Lost colour is: chroma and hue count, lightness only when it moves far.
    return (np.hypot(d[..., 1], d[..., 2]) > 6.0) | (np.abs(d[..., 0]) > 15.0)


def _mode(profile) -> str:
    space = profile.profile.xcolor_space.strip()
    modes = {"RGB": "RGB", "CMYK": "CMYK", "GRAY": "L"}
    if space not in modes:
        raise ValueError(f"cannot use this printer profile: its colour space is {space}")
    return modes[space]


def proof_view(display: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The picture with out-of-gamut areas painted magenta (display values)."""
    out = np.array(display, np.float32)
    out[mask] = (1.0, 0.0, 1.0)
    return out
