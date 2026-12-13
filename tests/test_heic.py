"""HEIC / HEIF / HIF input (phones, Canon HIF): 10-bit pixels, their colour profile, EXIF
and orientation, through the `heif` extra (pillow-heif)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

pillow_heif = pytest.importorskip("pillow_heif")
from PIL import Image  # noqa: E402

from lumora.core.io import read_image, to_display  # noqa: E402
from tests.test_icc import PATCHES, _lcms_to_srgb, _ours_to_srgb8, p3_icc  # noqa: E402


def _heic(path, rgb16: np.ndarray, icc: bytes | None = None, exif: bytes | None = None,
          nclx: dict | None = None):
    h, w = rgb16.shape[:2]
    img = pillow_heif.from_bytes(mode="RGB;16", size=(w, h),
                                 data=np.ascontiguousarray(rgb16, np.uint16).tobytes())
    if nclx:
        img.info["nclx_profile"] = nclx
    kw = {"quality": -1, "chroma": 444}
    if icc is not None:
        kw["icc_profile"] = icc
    if exif is not None:
        kw["exif"] = exif
    img.save(str(path), **kw)
    return path


def _big(p8: np.ndarray, k: int = 16) -> np.ndarray:
    return np.repeat(np.repeat(p8.astype(np.uint16) * 257, k, 0), k, 1)


def _exif(orientation: int = 1, gps: bool = False) -> bytes:
    ex = Image.Exif()
    ex[0x010F], ex[0x0110], ex[0x0112] = "Apple", "iPhone 15 Pro", orientation
    if gps:
        ex.get_ifd(0x8825).update({1: "N", 2: (47.0, 36.0, 0.0), 3: "W", 4: (122.0, 19.0, 0.0)})
    return ex.tobytes()


def test_display_p3_heic_is_read_with_its_profile(tmp_path):
    path = _heic(tmp_path / "p3.heic", _big(PATCHES), icc=p3_icc())
    got = _ours_to_srgb8(read_image(path).data[8, 8::16])
    ref = _lcms_to_srgb(PATCHES, p3_icc())[0]
    assert np.abs(got - ref).max() <= 3.0, (got, ref)


def test_untagged_heic_is_srgb_like_a_png(tmp_path):
    rgb16 = _big(PATCHES)
    heic = read_image(_heic(tmp_path / "a.heic", rgb16)).data
    png = tmp_path / "a.png"
    Image.fromarray((rgb16 // 257).astype(np.uint8)).save(png)
    assert np.abs(to_display(heic) - to_display(read_image(png).data)).max() <= 2 / 255


def test_ten_bit_precision_is_kept(tmp_path):
    ramp = np.linspace(0, 65535, 1024).astype(np.uint16)
    rgb16 = np.repeat(np.stack([ramp] * 3, axis=-1)[None], 8, axis=0)
    data = read_image(_heic(tmp_path / "ramp.hif", rgb16)).data
    assert len(np.unique(data[4, :, 1])) > 600


def test_orientation_applied_once(tmp_path):
    rgb16 = np.zeros((40, 80, 3), np.uint16)
    rgb16[:10, :10] = 65535
    path = _heic(tmp_path / "o.heic", rgb16, exif=_exif(orientation=6))
    pillow_heif.register_heif_opener()
    expect = Image.open(path)  # pillow-heif applies the rotation itself
    h, w = read_image(path).shape
    assert (w, h) == expect.size == (40, 80)


def test_exif_and_gps_are_read(tmp_path):
    from lumora.core.metadata import read_gps

    path = _heic(tmp_path / "g.heic", _big(PATCHES), exif=_exif(gps=True))
    f = read_image(path)
    assert f.exif.get("make") == "Apple" and f.exif.get("camera") == "iPhone 15 Pro"
    assert 2 in read_gps(path) and 4 in read_gps(path)


def test_hdr_pq_heif_is_refused_in_one_line(tmp_path):
    nclx = {"color_primaries": 9, "transfer_characteristics": 16, "matrix_coefficients": 9,
            "full_range_flag": 1}
    path = _heic(tmp_path / "pq.hif", _big(PATCHES), nclx=nclx)
    with pytest.raises(ValueError, match="PQ"):
        read_image(path)


def test_without_the_extra_the_error_says_how_to_install(tmp_path, monkeypatch):
    path = _heic(tmp_path / "x.heic", _big(PATCHES))
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    with pytest.raises(ImportError, match=r"lumora\[heif\]"):
        read_image(path)
