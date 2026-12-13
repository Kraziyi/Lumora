"""Input colour profiles: a JPEG/TIFF/PNG that embeds an ICC profile (Adobe RGB, Display P3,
ProPhoto, gray) is decoded with that profile into the working space, not assumed to be sRGB.
Pillow's LittleCMS is the independent reference."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest

from lumora.core.color import REC2020_TO_XYZ, SRGB_TO_XYZ, work_to_srgb
from lumora.core.image import linear_to_srgb

ImageCms = pytest.importorskip("PIL.ImageCms")
from PIL import Image  # noqa: E402

# Adobe RGB (1998): D65 primaries, gamma 563/256
ADOBE_XY = [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)]
P3_XY = [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)]


def _matrix(xy, white=(0.3127, 0.3290)):
    from lumora.core.color import xy_to_xyz

    m = np.stack([xy_to_xyz(*p) for p in xy], axis=1)
    s = np.linalg.solve(m, xy_to_xyz(*white))
    return m * s


def adobe_icc() -> bytes:
    from lumora.core.icc import curv_gamma, rgb_profile

    return rgb_profile("Adobe RGB (1998) test", _matrix(ADOBE_XY), curv_gamma(563 / 256))


def p3_icc() -> bytes:
    from lumora.core.icc import para_srgb, rgb_profile

    return rgb_profile("Display P3 test", _matrix(P3_XY), para_srgb())


# mid-saturation colours inside both gamuts
PATCHES = np.array([[[200, 60, 40], [120, 170, 110], [50, 80, 190], [128, 128, 128],
                     [235, 200, 120], [20, 20, 20]]], dtype=np.uint8)


def _lcms_to_srgb(rgb8: np.ndarray, icc: bytes) -> np.ndarray:
    src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    dst = ImageCms.createProfile("sRGB")
    im = ImageCms.profileToProfile(Image.fromarray(rgb8), src, dst,
                                   renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
    return np.asarray(im).astype(np.float64)


def _ours_to_srgb8(data: np.ndarray) -> np.ndarray:
    return np.clip(linear_to_srgb(work_to_srgb(data, gamut_map=False)), 0, 1) * 255


def _jpeg(path, rgb8, icc: bytes | None):
    from lumora.core.metadata import jpeg_add

    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 100])
    path.write_bytes(jpeg_add(enc.tobytes(), None, icc))
    return path


def _big(patches: np.ndarray, k: int = 16) -> np.ndarray:
    return np.repeat(np.repeat(patches, k, axis=0), k, axis=1)


def _centres(data: np.ndarray, k: int = 16) -> np.ndarray:
    return data[k // 2, k // 2::k]


def test_srgb_profile_reads_as_srgb():
    from lumora.core.icc import parse_profile
    from lumora.core.metadata import srgb_icc

    prof = parse_profile(srgb_icc())
    assert prof.is_srgb
    expect = np.linalg.inv(REC2020_TO_XYZ) @ SRGB_TO_XYZ
    assert np.allclose(prof.to_work, expect, atol=2e-3)


@pytest.mark.parametrize("make", [adobe_icc, p3_icc])
def test_profile_matches_littlecms(make):
    from lumora.core.icc import parse_profile

    icc = make()
    prof = parse_profile(icc)
    assert not prof.is_srgb
    ours = _ours_to_srgb8(prof.decode(PATCHES.astype(np.float32) / 255))[0]
    ref = _lcms_to_srgb(PATCHES, icc)[0]
    assert np.abs(ours - ref).max() <= 2.0, (ours, ref)


@pytest.mark.parametrize("fmt", ["jpg", "tif16", "png"])
def test_read_image_uses_embedded_profile(tmp_path, fmt):
    import tifffile

    from lumora.core.io import read_image

    icc = adobe_icc()
    rgb8 = _big(PATCHES)
    if fmt == "jpg":
        path = _jpeg(tmp_path / "a.jpg", rgb8, icc)
    elif fmt == "png":
        path = tmp_path / "a.png"
        Image.fromarray(rgb8).save(path, icc_profile=icc)
    else:
        path = tmp_path / "a.tif"
        tifffile.imwrite(path, rgb8.astype(np.uint16) * 257, photometric="rgb",
                         iccprofile=icc)
    got = _ours_to_srgb8(_centres(read_image(path).data))
    ref = _lcms_to_srgb(PATCHES, icc)[0]
    assert np.abs(got - ref).max() <= 3.0, (got, ref)
    # and it is not what reading the numbers as sRGB gives
    assert np.abs(got - PATCHES[0]).max() > 10


def test_untagged_and_srgb_tagged_files_are_unchanged(tmp_path):
    from lumora.core.io import read_image
    from lumora.core.metadata import srgb_icc

    rgb8 = _big(PATCHES)
    plain = read_image(_jpeg(tmp_path / "plain.jpg", rgb8, None)).data
    tagged = read_image(_jpeg(tmp_path / "srgb.jpg", rgb8, srgb_icc())).data
    assert np.abs(plain - tagged).max() < 2e-3


def test_unsupported_profile_falls_back_to_srgb_with_warning(tmp_path):
    from lumora.core.io import read_image

    rgb8 = _big(PATCHES)
    lut_only = bytes(ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes())
    with pytest.warns(UserWarning, match="colour profile"):
        got = read_image(_jpeg(tmp_path / "lab.jpg", rgb8, lut_only)).data
    plain = read_image(_jpeg(tmp_path / "plain.jpg", rgb8, None)).data
    assert np.abs(got - plain).max() < 1e-6


def test_profile_description_reaches_exif_summary(tmp_path):
    from lumora.core.io import read_image

    f = read_image(_jpeg(tmp_path / "a.jpg", _big(PATCHES), adobe_icc()))
    assert f.exif.get("color_profile") == "Adobe RGB (1998) test"
