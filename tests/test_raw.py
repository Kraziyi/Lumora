"""RAW decoding, metadata and base look, on synthetic DNG/CR3 containers (no real photos)."""

from pathlib import Path

import numpy as np
import pytest

from lumora.core.color import REC2020_TO_XYZ, SRGB_TO_XYZ, luminance, work_to_srgb
from lumora.core.exif import read_exif
from lumora.core.image import linear_to_srgb
from lumora.core.params import BaseParams, EditParams
from lumora.core.raw import RAW_SUFFIXES, is_raw, load
from lumora.single.render import render
from tests.synthetic import write_synthetic_cr3, write_synthetic_dng

D65 = np.array([0.95047, 1.0, 1.08883])
CAM_REC2020 = np.linalg.inv(REC2020_TO_XYZ)  # a "camera" whose native primaries are Rec.2020


def needs_rawpy():
    return pytest.importorskip("rawpy")


# ---- 1. formats and errors ------------------------------------------------------------

@pytest.mark.parametrize("name", ["a.3FR", "a.fff", "a.CR2", "a.cr3", "a.ARW", "a.nef",
                                  "a.dng", "a.RAF", "a.IIQ", "a.rw2", "a.orf"])
def test_raw_suffixes(name):
    assert is_raw(Path(name))


def test_hasselblad_in_suffixes():
    assert {".3fr", ".fff"} <= RAW_SUFFIXES


def test_missing_file_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "nope.jpg")


def test_unreadable_file_is_value_error(tmp_path):
    p = tmp_path / "notes.xyz"
    p.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="unsupported"):
        load(p)


# ---- 2. default crop ------------------------------------------------------------------

def test_dng_default_crop_removes_black_border(tmp_path):
    needs_rawpy()
    xyz = np.ones((48, 64, 3)) * D65 * 0.4
    p = tmp_path / "crop.dng"
    write_synthetic_dng(p, xyz, CAM_REC2020, crop=(4, 2, 52, 40))
    f = load(p)
    assert f.data.shape[:2] == (40, 52)
    # no black rows/columns survive on any edge
    assert f.data[:, -1].mean() > 0.1 and f.data[-1].mean() > 0.1
    assert f.data[:, 0].mean() > 0.1 and f.data[0].mean() > 0.1


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_crop_starts_where_the_camera_says(tmp_path, orientation, half):
    """The crop is counted from the sensor's edge, the decoded picture starts at its lit area.
    Mixing them up cut a strip off two sides of Canon photos and showed one on the others."""
    needs_rawpy()
    p = tmp_path / "canon.dng"
    write_synthetic_dng(p, np.ones((120, 160, 3)) * D65 * 0.4, CAM_REC2020,
                        active=(24, 12, 132, 104), crop=(6, 4, 120, 96), orientation=orientation)
    data = load(p, half_size=half).data
    size = (120, 96) if orientation in (6, 8) else (96, 120)
    assert data.shape[:2] == tuple(v // (2 if half else 1) for v in size)
    edges = [data[0], data[-1], data[:, 0], data[:, -1]]
    assert min(float(e.mean()) for e in edges) > 0.1  # nothing black came in
    old = load(p, half_size=half, old_area=True).data
    assert old.shape != data.shape or old[0].mean() < 0.01  # upside down: moved, same size


def test_old_edits_keep_the_crop_they_were_placed_on(tmp_path):
    """Spots and masks are positions on the frame: a moved frame would move them."""
    needs_rawpy()
    from lumora.ai.session import SESSION_VERSION, EditSession

    p = tmp_path / "canon.dng"
    write_synthetic_dng(p, np.ones((120, 160, 3)) * D65 * 0.4, CAM_REC2020,
                        active=(24, 12, 132, 104), crop=(6, 4, 120, 96))
    s = EditSession.open(p)
    s.tweak({"tone.exposure_ev": 0.2})
    assert s.frame().data.shape[:2] == (48, 60)
    f = s.save()
    f.write_text(f.read_text("utf-8").replace(SESSION_VERSION, "lumora.session/2"), "utf-8")
    old = EditSession.open(p)
    before = load(p, old_area=True).data.shape[:2]
    assert old.frame().data.shape == load(p, half_size=True, old_area=True).data.shape
    old.tweak({"tone.exposure_ev": 0.3})  # saved as the new version, still on the old crop
    again = EditSession.open(p)
    assert again.state.version == SESSION_VERSION
    assert again.export(tmp_path / "old.jpg")["size"] == [before[1], before[0]]


# ---- 3. CR3 metadata ---------------------------------------------------------------------

def test_cr3_exif(tmp_path):
    p = tmp_path / "IMG_0001.CR3"
    write_synthetic_cr3(p)
    ex = read_exif(p)
    assert ex["camera"] == "EOS R8" and ex["make"] == "Canon"
    assert ex["iso"] == 400
    assert abs(ex["exposure_time"] - 1 / 250) < 1e-9
    assert abs(ex["f_number"] - 5.6) < 1e-9
    assert ex["focal_length"] == 35
    assert ex["lens"].startswith("RF24-105")
    assert ex["captured_at"].year == 2026


# ---- 4. wide-gamut decode ---------------------------------------------------------------

def test_decode_keeps_out_of_srgb_colours(tmp_path):
    needs_rawpy()
    h, w = 32, 48
    # left: a Rec.2020 green / deep blue far outside sRGB; right: neutral grey
    xyz = np.ones((h, w, 3)) * D65 * 0.3
    xyz[:, :16] = REC2020_TO_XYZ @ np.array([0.02, 0.35, 0.02])
    xyz[:, 16:32] = REC2020_TO_XYZ @ np.array([0.02, 0.06, 0.40])
    p = tmp_path / "gamut.dng"
    write_synthetic_dng(p, xyz, CAM_REC2020)
    f = load(p)
    green = f.data[8:24, 4:12].reshape(-1, 3).mean(axis=0)
    blue = f.data[8:24, 20:28].reshape(-1, 3).mean(axis=0)
    # hue survives: in the working space these are still nearly pure primaries
    assert green[1] > 8 * green[0] and green[1] > 8 * green[2]
    assert blue[2] > 4 * blue[1] and blue[2] > 8 * blue[0]
    # and they really are outside sRGB (would have been clipped by an sRGB decode)
    raw_srgb = np.linalg.inv(SRGB_TO_XYZ) @ REC2020_TO_XYZ @ blue
    assert raw_srgb.min() < 0
    # export keeps the blue blue (no cyan shift): blue channel dominates after gamut mapping
    disp = work_to_srgb(blue[None, None])[0, 0]
    assert disp[2] > 2 * disp[1] and disp.min() >= 0


def test_as_shot_white_from_neutral(tmp_path):
    needs_rawpy()
    xyz = np.ones((32, 32, 3)) * D65 * 0.4  # LibRaw rejects very small images
    p = tmp_path / "wb.dng"
    write_synthetic_dng(p, xyz, CAM_REC2020, neutral=(1.0, 1.0, 1.0))
    k = load(p).exif["as_shot_temperature_k"]
    assert 6000 < k < 7000
    write_synthetic_dng(p, xyz, CAM_REC2020, neutral=(1.0, 0.9, 0.5))  # low blue: warm light
    assert load(p).exif["as_shot_temperature_k"] < 5000


# ---- 5. base look -------------------------------------------------------------------------

RAW_META = {"raw": True}


def test_base_look_only_for_raw(scene):
    assert np.allclose(render(scene, EditParams()), scene, atol=1e-4)
    assert np.allclose(render(scene, EditParams(), meta={"raw": False}), scene, atol=1e-4)
    linear = EditParams(base=BaseParams(profile="linear"))
    assert np.allclose(render(scene, linear, meta=RAW_META), scene, atol=1e-4)


def test_base_look_is_neutral_at_middle_grey_and_rolls_off_highlights():
    # No blanket brightening: exposure is decided per image (auto_tone), not by the base look.
    ramp = np.array([0.02, 0.09, 0.18, 0.5, 1.0, 2.0, 4.0], np.float32)
    img = np.repeat(ramp[None, :, None], 3, axis=2)
    out = render(img, EditParams(), meta=RAW_META)[0, :, 1]
    assert abs(np.log2(out[2] / 0.18)) < 0.1  # middle grey stays put (within 0.1 EV)
    assert np.all(np.diff(out) > 0)  # monotone
    assert out[4] < 1.0 and out[-1] <= 1.0  # sensor clip and above are rolled off, not clipped
    assert out[-2] - out[4] > 0.01  # gradation kept above the clip point


def test_baseline_exposure_from_metadata():
    img = np.full((4, 4, 3), 0.1, np.float32)
    a = render(img, EditParams(), meta={"raw": True})
    b = render(img, EditParams(), meta={"raw": True, "baseline_exposure_ev": 0.5})
    assert b.mean() > a.mean() * 1.15


def test_base_look_lerps_and_serialises():
    p = EditParams(base=BaseParams(profile="standard", baseline_exposure_ev=0.3))
    assert EditParams.model_validate_json(p.model_dump_json()) == p
    assert p.lerp(EditParams(), 0.25).base.profile == "standard"


def test_raw_end_to_end_is_displayable(tmp_path):
    needs_rawpy()
    xyz = np.ones((32, 32, 3)) * D65 * 0.18
    p = tmp_path / "grey.dng"
    write_synthetic_dng(p, xyz, CAM_REC2020)
    f = load(p)
    out = render(f.data, EditParams(), meta=f.exif)
    disp = linear_to_srgb(work_to_srgb(out))
    assert 0.25 < float(np.median(luminance(disp))) < 0.8
