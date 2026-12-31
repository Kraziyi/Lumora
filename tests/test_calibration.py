"""Dark and flat frames, applied to the sensor data of synthetic RAWs before demosaicing."""

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.core.color import REC2020_TO_XYZ, luminance
from tests.synthetic import write_synthetic_dng

pytest.importorskip("rawpy")

CAM = np.linalg.inv(REC2020_TO_XYZ)
H, W = 96, 144
SHOT = {"exposure_time": 60.0, "f_number": 2.8, "iso": 1600, "focal_length": 20.0}


class Sensor:
    """A sensor with dark current, amplifier glow and hot pixels behind a lens with corner
    shading and a dust speck."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / ((H / 2) ** 2 + (W / 2) ** 2)
        self.lens = 1 - 0.5 * r2
        self.lens *= 1 - 0.3 * np.exp(-((yy - 30) ** 2 + (xx - 100) ** 2) / 40)  # dust
        self.dark = 40 + 200 * np.exp(-(W - xx) / 15)  # counts in 60 s, glow at the right
        self.hot = np.zeros((H, W), bool)
        self.hot[rng.integers(4, H - 4, 40), rng.integers(4, W - 4, 40)] = True
        self.rng = rng

    def write(self, path, light, lens=True, dark=1.0, **exif):
        def counts(data):
            x = (data - 512) * (self.lens if lens else 1)
            x = x + dark * (self.dark + self.hot * 6000)
            return 512 + x + self.rng.normal(0, 3, x.shape)

        scene = np.full((H, W, 3), light, np.float32) if np.isscalar(light) else light
        write_synthetic_dng(path, scene @ REC2020_TO_XYZ.T, CAM, sensor=counts,
                            exif={**SHOT, **exif})
        return str(path)


@pytest.fixture(scope="module")
def shoot(tmp_path_factory):
    d, s = tmp_path_factory.mktemp("cal"), Sensor()
    scene = np.full((H, W, 3), 0.1, np.float32)
    scene[60:] = (0.06, 0.05, 0.03)
    return {"dir": d, "sensor": s, "scene": scene,
            "lights": [s.write(d / f"light{i}.dng", scene) for i in range(3)],
            "darks": [s.write(d / f"dark{i}.dng", 0.0) for i in range(6)],
            "flats": [s.write(d / f"flat{i}.dng", 0.5, dark=0, exposure_time=0.01, iso=100)
                      for i in range(6)]}


def _off(img, scene):
    """Relative error per pixel, one common brightness factor taken out, edges left out."""
    r = luminance(img)[4:-4, 4:-4] / luminance(scene)[4:-4, 4:-4]
    keep = np.ones(r.shape, bool)
    keep[50:62] = False  # demosaicing mixes the two halves there
    return np.abs(r / np.median(r) - 1)[keep]


def test_darks_and_flats_give_the_scene_back(shoot):
    from lumora.core.calibrate import Calibration
    from lumora.core.raw import load

    plain = load(shoot["lights"][0]).data
    cal = Calibration(shoot["darks"], shoot["flats"])
    fixed = load(shoot["lights"][0], calibration=cal).data
    assert np.percentile(_off(plain, shoot["scene"]), 95) > 0.2
    assert np.percentile(_off(fixed, shoot["scene"]), 95) < 0.03
    assert _off(plain, shoot["scene"]).max() > 1 > 0.1 > _off(fixed, shoot["scene"]).max()  # hot
    assert cal.report()["darks_used"] == 6 and cal.report()["flats_used"] == 6
    assert cal.report()["hot_pixels"] >= 35 and cal.warnings() == []


def test_flats_keep_the_colour_and_never_darken_white(shoot):
    from lumora.core.calibrate import Calibration
    from lumora.core.raw import load

    d, s = shoot["dir"], shoot["sensor"]
    warm = [s.write(d / f"warm{i}.dng", np.full((H, W, 3), (0.6, 0.4, 0.2), np.float32), dark=0)
            for i in range(4)]
    out = load(shoot["lights"][0], calibration=Calibration(shoot["darks"], warm)).data
    grey = out[10:40, 10:130].reshape(-1, 3).mean(axis=0)
    np.testing.assert_allclose(grey / grey[1], 1, atol=0.02)
    full = s.write(d / "white.dng", 1.3, lens=False)  # clipped everywhere
    out = load(full, calibration=Calibration(shoot["darks"], shoot["flats"])).data
    plain = load(full).data
    assert out.min() >= 0.99 * np.median(plain)


def test_the_glow_of_longer_darks_is_scaled(shoot):
    from lumora.core.calibrate import Calibration
    from lumora.core.raw import load

    d, s = shoot["dir"], shoot["sensor"]
    long = [s.write(d / f"long{i}.dng", 0.0, dark=4.0, exposure_time=120.0, iso=3200)
            for i in range(6)]
    cal = Calibration(long, shoot["flats"])
    got = load(shoot["lights"][0], calibration=cal).data
    own = load(shoot["lights"][0], calibration=Calibration(shoot["darks"],
                                                           shoot["flats"])).data
    np.testing.assert_allclose(got.mean(axis=(0, 1)), own.mean(axis=(0, 1)), rtol=0.01)
    np.testing.assert_allclose(luminance(got)[4:-4, -12:-4].mean(),  # where the glow is
                               luminance(own)[4:-4, -12:-4].mean(), rtol=0.03)
    assert "scaled" in " ".join(cal.warnings())


def test_frames_of_other_settings_are_not_used_and_said_so(shoot):
    from lumora.core.calibrate import Calibration
    from lumora.core.raw import load

    d, s = shoot["dir"], shoot["sensor"]
    short = [s.write(d / f"short{i}.dng", 0.0, dark=0.1, exposure_time=6.0) for i in range(3)]
    stopped = [s.write(d / f"stop{i}.dng", 0.5, dark=0, f_number=8.0) for i in range(3)]
    cal = Calibration(short, stopped)
    got, plain = (load(shoot["lights"][0], **k).data for k in ({"calibration": cal}, {}))
    changed = np.abs(got - plain).max(axis=2) > 1e-6
    near_hot = cv2.dilate(shoot["sensor"].hot.astype(np.uint8), np.ones((11, 11))) > 0
    assert changed.any() and not (changed & ~near_hot).any()  # hot pixels stay where they are
    assert luminance(got)[4:-4, 4:-4].max() < 0.5 * luminance(plain)[4:-4, 4:-4].max()
    said = " ".join(cal.warnings())
    assert "60 s" in said and "f/8" in said
    assert cal.report()["darks_used"] == 0
    # mixed sets: each light finds its own
    cal = Calibration(short + shoot["darks"], [])
    load(shoot["lights"][0], calibration=cal)
    assert cal.report()["darks_used"] == 6 and cal.warnings() == []


def test_unusable_frames_are_refused_clearly(shoot, tmp_path):
    from lumora.core.calibrate import Calibration
    from lumora.core.io import write_linear_tiff
    from lumora.core.raw import load

    d, s = shoot["dir"], shoot["sensor"]
    tif = str(write_linear_tiff(shoot["scene"], tmp_path / "a.tif"))
    with pytest.raises(ValueError, match="RAW"):
        load(tif, calibration=Calibration(shoot["darks"], []))
    with pytest.raises(ValueError, match="RAW"):
        Calibration([tif], [])
    blown = s.write(d / "blown.dng", 1.3, lens=False, dark=0)
    with pytest.raises(ValueError, match="overexposed"):
        load(shoot["lights"][0], calibration=Calibration([], [blown]))
    with pytest.raises(ValueError, match="light"):  # the lens cap was not on
        load(shoot["lights"][0], calibration=Calibration([shoot["lights"][1]], []))


def test_half_size_reads_are_calibrated_too(shoot):
    from lumora.core.calibrate import Calibration
    from lumora.core.raw import load

    out = load(shoot["lights"][0], half_size=True,
               calibration=Calibration(shoot["darks"], shoot["flats"])).data
    assert np.ptp(luminance(out)[3:27, 3:-3]) / np.median(luminance(out)[3:27]) < 0.08


@pytest.mark.parametrize("tool,plan", [
    ("stack_astro", {"method": "mean", "separate_ground": False}),
    ("merge_hdr", {"mode": "radiance", "reference": 0, "deghost": False}),
    ("stack_focus", {"reference": 0, "align": False})])
def test_the_stacking_tools_take_them(shoot, tmp_path, tool, plan):
    from lumora.core.raw import load

    args = {"files": shoot["lights"], "plan": plan, "preview": None,
            "calibration": {"darks": shoot["darks"], "flats": shoot["flats"]}}
    if tool == "merge_hdr":
        args |= {"exposures": [1.0, 1.0, 1.0], "align": False}
    res = run_tool(tool, {**args, "output_path": str(tmp_path / "o.tif")})
    assert not res.get("rejected"), res
    assert res["calibration"]["darks_used"] == 6 and res["calibration"]["flats_used"] == 6
    out = load(tmp_path / "o.tif").data
    assert np.percentile(_off(out, shoot["scene"]), 95) < 0.03
    bad = run_tool(tool, {**args, "calibration": {"darks": ["nowhere.dng"]},
                          "output_path": str(tmp_path / "p.tif")})
    assert bad["rejected"] and "nowhere.dng" in bad["reason"]


def test_a_prepared_request_remembers_them(shoot, tmp_path):
    cal = {"darks": shoot["darks"], "flats": shoot["flats"]}
    info = run_tool("prepare_focus", {"files": shoot["lights"], "calibration": cal})
    res = run_tool("stack_focus", {"request": info["request"], "align": False,
                                   "output_path": str(tmp_path / "o.tif")})
    assert res["calibration"]["darks_used"] == 6


def test_brackets_made_with_iso_or_aperture_are_understood():
    from lumora.core.frames import exif_exposures
    from lumora.core.image import Frame

    def frame(**exif):
        return Frame(np.zeros((2, 2, 3), np.float32), exif=exif)

    same = [frame(exposure_time=t, iso=100, f_number=8.0) for t in (1.0, 4.0)]
    assert exif_exposures(same) == [1.0, 4.0]
    iso = [frame(exposure_time=20.0, iso=i, f_number=2.8) for i in (800, 3200)]
    assert exif_exposures(iso) == pytest.approx([20.0, 80.0])
    stop = [frame(exposure_time=20.0, iso=800, f_number=n) for n in (2.0, 4.0)]
    assert exif_exposures(stop) == pytest.approx([20.0, 5.0])
    assert exif_exposures([frame(exposure_time=t) for t in (1.0, 2.0)]) == [1.0, 2.0]
