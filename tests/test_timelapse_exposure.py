"""Even light in a timelapse: rounded EXIF exposures, lights that pass through the frame,
automatic white balance that jumps, corrections that must not burn or over-lift, and the
before/after check of the rendered frames."""

import json
import shutil

import numpy as np
import pytest

from lumora.timelapse.deflicker import frame_brightness, smooth_curve
from lumora.timelapse.exposure import (
    burnt_share,
    checked_ev,
    exposure_check,
    limit_target,
    reference_mask,
    steady_brightness,
    white_steps,
)
from lumora.timelapse.holygrail import exposure_gains
from tests.synthetic import gradient_sky_scene, timelapse_sequence


def _stepless(n=60, rise=2.4, step=1 / 3, seed=0):
    """Aperture priority at dawn: the camera follows the light without steps, but writes
    its shutter time rounded to thirds of a stop."""
    rng = np.random.default_rng(seed)
    light = rise * np.linspace(0, 1, n)
    true_ev = 10 + light
    noted = 10 + np.round(light / step) * step
    b = -5 + light - (true_ev - 10) + rng.normal(0, 0.002, n)
    return b, noted, true_ev


# ---- EXIF exposure against the pixels ---------------------------------------------------------

def test_rounded_exposures_are_recognised_and_become_a_ramp():
    b, noted, true_ev = _stepless()
    ev, rounded = checked_ev(b, noted)
    assert len(rounded) == 7
    assert np.abs(np.diff(ev)).max() < 0.08  # was 1/3
    assert np.abs(ev - true_ev).max() < 0.1


def test_rounded_exposures_do_not_become_waves_in_the_result():
    b, noted, _ = _stepless()
    ev, _ = checked_ev(b, noted)

    def waves(e):
        speed = np.diff(b + exposure_gains(b, e, window=11, keep=0.5))[6:-6]
        return speed.max() - speed.min()

    assert waves(ev) < 0.4 * waves(noted)


def test_real_exposure_steps_stay_exactly_as_noted():
    frames, ev, _ = timelapse_sequence(jitter_px=0, flicker_ev=0.08)
    out, rounded = checked_ev(frame_brightness(frames), ev)
    assert rounded == []
    np.testing.assert_array_equal(out, ev)


def test_one_real_step_among_rounded_ones():
    b, noted, _ = _stepless()
    b[30:] -= 1.0
    noted = noted.copy()
    noted[30:] += 1.0
    ev, rounded = checked_ev(b, noted)
    assert 30 not in rounded and len(rounded) >= 5
    assert ev[30] - ev[29] == pytest.approx(1.0, abs=0.1)


def test_checked_ev_without_steps_or_with_two_frames():
    ev, rounded = checked_ev(np.zeros(5), np.full(5, 9.0))
    assert rounded == [] and np.all(ev == 9.0)
    ev, _ = checked_ev(np.zeros(2), np.array([9.0, 9.33]))
    assert np.isfinite(ev).all()


# ---- lights that pass through ------------------------------------------------------------------

def _passing_light(n=30, at=range(12, 16)):
    base = gradient_sky_scene(72, 96)
    frames = []
    for i in range(n):
        f = base.copy()
        if i in at:  # a car lights up a third of the frame
            f[40:, 20:80] = f[40:, 20:80] * 12 + 0.3
        frames.append(f.astype(np.float32))
    return frames


def test_a_passing_light_causes_no_dip():
    frames = _passing_light()
    gains = exposure_gains(steady_brightness(frames), None, window=9)
    assert np.abs(gains).max() < 0.02
    old = exposure_gains(frame_brightness(frames), None, window=9)
    assert np.abs(old).max() > 5 * max(np.abs(gains).max(), 1e-3)


def test_steady_brightness_still_sees_flicker_and_slow_change():
    rng = np.random.default_rng(1)
    true = np.linspace(0, -2, 40) + rng.normal(0, 0.15, 40)
    base = gradient_sky_scene(72, 96)
    path = steady_brightness([(base * 2.0**g).astype(np.float32) for g in true])
    np.testing.assert_allclose(path - path[0], true - true[0], atol=0.02)


def test_reference_area_limits_the_measurement():
    frames = [np.full((40, 60, 3), 0.1, np.float32) for _ in range(6)]
    for i, f in enumerate(frames):
        f[20:] *= 1 + i  # only the lower half changes, a lot
    mask = reference_mask((40, 60), [0.0, 0.0, 1.0, 0.45])
    assert mask.sum() == 60 * 18
    assert np.ptp(steady_brightness(frames, mask)) == pytest.approx(0, abs=1e-6)
    assert np.ptp(frame_brightness(frames, mask, device="cpu")) == pytest.approx(0, abs=1e-6)


# ---- limits ------------------------------------------------------------------------------------

def test_a_correction_does_not_push_highlights_over_white():
    b = np.full(30, -3.0)
    high = np.full(30, -0.3)
    out = limit_target(b + 1.0, b, high, window=7)
    assert (high + (out - b)).max() <= 0.0
    assert (out >= b - 1e-9).all()  # protecting never darkens below the captured level


def test_limits_leave_a_harmless_target_alone_and_do_not_jump():
    b = np.linspace(-3, -4, 40)
    high = b + 2.0
    np.testing.assert_array_equal(limit_target(b + 0.5, b, high, 9), b + 0.5)
    high = high + np.linspace(0, 2.5, 40)
    high[20] = 0.0  # a lamp for one frame
    assert np.abs(np.diff(limit_target(b + 0.8, b, high, 9), 2)).max() < 0.06


def test_a_dark_frame_is_lifted_by_two_stops_at_most():
    b = np.full(20, -9.0)
    assert (limit_target(b + 5, b, b + 3, 5) - b).max() == pytest.approx(2.0)


# ---- white balance -----------------------------------------------------------------------------

def test_white_steps():
    assert white_steps([(6277.0, 13.7)] * 3 + [(6043.0, 14.8)] * 3) == [3]
    assert white_steps([(6277.0, 13.7), (6278.0, 13.72)]) == []
    assert white_steps([(6277.0, 13.7), None]) == []


# ---- the check of what was rendered --------------------------------------------------------------

def test_burnt_share():
    img = np.full((10, 10, 3), 0.2, np.float32)
    img[:2, :, 0] = 1.0
    assert burnt_share(img) == pytest.approx(0.2)


def test_exposure_check_names_frames():
    n = 20
    before = np.zeros(n)
    before[10] = 0.4
    src = np.zeros(n)
    src[3:6] = 0.02
    out = src.copy()
    out[15] = 0.05
    dark = np.zeros(n)
    dark[0] = 0.3
    rep = exposure_check(before, np.zeros(n), src, out, dark)
    assert rep["largest_jump_ev"]["before"] == pytest.approx(0.4)
    assert rep["largest_jump_ev"]["after"] == 0
    text = " ".join(rep["warnings"])
    assert "3-5" in text and "already" in text
    assert "15" in text and "burnt out by the edit" in text
    assert "black" in text


# ---- plan, request and tools ---------------------------------------------------------------------

def test_plans_made_before_keep_their_meaning():
    from lumora.ai.timelapse import TimelapsePlan

    p = TimelapsePlan(keyframes=[0])
    assert (p.ignore_passing_lights, p.smooth_white_balance, p.limit_corrections) \
        == (False, False, False)
    assert p.reference_area is None


def test_request_reports_rounded_exposures_and_white_steps():
    from lumora.ai.timelapse import TIMELAPSE_TASK, build_timelapse_request

    base = gradient_sky_scene(72, 96)
    b, noted, _ = _stepless(n=40)
    frames = [(base * 2.0 ** (x + 5)).astype(np.float32) for x in b]
    whites = [(5000.0, 5.0)] * 20 + [(5600.0, 8.0)] * 20
    req = build_timelapse_request(frames, list(noted), whites=whites)
    assert req.exposure_steps == 0 and req.rounded_exposure_steps == 7
    assert req.white_balance_steps == 1
    plan = TIMELAPSE_TASK.fallback(req)
    assert plan.smooth_white_balance and plan.ignore_passing_lights and plan.limit_corrections
    steady = build_timelapse_request(frames, list(noted))
    assert not TIMELAPSE_TASK.fallback(steady).smooth_white_balance


@pytest.mark.parametrize("area", [[0.5, 0, 0.4, 1], [0, 0, 1.2, 1], [0, 0, 1]])
def test_reference_area_is_checked(area):
    from lumora.ai.task import TaskError
    from lumora.ai.timelapse import TIMELAPSE_TASK, build_timelapse_request

    frames, ev, _ = timelapse_sequence(n=6)
    req = build_timelapse_request(frames, list(ev))
    with pytest.raises(TaskError, match="reference_area"):
        TIMELAPSE_TASK.parse(req, json.dumps({"keyframes": [0], "reference_area": area}))


def _awb_files(tmp_path, monkeypatch, n=12):
    """A steady scene whose camera changed its automatic white balance half way."""
    from lumora.core import raw
    from lumora.core.color import apply_matrix, white_balance_matrix
    from lumora.core.io import write_linear_tiff

    base = gradient_sky_scene(72, 96) * 0.5
    whites = [(5000.0, 5.0)] * (n // 2) + [(5900.0, 12.0)] * (n - n // 2)
    files, exif = [], {}
    for i, w in enumerate(whites):
        img = np.maximum(apply_matrix(base, white_balance_matrix(whites[0], w)), 0)
        p = write_linear_tiff(img.astype(np.float32), tmp_path / f"w{i:02d}.tif")
        files.append(str(p))
        exif[str(p)] = {"as_shot_temperature_k": w[0], "as_shot_tint": w[1]}
    plain = raw.load

    def load(path, *a, **kw):
        f = plain(path, *a, **kw)
        f.exif.update(exif.get(str(path), {}))
        return f

    monkeypatch.setattr(raw, "load", load)
    return files


def _colour_jump(folder):
    from lumora.core.io import read_image

    c = []
    for p in sorted(folder.glob("0*.tif")):
        d = read_image(p).data
        c.append(np.log2(d[..., 2].mean() / d[..., 0].mean()))
    return float(np.abs(np.diff(c)).max())


def test_render_smooths_white_balance_between_keyframes(tmp_path, monkeypatch):
    from lumora.agent.tools import run_tool

    files = _awb_files(tmp_path, monkeypatch)
    plan = {"keyframes": [0, 11], "deflicker_window": 5}
    jumps = {}
    for on in (False, True):
        out = tmp_path / f"r{on}"
        res = run_tool("render_timelapse", {
            "files": files, "output_dir": str(out), "preview": None,
            "plan": {**plan, "smooth_white_balance": on}})
        assert res["frames"] == 12
        jumps[on] = _colour_jump(out)
    assert jumps[True] < 0.2 * jumps[False]


def test_render_returns_the_check_and_the_rule_plan_uses_it(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff

    frames = _passing_light(n=12, at=range(5, 7))
    files = [str(write_linear_tiff(f, tmp_path / f"c{i:02d}.tif")) for i, f in enumerate(frames)]
    out = tmp_path / "r"
    res = run_tool("render_timelapse", {"files": files, "output_dir": str(out)})
    chk = res["exposure"]
    assert set(chk) >= {"largest_jump_ev", "flicker_ev", "warnings", "chart_path", "data_path"}
    assert chk["largest_jump_ev"]["after"] < 0.05
    data = json.loads(open(chk["data_path"], encoding="utf-8").read())
    assert len(data["before_log2"]) == len(data["after_log2"]) == len(data["gain_ev"]) == 12
    assert shutil.os.path.getsize(chk["chart_path"]) > 1000


def test_smooth_curve_keeps_a_ramp():
    """The slow change of light has to survive the smoothing."""
    ramp = np.linspace(0, 3, 50)
    np.testing.assert_allclose(smooth_curve(ramp, 9)[4:-4], ramp[4:-4], atol=1e-9)


# ---- the finished video ----------------------------------------------------------------------

def test_video_facts_come_from_the_file():
    from lumora.timelapse.render import parse_probe

    text = ("  Duration: 00:01:05.20, start: 0.000000, bitrate: 11362 kb/s\n"
            "  Stream #0:0[0x1](und): Video: hevc (Main 10) (hvc1 / 0x31637668), "
            "yuv420p10le(tv, bt709/unknown/unknown, progressive), 3840x2560 [SAR 1:1 DAR 3:2], "
            "11295 kb/s, 25 fps, 25 tbr, 12800 tbn (default)\n")
    assert parse_probe(text) == {"width": 3840, "height": 2560, "fps": 25.0, "codec": "hevc",
                                 "pixel_format": "yuv420p10le", "seconds": 65.2}
    prores = ("  Duration: 00:00:05.42, start: 0.0\n  Stream #0:0: Video: prores (HQ) "
              "(apch / 0x68637061), yuv422p10le(progressive), 1920x1080, 23.98 fps, 24k tbn")
    assert parse_probe(prores)["fps"] == 23.98
    assert parse_probe("no such file") is None


def test_render_measures_the_reference_area(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff

    files = []
    for i in range(6):
        f = np.full((400, 600, 3), 0.1, np.float32)
        f[200:] *= 1 + 0.3 * i
        files.append(str(write_linear_tiff(f, tmp_path / f"a{i}.tif")))
    res = run_tool("render_timelapse", {
        "files": files, "output_dir": str(tmp_path / "r"), "preview": None,
        "plan": {"keyframes": [0], "ignore_passing_lights": True, "deflicker_window": 3,
                 "reference_area": [0, 0, 1, 0.45]}})
    data = json.loads(open(res["exposure"]["data_path"], encoding="utf-8").read())
    assert max(np.abs(data["gain_ev"])) < 1e-3
    assert res["exposure"]["largest_jump_ev"]["after"] < 0.01


def test_check_says_when_the_whole_result_is_dark():
    z = np.zeros(5)
    rep = exposure_check(z, z, z, z, z, brightest=np.full(5, 0.55))
    assert any("underexposed" in w and "55%" in w for w in rep["warnings"])
    assert rep["brightest"] == 0.55
    fine = exposure_check(z, z, z, z, z, brightest=np.array([0.5, 0.6, 0.7, 0.8, 0.9]))
    assert fine["warnings"] == []


@pytest.mark.parametrize("plan", [{}, {"ignore_passing_lights": True, "limit_corrections": True}])
def test_render_opens_the_compute_device_once(tmp_path, monkeypatch, plan):
    from lumora.accel.render_context import RenderContext
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff

    frames = _passing_light(n=4, at=[])
    files = [str(write_linear_tiff(f, tmp_path / f"d{i}.tif")) for i, f in enumerate(frames)]
    opened = []
    init = RenderContext.__init__

    def track(self, device=None):
        init(self, device)
        opened.append(self.device)

    monkeypatch.setattr(RenderContext, "__init__", track)
    run_tool("render_timelapse", {"files": files, "output_dir": str(tmp_path / "r"),
                                  "device": "cpu", "plan": {"keyframes": [0], **plan}})
    assert opened == ["cpu"]
