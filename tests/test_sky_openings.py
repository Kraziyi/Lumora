"""Sky seen through an arch or behind a steep rock: found by where stars move, used by the
star trails; skies with too few stars keep the per-column horizon. Also the turned angle."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from lumora.multi.astro_stack import sky_mask_from_motion
from lumora.multi.sky_openings import sky_mask_from_stars
from tests.synthetic import night_arch, night_sequence


@pytest.fixture(scope="module")
def arch():
    return night_arch()


def _wrong(mask, truth):
    return float(((mask > 0.5) != (truth > 0.5)).mean())


def test_sky_through_an_opening_is_found(arch):
    frames, truth = arch
    old = sky_mask_from_motion(frames)
    new = sky_mask_from_stars(frames, old)
    assert _wrong(old, truth) > 0.05  # one horizon per column cannot show an opening
    assert new is not None and new.shape == truth.shape and new.dtype == np.float32
    assert _wrong(new, truth) < 0.01
    assert new[168, 128] > 0.99 and new[120, 128] < 0.01  # the opening, the rock above it


def test_half_floats_and_repeats_give_the_same_mask(arch):
    frames, _ = arch
    old = sky_mask_from_motion(frames)
    a = sky_mask_from_stars(frames, old)
    np.testing.assert_array_equal(a, sky_mask_from_stars(frames, old))
    b = sky_mask_from_stars([f.astype(np.float16) for f in frames], old)
    assert _wrong(a, b) < 0.003


@pytest.mark.parametrize("kw", [
    {"n": 6, "n_stars": 60, "rot_deg": 0.0, "shift": (4.0, 2.0), "noise": 0.002, "fwhm": 2.0},
    {"n": 8}, {"n": 6, "h": 240, "w": 320, "n_stars": 200}, {"n": 6, "horizon": False}])
def test_too_few_stars_to_tell_keeps_the_old_horizon(kw):
    frames, _ = night_sequence(**kw)
    assert sky_mask_from_stars(frames, sky_mask_from_motion(frames)) is None


def test_a_cloud_bank_without_stars_is_not_called_ground(arch):
    """The stars cannot prove that a starless part above the horizon is rock when it is large."""
    frames, _ = night_arch(seed=3)
    for f in frames:
        f[:100, :220] = 0.05  # flat cloud over most of the sky
    old = np.zeros(frames[0].shape[:2], np.float32)
    old[:108] = 1
    assert sky_mask_from_stars(frames, old) is None


def test_two_frames_cannot_tell(arch):
    frames, _ = arch
    assert sky_mask_from_stars(frames[:2], sky_mask_from_motion(frames[:2])) is None


def test_trails_show_in_the_opening_and_not_on_the_rock(arch):
    from lumora.ai.star_trails import (
        STAR_TRAILS_TASK,
        StarTrailsPlan,
        build_star_trails_request,
        execute_star_trails,
    )

    frames, truth = arch
    req = build_star_trails_request(frames)
    assert req.sky_by_stars and abs(req.sky_pct - truth.mean() * 100) < 2
    plan = STAR_TRAILS_TASK.fallback(req)
    assert plan.sky == "stars"
    out = execute_star_trails(frames, plan)["composite"]
    opening, rock = (slice(150, 186), slice(105, 150)), (slice(112, 128), slice(100, 160))
    assert out[opening].std() > 5 * np.median(frames, axis=0)[opening].std()
    np.testing.assert_allclose(out[rock].mean((0, 1)), np.mean(frames, 0)[rock].mean((0, 1)),
                               rtol=0.03)
    # the per-column horizon stays available
    old = execute_star_trails(frames, StarTrailsPlan(sky="horizon"))["composite"]
    assert np.abs(old - out).max() > 0.05


def test_request_without_dense_stars_plans_the_horizon():
    from lumora.ai.star_trails import STAR_TRAILS_TASK, build_star_trails_request

    req = build_star_trails_request(night_sequence(n=6)[0])
    assert not req.sky_by_stars
    assert STAR_TRAILS_TASK.fallback(req).sky == "horizon"


# ---- turned angle ---------------------------------------------------------------------------

def _exif(n=5, step=60, exposure=30.0):
    t0 = datetime(2026, 1, 1, 23, 58)
    return [{"captured_at": t0 + timedelta(seconds=step * i), "exposure_time": exposure}
            for i in range(n)]


def test_turned_angle_from_capture_times():
    from lumora.multi.startrail import turned_angle

    arc = turned_angle(_exif(61))  # one hour and the last exposure, over midnight
    assert arc["hours"] == pytest.approx(1 + 30 / 3600, abs=0.01)
    assert arc["degrees"] == pytest.approx(15.17, abs=0.02)


@pytest.mark.parametrize("exif", [[], [{}, {}], [{"captured_at": None}],
                                  _exif(3) + [{"exposure_time": 30.0}]])
def test_no_angle_without_every_capture_time(exif):
    from lumora.multi.startrail import turned_angle

    assert turned_angle(exif) is None


def test_target_angle_tells_the_shooting_time():
    from lumora.multi.startrail import hours_for_angle

    assert hours_for_angle(110) == pytest.approx(7.31, abs=0.01)
    assert hours_for_angle(360) == pytest.approx(23.93, abs=0.01)


def test_tools_report_the_angle(tmp_path, monkeypatch):
    """Capture times reach the request and the result; the plan's dropped ends do not count."""
    from lumora.agent import tools, tools_astro
    from lumora.core.io import write_linear_tiff

    files = [str(write_linear_tiff(f, tmp_path / f"a{i}.tif"))
             for i, f in enumerate(night_sequence(n=5)[0])]
    small = tools_astro._small_sequence

    def with_times(paths, max_side=512):
        frames, meta = small(paths, max_side=max_side)
        for m, e in zip(meta, _exif(len(meta)), strict=True):
            m.exif = {**m.exif, **e}
        return frames, meta

    monkeypatch.setattr(tools_astro, "_small_sequence", with_times)
    out = str(tmp_path / "o.tif")
    res = tools.run_tool("stack_star_trails", {
        "files": files, "output_path": out, "plan": {"exclude": [4]}, "target_degrees": 110})
    assert res["turned"]["degrees"] == pytest.approx((3 * 60 + 30) / 3600 * 15.041, abs=0.01)
    assert res["turned"]["hours_for_target"] == pytest.approx(7.31, abs=0.01)
