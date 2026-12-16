"""Astro stacking: star detection and quality, sky registration, sky/ground masks,
separated stacking, the AI frame-selection decision and the tools."""

import json

import cv2
import numpy as np
import pytest

from lumora.multi.astro_stack import (
    detect_stars,
    register_sky,
    sky_mask_from_motion,
    stack_sky_and_ground,
    star_quality,
)
from tests.synthetic import night_sequence, star_field


def test_detect_stars_and_measure_fwhm():
    img = star_field(n=40, fwhm=3.0, seed=1)
    stars = detect_stars(img)
    assert 25 <= len(stars) <= 45
    q = star_quality(img)
    assert q["fwhm_px"] == pytest.approx(3.0, rel=0.2)
    assert q["elongation"] < 1.2


def test_star_quality_sees_trailing_and_clouds():
    img = star_field(n=40, fwhm=3.0, seed=1)
    k = np.zeros((1, 9), np.float32)
    k[0] = 1 / 9
    trailed = cv2.filter2D(img, -1, k)  # 9 px horizontal trail
    assert star_quality(trailed)["elongation"] > 1.8
    rng = np.random.default_rng(3)
    cloudy = cv2.GaussianBlur(img, (0, 0), 4) * 0.3 + 0.05
    cloudy = cloudy + rng.normal(0, 0.003, cloudy.shape[:2])[..., None].astype(np.float32)
    assert star_quality(cloudy)["stars"] < 0.5 * star_quality(img)["stars"]


def test_register_sky_recovers_rotation_and_shift():
    frames, mask = night_sequence(n=4, horizon=False, noise=0.002)
    warp = register_sky(frames[0], frames[3], mask)
    h, w = mask.shape
    aligned = cv2.warpAffine(frames[3], warp, (w, h), flags=cv2.INTER_LINEAR
                             | cv2.WARP_INVERSE_MAP)
    m = 20
    err = np.abs(aligned[m:-m, m:-m] - frames[0][m:-m, m:-m]).mean()
    raw = np.abs(frames[3][m:-m, m:-m] - frames[0][m:-m, m:-m]).mean()
    assert err < 0.35 * raw


def test_sky_mask_from_motion_matches_the_horizon():
    frames, truth = night_sequence(n=6)
    est = sky_mask_from_motion(frames) > 0.5
    inter = (est & (truth > 0.5)).sum()
    union = (est | (truth > 0.5)).sum()
    assert inter / union > 0.85


def test_stack_reduces_noise_keeps_stars_sharp_and_ground_still():
    frames, mask = night_sequence(n=8, noise=0.01)
    out = stack_sky_and_ground(frames, mask, ref_index=0)
    comp = out["composite"]
    sky_px = (mask > 0.5)
    sky_px[:15] = False  # stay away from the top edge (no data after rotation)
    single = frames[0][..., 1] - cv2.medianBlur(frames[0][..., 1], 5)
    stacked = comp[..., 1] - cv2.medianBlur(comp[..., 1], 5)
    def mad(a):
        return 1.4826 * np.median(np.abs(a - np.median(a)))

    assert mad(stacked[sky_px]) < 0.6 * mad(single[sky_px])
    q0, qs = star_quality(frames[0], mask), star_quality(comp, mask)
    assert qs["fwhm_px"] < 1.25 * q0["fwhm_px"]
    ground = mask < 0.5
    assert np.abs(out["ground"][ground].mean() - frames[0][ground].mean()) < 0.003


# ---- the AI decision ------------------------------------------------------------------------

def _bad_set():
    frames, mask = night_sequence(n=6, noise=0.004)
    rng = np.random.default_rng(5)
    cloud = cv2.GaussianBlur(frames[2], (0, 0), 4) * 0.3 + 0.03  # clouds: haze, few stars
    frames[2] = cloud + rng.normal(0, 0.004, cloud.shape[:2])[..., None].astype(np.float32)
    return frames, mask


def test_astro_request_measures_frames():
    from lumora.ai.astro import build_astro_request

    frames, _ = _bad_set()
    req = build_astro_request(frames)
    assert len(req.frames) == 6 and len(req.thumbnails) == 2  # contact sheet + mask overlay
    assert req.frames[2].stars < req.frames[0].stars
    assert 0.3 < req.sky_pct < 0.9 * 100


def test_astro_fallback_rejects_the_cloudy_frame():
    from lumora.ai.astro import ASTRO_TASK, build_astro_request

    frames, _ = _bad_set()
    plan = ASTRO_TASK.fallback(build_astro_request(frames))
    assert plan.exclude == [2] and plan.separate_ground and plan.reference != 2


@pytest.mark.parametrize("bad, msg", [
    ({"reference": 9}, "reference"),
    ({"reference": 0, "exclude": [0]}, "reference"),
    ({"reference": 0, "horizon": [[0.5, 0.5]]}, "horizon"),
    ({"reference": 0, "horizon": [[0.0, 0.5], [2.0, 0.5]]}, "horizon"),
])
def test_astro_check_rejects_unusable_plans(bad, msg):
    from lumora.ai.astro import ASTRO_TASK, build_astro_request
    from lumora.ai.task import TaskError

    frames, _ = night_sequence(n=4)
    with pytest.raises(TaskError, match=msg):
        ASTRO_TASK.parse(build_astro_request(frames), json.dumps(bad))


def test_horizon_polyline_becomes_a_sky_mask():
    from lumora.ai.astro import horizon_to_mask

    m = horizon_to_mask([[0, 0.25], [1, 0.75]], 40, 80)
    assert m[2, 2] == 1 and m[37, 2] == 0 and m[2, 77] == 1 and m[37, 77] == 0
    assert m[12, 40] == 1 and m[27, 40] == 0  # line passes y = 0.5 at x = 0.5


def test_astro_task_round_trips_through_a_request_folder(tmp_path):
    from lumora.ai import external
    from lumora.ai.astro import ASTRO_TASK, build_astro_request

    frames, _ = night_sequence(n=4)
    d = external.prepare(ASTRO_TASK, build_astro_request(frames), tmp_path)
    assert external.describe(d)["task"] == "astro_stack"
    _, _, out, _ = external.submit(d, {"reference": 1, "method": "median",
                                       "horizon": [[0, 0.6], [1, 0.6]]})
    assert out.method == "median" and out.horizon[0] == [0, 0.6]


# ---- tools ------------------------------------------------------------------------------------

@pytest.fixture
def night_files(tmp_path):
    from lumora.core.io import write_linear_tiff

    frames, _ = _bad_set()
    return [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]


def test_stack_astro_tool_with_rule_plan(night_files, tmp_path):
    from lumora.agent.tools import run_tool

    out = tmp_path / "stack.tif"
    res = run_tool("stack_astro", {"files": night_files, "output_path": str(out),
                                   "save_layers": True})
    assert res["decided_by"] == "rule" and res["plan"]["exclude"] == [2]
    assert out.exists() and (tmp_path / "stack_sky.tif").exists()
    assert (tmp_path / "stack_ground.tif").exists()
    # numbers for the AI (#73): one of the frames was rejected, stars stay round
    m = res["metrics"]
    assert m["merge"]["frames"] == len(night_files) and m["merge"]["rejected_pct"] > 0
    assert m["stars"]["stars"] > 0 and "fwhm_growth" in m["stars"]
    assert not any("elongated" in c for c in res["checks"]), res["checks"]


def test_prepare_then_stack_astro_with_an_ai_plan(night_files, tmp_path):
    from lumora.agent.tools import run_tool

    info = run_tool("prepare_astro_stack", {"files": night_files})
    assert info["task"] == "astro_stack" and len(info["images"]) == 2
    res = run_tool("stack_astro", {
        "request": info["request"], "decided_by": "claude-chat",
        "plan": {"reference": 0, "exclude": [2], "method": "median",
                 "horizon": [[0, 0.62], [1, 0.62]]},
        "output_path": str(tmp_path / "s.jpg")})
    assert res["decided_by"] == "claude-chat" and (tmp_path / "s.jpg").exists()
