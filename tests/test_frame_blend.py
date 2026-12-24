"""Several moments of one view in one picture (issue #129)."""

import cv2
import numpy as np
import pytest

from lumora.ai.frame_blend import (
    FRAME_BLEND_TASK,
    BlendArea,
    FrameBlendPlan,
    build_frame_blend_request,
    execute_frame_blend,
)
from lumora.ai.task import TaskError
from lumora.multi.frame_blend import DifferentView, align_to, combine, paste_area, reach_px
from tests.synthetic import detail_scene, landscape_scene


def _river(n=8, seed=0):
    """A still bank above moving water."""
    still = detail_scene(200, 300)
    rng = np.random.default_rng(seed)
    water = np.zeros((200, 300), np.float32)
    water[120:] = 1
    frames = []
    for _ in range(n):
        waves = 0.3 + 0.1 * cv2.GaussianBlur(rng.normal(0, 1, (200, 300)), (0, 0), 1.0)
        frames.append(np.where(water[..., None] > 0, waves[..., None], still).astype(np.float32))
    return frames, water


def _all(source, *areas, base=0, **kw):
    return FrameBlendPlan(base=base, areas=[BlendArea(area="all", source=source), *areas], **kw)


def test_mean_smooths_the_water_and_leaves_the_bank():
    frames, water = _river(8)
    var = []
    for n in (1, 2, 4, 8):
        out = execute_frame_blend(frames[:n], _all("mean") if n > 1 else FrameBlendPlan(base=0))
        img = out["image"]
        var.append(float(img[130:].var()))
        assert np.abs(img[:110] - frames[0][:110]).max() < 1e-3
    assert var == sorted(var, reverse=True)
    assert var[-1] < var[0] / 5


def test_max_keeps_trails_and_median_removes_passers_by():
    base = np.full((60, 200, 3), 0.1, np.float32)
    lights, people = [], []
    for i in range(5):
        a, b = base.copy(), base.copy()
        a[30:33, 40 * i:40 * i + 40] = 0.9
        b[20:50, 40 * i:40 * i + 20] = 0.6
        lights.append(a)
        people.append(b)
    assert combine(lights, "max")[31].min() == pytest.approx(0.9)
    np.testing.assert_allclose(combine(people, "median"), base)


def test_each_side_keeps_its_source_and_the_join_does_not_show():
    a = landscape_scene(240, 320)[0]
    b = (a * 1.25).astype(np.float32)
    m = np.zeros((240, 320), np.float32)
    m[:, 160:] = 1
    out = paste_area(a, b, m)
    r = reach_px(a.shape)
    assert r <= 16
    assert np.array_equal(out[:, :160 - r - 1], a[:, :160 - r - 1])
    assert np.array_equal(out[:, 160 + r + 1:], b[:, 160 + r + 1:])
    ratio = (out / np.maximum(a, 1e-4)).mean(axis=(0, 2))
    assert np.abs(np.diff(ratio)).max() < 0.4 * 0.25  # no step of the whole difference
    assert ratio.min() > 0.98 and ratio.max() < 1.27


def _stars_over_rock(turn, camera=0):
    """A starry sky moved by `turn` over a rock; a bumped `camera` moves both."""
    rng = np.random.default_rng(3)
    stars = np.zeros((520, 420), np.float32)
    stars[rng.integers(5, 515, 900), rng.integers(5, 415, 900)] = 0.3
    stars = cv2.GaussianBlur(stars, (0, 0), 0.7)  # small, as at the size compared
    rock = cv2.GaussianBlur(rng.uniform(-1, 1, (520, 420)).astype(np.float32), (0, 0), 2.0)
    rock = np.clip(0.02 + 0.15 * rock, 0.002, None)
    img = 0.01 + stars[40:440, 40 - turn - camera:340 - turn - camera]
    img[260:] = rock[300:440, 40 - camera:340 - camera]
    noise = rng.normal(0, 0.0004, img.shape + (3,))
    return (img[..., None] + noise).astype(np.float32)


def test_turning_stars_do_not_move_the_rock():
    base, later = _stars_over_rock(0), _stars_over_rock(9)
    out, info = align_to(base, later)
    assert info["moved_px"] == 0 and np.array_equal(out, later)


def test_a_bumped_camera_is_still_corrected_under_stars():
    """The rule above must not hide a real bump (between two frames the stars hardly turn)."""
    base, bumped = _stars_over_rock(0), _stars_over_rock(0, camera=6)
    assert align_to(base, bumped)[1]["moved_px"] == pytest.approx(6, abs=0.2)


def test_a_shifted_frame_is_moved_back_and_a_still_one_is_untouched():
    wide = detail_scene(200, 310)
    a, shifted = wide[:, 5:305], wide[:, :300]
    back, info = align_to(a, shifted)
    assert info["moved_px"] == pytest.approx(5, abs=0.1)
    assert np.abs(back - a)[10:-10, 15:-15].mean() < 0.01
    same, info = align_to(a, a * 1.4)
    assert info["moved_px"] == 0 and np.array_equal(same, (a * 1.4).astype(np.float32))


@pytest.mark.parametrize("size", [(160, 240), (200, 300), (600, 900)])
def test_similar_texture_is_not_the_same_view(size):
    with pytest.raises(DifferentView, match="same position"):
        align_to(detail_scene(*size), detail_scene(*size, seed=5))


def test_another_view_is_refused():
    with pytest.raises(DifferentView, match="same position"):
        align_to(detail_scene(200, 300, seed=1), landscape_scene(200, 300, seed=9)[0])


def _moments():
    """Three moments: dark, good land with a blown sky, and in between."""
    img, truth = landscape_scene(240, 320)
    return [np.clip(img * g, 0, 1.2).astype(np.float32) for g in (0.35, 3.0, 1.0)]


def test_rule_averages_one_light_and_splits_different_ones():
    req = build_frame_blend_request(_river(4)[0])
    plan = FRAME_BLEND_TASK.fallback(req)
    assert [a.source for a in plan.areas] == ["mean"] and plan.areas[0].area == "all"
    req = build_frame_blend_request(_moments())
    assert "sky" in req.areas
    plan = FRAME_BLEND_TASK.fallback(req)
    FRAME_BLEND_TASK.check(req, plan)
    land = [f.ground_luma for f in req.frames]
    assert plan.base == int(np.argmin(np.abs(np.array(land) - 0.46)))
    if plan.areas:
        assert plan.areas[0].area == "sky"
        assert req.frames[plan.areas[0].source].sky_clipped_pct <= 1


def test_sky_from_one_frame_land_from_another():
    frames = _moments()
    sky = np.zeros((240, 320), np.float32)
    sky[:100] = 1
    plan = FrameBlendPlan(base=1, areas=[BlendArea(area="sky", source=0)])
    out = execute_frame_blend(frames, plan, {"sky": sky})["image"]
    np.testing.assert_allclose(out[:80], frames[0][:80], atol=1e-6)
    np.testing.assert_allclose(out[120:], frames[1][120:], atol=1e-6)
    poly = FrameBlendPlan(base=1, areas=[BlendArea(
        area=[(0, 0), (1, 0), (1, 100 / 240), (0, 100 / 240)], source=0)])
    np.testing.assert_allclose(execute_frame_blend(frames, poly)["image"][:80], frames[0][:80],
                               atol=1e-6)


@pytest.mark.parametrize("bad", [
    {"base": 9}, {"base": 0, "areas": [{"area": "water", "source": 7}]},
    {"base": 0, "areas": [{"area": "lake", "source": 1}]},
    {"base": 0, "areas": [{"area": "all", "source": "mean"}], "exclude": [0, 1]},
    {"base": 0, "areas": [{"area": [[0, 0], [2, 0], [1, 1]], "source": 1}]}])
def test_unusable_plans_are_refused(bad):
    import json

    req = build_frame_blend_request(_moments())
    with pytest.raises(TaskError):
        FRAME_BLEND_TASK.parse(req, json.dumps(bad))


def test_tools_blend_and_record(tmp_path):
    from lumora.agent.tools import run_tool
    from tests.test_cull_workflow import write

    files = [str(write(tmp_path / f"w{i}.jpg", f, i)) for i, f in enumerate(_river(4)[0])]
    req = run_tool("prepare_frame_blend", {"files": files})
    assert req["task"] == "frame_blend" and '"seconds": 3.0' in req["message"]
    out = run_tool("blend_frames", {"request": req["request"], "output_path": str(
        tmp_path / "out.tif"), "plan": {"base": 0, "areas": [{"area": "all", "source": "mean"}]}})
    assert out["combined"] == 4 and (tmp_path / "out.tif").exists()
    other = str(write(tmp_path / "x.jpg", landscape_scene(200, 300, seed=9)[0], 9))
    bad = run_tool("blend_frames", {"files": [files[0], other], "output_path": str(
        tmp_path / "no.tif"), "plan": {"base": 0, "areas": [{"area": "all", "source": "mean"}]}})
    assert bad["rejected"] and "same position" in bad["reason"]
    assert not (tmp_path / "no.tif").exists()
