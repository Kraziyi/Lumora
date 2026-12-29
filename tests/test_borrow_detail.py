"""The light of one frame, the detail of the whole burst."""

import json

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
from lumora.multi.borrow_detail import borrow_detail
from tests.synthetic import detail_scene, lamp_burst


def _err(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _broad(x):
    return cv2.GaussianBlur(x, (0, 0), 12)


def test_the_light_stays_and_the_noise_goes():
    noisy, clean, _ = lamp_burst(24)
    for i in (3, 11):
        out, info = borrow_detail(noisy, [i])
        assert _err(out, clean[i]) < _err(noisy[i], clean[i]) / 2
        ratio = _broad(out) / _broad(clean[i])
        assert 0.97 < ratio.min() and ratio.max() < 1.03
        assert info["noise_lowered"] > 2


def test_an_average_would_lose_the_light():
    """What the plain mean cannot do: it has the detail of all frames but nobody's light."""
    noisy, clean, _ = lamp_burst(24)
    out, _ = borrow_detail(noisy, [5])
    mean = np.mean(noisy, axis=0)
    assert _err(out, clean[5]) < 0.25 * _err(mean, clean[5])


def test_fine_detail_is_real_not_smoothed_away():
    noisy, clean, _ = lamp_burst(24)
    out, _ = borrow_detail(noisy, [3])
    fine = lambda x: (x - cv2.GaussianBlur(x, (0, 0), 2)).ravel()  # noqa: E731
    best_blur = min(_err(cv2.GaussianBlur(noisy[3], (0, 0), s), clean[3])
                    for s in (.4, .6, .8, 1, 1.5, 2))
    assert _err(out, clean[3]) < best_blur
    assert np.corrcoef(fine(out), fine(clean[3]))[0, 1] > \
        np.corrcoef(fine(noisy[3]), fine(clean[3]))[0, 1] + 0.03


def test_the_light_of_several_frames_is_their_mean():
    noisy, clean, _ = lamp_burst(24, dark=range(8, 14))
    dark = list(range(8, 14))
    out, _ = borrow_detail(noisy, dark)
    want = np.mean([clean[i] for i in dark], axis=0)
    assert _err(out, want) < 0.7 * _err(np.mean([noisy[i] for i in dark], axis=0), want)
    assert abs(float(out.mean() / want.mean()) - 1) < 0.01


def test_a_person_in_the_chosen_frame_stays_solid():
    """Only one frame has the person there: the other frames' rock must not shine through."""
    noisy, clean, _ = lamp_burst(24, figure={3: (70, 120), 9: (60, 40), 10: (60, 60)})
    out, _ = borrow_detail(noisy, [3])
    body = (slice(74, 106), slice(123, 131))
    rock = float(clean[4][body].mean())
    assert abs(float(out[body].mean()) - 0.0015) < 0.05 * rock
    # and people of other frames do not appear
    assert abs(float(out[64:96, 43:51].mean() / clean[3][64:96, 43:51].mean()) - 1) < 0.05


def test_a_faint_beam_in_the_chosen_frame_is_not_lost():
    """Too weak for any single patch, but a clear shape: it comes from the frame itself."""
    noisy, clean, _ = lamp_burst(24)
    beam = np.zeros((160, 240), np.uint8)
    cv2.line(beam, (20, 20), (220, 60), 1, 5)
    add = 0.0011 * cv2.GaussianBlur(beam.astype(np.float32), (0, 0), 1.5)[..., None]
    noisy[3] = noisy[3] + add
    out, info = borrow_detail(noisy, [3])
    on = beam > 0
    kept = float((out - clean[3])[on].mean() / add[..., 0][on].mean())
    assert kept > 0.8
    assert info["noise_lowered"] > 2


def test_stuck_pixels_do_not_become_detail():
    noisy, clean, _ = lamp_burst(24)
    rng = np.random.default_rng(1)
    ys, xs, cs = rng.integers(8, 152, 60), rng.integers(8, 232, 60), rng.integers(0, 3, 60)
    for f in noisy:
        f[ys, xs, cs] += 0.02
    out, info = borrow_detail(noisy, [3])
    assert info["stuck_pixels"] >= 50
    assert np.abs(out[ys, xs, cs] - clean[3][ys, xs, cs]).max() < 0.012
    assert borrow_detail(lamp_burst(24)[0], [3])[1]["stuck_pixels"] < 20


def test_clean_or_identical_frames_come_back_unchanged():
    _, clean, _ = lamp_burst(8)
    out, _ = borrow_detail(clean, [2])
    np.testing.assert_allclose(out, clean[2], atol=2e-4)
    same = [detail_scene(96, 130)] * 5
    np.testing.assert_allclose(borrow_detail(same, [0])[0], same[0], atol=1e-4)


def test_small_coloured_things_are_not_taken_for_stuck_pixels():
    from tests.synthetic import color_checker, landscape_scene

    for scene in (np.asarray(color_checker(24), np.float32), landscape_scene(200, 300)[0]):
        out, info = borrow_detail([scene] * 5, [0])
        assert info["stuck_pixels"] == 0
        np.testing.assert_allclose(out, scene, rtol=2.5e-3, atol=2e-4)  # 0.004 EV


def test_result_does_not_depend_on_the_strips():
    noisy, _, _ = lamp_burst(8, h=150, w=130)
    a, _ = borrow_detail(noisy, [1], rows=40, workers=1)
    b, _ = borrow_detail(noisy, [1], rows=150, workers=4)
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_half_floats_and_small_pictures_work():
    noisy, _, _ = lamp_burst(6, h=30, w=26)
    out, _ = borrow_detail([f.astype(np.float16) for f in noisy], [0])
    assert out.shape == (30, 26, 3) and out.dtype == np.float32
    assert np.isfinite(out).all() and out.min() >= 0


@pytest.mark.parametrize("light", [[], [99], [-1]])
def test_unusable_light_is_refused(light):
    with pytest.raises(ValueError):
        borrow_detail(lamp_burst(4, h=60, w=60)[0], light)


# ---- as a source of the frame blend --------------------------------------------------------

def _request(frames):
    return build_frame_blend_request(frames)


def test_plan_takes_the_light_of_a_frame():
    noisy, _, _ = lamp_burst(6)
    req = _request([np.clip(f * 6, 0, 1) for f in noisy])
    plan = FRAME_BLEND_TASK.parse(req, json.dumps(
        {"base": 2, "areas": [{"area": "all", "source": {"light": 2}},
                              {"area": [[0.5, 0.4], [0.6, 0.4], [0.6, 0.7]], "source": 2}]}))
    assert plan.areas[0].source.light == [2]
    assert plan.areas[1].source == 2


@pytest.mark.parametrize("bad", [
    {"base": 0, "areas": [{"area": "all", "source": {"light": [9]}}]},
    {"base": 0, "areas": [{"area": "all", "source": {"light": []}}]},
    {"base": 0, "areas": [{"area": "all", "source": {"light": [1]}}], "exclude": [1]},
    {"base": 0, "areas": [{"area": "all", "source": {"light": [0]}}], "exclude": [2, 3, 4, 5]},
])
def test_unusable_light_plans_are_refused(bad):
    req = _request([np.clip(f * 6, 0, 1) for f in lamp_burst(6)[0]])
    with pytest.raises(TaskError):
        FRAME_BLEND_TASK.parse(req, json.dumps(bad))


def test_blend_uses_the_light_and_keeps_the_person_whole():
    noisy, clean, _ = lamp_burst(20, figure={3: (70, 120)}, dark=(7, 8, 9))
    area = [(118 / 240, 68 / 160), (136 / 240, 68 / 160), (136 / 240, 112 / 160),
            (118 / 240, 112 / 160)]
    plan = FrameBlendPlan(base=3, exclude=[0], areas=[
        BlendArea(area="all", source={"light": [7, 8, 9]}), BlendArea(area=area, source=3)])
    res = execute_frame_blend(noisy, plan)
    assert res["combined"] == 19
    dark = np.mean([clean[i] for i in (7, 8, 9)], axis=0)
    out = res["image"]
    assert abs(float(out[:50].mean() / dark[:50].mean()) - 1) < 0.02
    np.testing.assert_allclose(out[80:100, 124:130],
                               np.maximum(noisy[3][80:100, 124:130], 0), atol=1e-6)
    assert res["borrowed"][0]["light"] == [7, 8, 9]


def test_golden_borrow_detail():
    from tests.golden.harness import Tolerance, assert_golden

    noisy, _, _ = lamp_burst(12, h=80, w=120, figure={3: (30, 60)})
    assert_golden("borrow_detail", borrow_detail(noisy, [3])[0],
                  Tolerance(max_abs=2e-3, mean_abs=1e-4, min_psnr_db=50))
