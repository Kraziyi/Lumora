"""Milky Way processing: robust sky gradient removal, star reduction, the milky_way_plan
decision and the tools."""

import json

import cv2
import numpy as np
import pytest

from lumora.single.gradient import remove_sky_gradient
from lumora.single.stars import reduce_stars, star_layer
from tests.synthetic import milky_way_scene


def _cell_medians(img, n=6):
    h, w = img.shape[:2]
    y = img.mean(axis=2)
    return np.array([np.median(y[i * h // n:(i + 1) * h // n, j * w // n:(j + 1) * w // n])
                     for i in range(n) for j in range(n)])


def test_robust_gradient_removal_flattens_sky_but_keeps_the_band():
    img, band, grad = milky_way_scene()
    out, bg = remove_sky_gradient(img)
    # the gradient's spread across the frame mostly gone
    before = np.ptp(_cell_medians(img - band))
    after = np.ptp(_cell_medians(out - band))
    assert after < 0.25 * before
    # the band survives: its contrast against the sky stays close to the truth
    on = band.mean(axis=2) > 0.6 * band.mean(axis=2).max()
    off = band.mean(axis=2) < 0.05 * band.mean(axis=2).max()
    truth = band.mean(axis=2)[on].mean()
    got = out.mean(axis=2)[on].mean() - np.median(out.mean(axis=2)[off])
    assert got > 0.7 * truth
    assert bg.shape == img.shape and (out >= 0).all()


def test_gradient_strength_measures_light_pollution():
    from lumora.single.gradient import gradient_strength

    img, _, _ = milky_way_scene()
    clean, _, _ = milky_way_scene(gradient=0.0)
    assert gradient_strength(img) > 3 * gradient_strength(clean)


def test_reduce_stars_shrinks_stars_and_keeps_the_band():
    img, band, _ = milky_way_scene(gradient=0.0)
    stars = star_layer(img)
    out = reduce_stars(img, amount=0.6)
    peaks = stars.mean(axis=2) > 0.05
    assert (img - out).mean(axis=2)[peaks].mean() > 0.4 * stars.mean(axis=2)[peaks].mean()
    no_star = cv2.dilate((stars.mean(axis=2) > 0.003).astype(np.uint8),
                         np.ones((7, 7), np.uint8)) == 0
    assert np.abs(out - img).mean(axis=2)[no_star].max() < 0.003
    np.testing.assert_array_equal(reduce_stars(img, 0.0), img)


# ---- the AI decision ------------------------------------------------------------------------

def test_milky_way_request_and_fallback():
    from lumora.ai.milky_way import MILKY_WAY_TASK, build_milky_way_request

    img, _, _ = milky_way_scene()
    req = build_milky_way_request(img)
    assert len(req.thumbnails) == 2  # stretched image + fitted background
    assert req.gradient_pct > 5 and req.stars > 50
    plan = MILKY_WAY_TASK.fallback(req)
    assert plan.remove_gradient and plan.star_reduction > 0
    clean = MILKY_WAY_TASK.fallback(build_milky_way_request(milky_way_scene(gradient=0)[0]))
    assert not clean.remove_gradient


@pytest.mark.parametrize("bad, msg", [
    ({"gradient_degree": 9}, "gradient_degree"),
    ({"star_reduction": 2}, "star_reduction"),
    ({"horizon": [[0.2, 0.5]]}, "horizon"),
])
def test_milky_way_check_rejects(bad, msg):
    from lumora.ai.milky_way import MILKY_WAY_TASK, build_milky_way_request
    from lumora.ai.task import TaskError

    req = build_milky_way_request(milky_way_scene()[0])
    with pytest.raises(TaskError, match=msg):
        MILKY_WAY_TASK.parse(req, json.dumps(bad))


# ---- tools ----------------------------------------------------------------------------------

@pytest.fixture
def mw_file(tmp_path):
    from lumora.core.io import write_linear_tiff

    return str(write_linear_tiff(milky_way_scene()[0], tmp_path / "mw.tif"))


def test_process_milky_way_rule_path_with_preview_and_layers(mw_file, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image

    out = tmp_path / "mw_out.tif"
    res = run_tool("process_milky_way", {"input_path": mw_file, "output_path": str(out),
                                         "save_layers": True})
    assert res["decided_by"] == "rule" and res["plan"]["remove_gradient"]
    assert (tmp_path / "mw_out_background.tif").exists()
    assert (tmp_path / "mw_out_stars.tif").exists()
    assert (tmp_path / "mw_out_mask.png").exists() and res["sky"]["source"] == "all_sky"
    assert res["images"] == [res["preview_path"]] and (tmp_path / "mw_out_preview.jpg").exists()
    assert read_image(out).data.shape == read_image(mw_file).data.shape
    assert res["next"]["tool"] == "prepare_edit" and res["next"]["input_path"] == str(out)


def test_prepare_then_process_milky_way_with_an_ai_plan(mw_file, tmp_path):
    from lumora.agent.tools import run_tool

    info = run_tool("prepare_milky_way", {"input_path": mw_file})
    assert info["task"] == "milky_way_plan" and len(info["images"]) == 2
    res = run_tool("process_milky_way", {
        "request": info["request"], "decided_by": "claude",
        "plan": {"remove_gradient": True, "gradient_degree": 1, "star_reduction": 0.0,
                 "grading_prompt": "bring out the core, keep the sky neutral"},
        "output_path": str(tmp_path / "o.tif")})
    assert res["decided_by"] == "claude"
    assert res["next"]["prompt"] == "bring out the core, keep the sky neutral"
