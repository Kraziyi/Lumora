"""Background extraction on stacked and stitched night skies (#64). Synthetic data only."""

import numpy as np
import pytest

from lumora.core.color import luminance
from tests.synthetic import background_scene

BAND_POLY = [[0.45, 0.0], [0.95, 0.0], [0.45, 1.0], [0.0, 1.0], [0.0, 0.9]]  # the band


def _band_core(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.abs((xx / w - 0.7) + (yy / h) * 0.5) / 0.12 < 1.0


def test_dome_band_and_vignette_are_removed_and_the_band_kept():
    from lumora.ai.background import polygons_mask
    from lumora.single.background import remove_background, residual_pct

    s = background_scene()
    img = s["image"]
    h, w = img.shape[:2]
    ex = polygons_mask([BAND_POLY], h, w)
    res = remove_background(img, exclude=ex, vignette=None)
    assert res["residual_before"] > 50 and res["residual_after"] < 2.0
    assert 0.25 <= res["vignette_loss"] <= 0.35
    assert residual_pct(res["result"], ~ex) < 2.0
    out = luminance(res["result"])
    core = _band_core(h, w)
    band = luminance(s["clean"]) - 0.02  # band (and stars) without vignetting
    flux = (out[core] - np.median(out[~ex])).sum() / band[core].sum()
    assert flux == pytest.approx(1.0, abs=0.05)


def test_vignette_estimate_and_field():
    from lumora.single.background import (
        estimate_vignette,
        fit_surface,
        vignette_field,
    )

    v = vignette_field(100, 150, 0.3)
    assert v[50, 75] == pytest.approx(1.0, abs=0.01) and v[0, 0] == pytest.approx(0.7, 0.02)
    assert (vignette_field(10, 10, 0.0) == 1).all()
    for loss in (0.0, 0.15, 0.3):
        s = background_scene(vignette=loss, band=0.0, dome=0.0)
        use = np.ones(s["image"].shape[:2], bool)
        surf, _ = fit_surface(s["image"], use)
        assert estimate_vignette(surf, use) == pytest.approx(loss, abs=0.03)


def test_foreground_is_bit_exact():
    from lumora.single.background import remove_background

    s = background_scene(ground=0.01)
    img, sky = s["image"], s["sky"]
    res = remove_background(img, sky, vignette=0.2)
    ground = sky == 0
    np.testing.assert_array_equal(res["result"][ground], img[ground])
    assert not np.array_equal(res["result"][~ground], img[~ground])


def test_panorama_borders_are_ignored_and_kept_empty():
    from lumora.single.background import remove_background, residual_pct

    s = background_scene(h=200, w=600, band=0.0, vignette=0.0)
    img = s["image"].copy()
    yy, xx = np.mgrid[0:200, 0:600]
    empty = (yy < 20 + 15 * np.sin(xx / 60.0)) | (xx < 12) | (yy > 185 - 10 * np.cos(xx / 50))
    img[empty] = 0
    res = remove_background(img)
    assert (res["result"][empty] == 0).all()
    after = residual_pct(res["result"], ~empty)
    assert res["residual_before"] > 100 and after < res["residual_before"] / 10


def test_rule_plan_skips_a_flat_sky_and_a_frame_without_sky():
    from lumora.ai.background import BACKGROUND_TASK, build_background_request

    flat = background_scene(dome=0.0, vignette=0.0, band=0.0)["image"]
    req = build_background_request(flat)
    assert req.residual_pct < 10 and not BACKGROUND_TASK.fallback(req).remove
    domed = build_background_request(background_scene(band=0.0)["image"])
    plan = BACKGROUND_TASK.fallback(domed)
    assert domed.residual_pct > 10 and plan.remove and plan.vignette_pct == 0
    dark = np.full((120, 160, 3), 0.01, np.float32)
    req = build_background_request(dark)
    assert req.sky_source == "none" and not BACKGROUND_TASK.fallback(req).remove


def test_plan_check_rejects_bad_polygons():
    from lumora.ai.background import BACKGROUND_TASK, BackgroundPlan, build_background_request
    from lumora.ai.task import TaskError

    req = build_background_request(background_scene(h=120, w=160)["image"])
    with pytest.raises(TaskError, match="exclude"):
        BACKGROUND_TASK.check(req, BackgroundPlan(exclude=[[[0, 0], [1, 1]]]))
    with pytest.raises(TaskError, match="0..1"):
        BACKGROUND_TASK.check(req, BackgroundPlan(horizon=[[0, 0.5], [1.5, 0.5]]))


def test_tools_round_trip(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image, write_linear_tiff

    s = background_scene(ground=0.01)
    src = write_linear_tiff(s["image"], tmp_path / "stack.tif")
    prep = run_tool("prepare_background", {"input_path": str(src)})
    assert prep["task"] == "background_plan" and len(prep["images"]) == 2
    plan = {"remove": True, "exclude": [BAND_POLY], "vignette_pct": None,
            "horizon": [[0, 0.8], [1, 0.8]]}
    res = run_tool("remove_background", {"request": prep["request"], "plan": plan,
                                         "output_path": str(tmp_path / "clean.tif"),
                                         "save_layers": True, "preview": None})
    assert res["removed"] and res["sky"]["source"] == "plan"
    assert res["residual_gradient_pct"]["after"] < res["residual_gradient_pct"]["before"] / 5
    assert 20 <= res["vignette_pct"] <= 40
    assert (tmp_path / "clean_background.tif").is_file()
    out = read_image(tmp_path / "clean.tif").data
    np.testing.assert_array_equal(out[200:], s["image"][200:])  # ground rows
