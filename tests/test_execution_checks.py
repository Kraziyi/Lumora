"""Executing tools expose compact checks without changing pixels or writing previews."""

import json

import numpy as np
import pytest

from lumora.agent.tools import REGISTRY
from lumora.core.io import write_linear_tiff
from tests.synthetic import detail_scene


def test_geometry_and_masks(tmp_path):
    path = str(write_linear_tiff(detail_scene(), tmp_path / "test.tif"))
    geo = REGISTRY["set_geometry"]({"input_path": path, "crop": [0., 0., .5, .5]})
    assert geo["metrics"]["geometry"]["frame_lost_pct"] >= 74
    assert geo["checks"]
    masks = REGISTRY["compute_masks"]({"input_path": path, "output_dir": str(tmp_path),
                                       "names": ["sky"]})
    assert "mask_confidence" in masks["metrics"]["masks"]["sky"]
    assert len(json.dumps(masks["metrics"])) <= 600


@pytest.mark.parametrize("name", ["merge_hdr", "stack_focus"])
def test_stack_checks(name, tmp_path):
    img = detail_scene()
    files = [str(write_linear_tiff(np.roll(img, i, 1), tmp_path / f"{i}.tif")) for i in (0, 3)]
    args = {"files": files, "output_path": str(tmp_path / "out.tif"), "align": False,
            "preview": None, "plan": {"reference": 0}}
    if name == "merge_hdr":
        args["exposures"] = [1., 1.]
    result = REGISTRY[name](args)
    metrics = result["metrics"]
    assert metrics["merge"]["alignment_residual_px"] > 2
    assert any("alignment residual" in c for c in result["checks"])
    assert len(json.dumps(metrics)) <= 600
    if name == "merge_hdr":
        assert "ghost_area_pct" in metrics["merge"]


def test_seam_cost():
    from lumora.multi.observe import seam_metrics

    a = detail_scene()
    m = np.full(a.shape[:2], 255, np.uint8)
    left = m.copy()
    left[:, m.shape[1] // 2:] = 0
    args = ([(0, 0)] * 2, [m, m], [left, m - left])
    assert seam_metrics([a, a], *args)["seam_cost"] == 0
    assert seam_metrics([a, a + .2], *args)["seam_cost"] > .1


def test_mask_budget_checks_hidden_masks():
    from lumora.ai.checks import mask_report

    masks = {f"region{i}": np.full((40, 40), .5, np.float32) for i in range(20)}
    masks["empty"] = np.zeros((40, 40), np.float32)
    report = mask_report(masks)
    assert len(json.dumps(report["metrics"])) <= 600
    assert report["metrics"]["mask_count"] == 21
    assert any(msg.startswith("empty:") for msg in report["checks"])
