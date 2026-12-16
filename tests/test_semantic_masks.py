"""Issue #124: semantic masks (sky/water/vegetation/mountain/foreground/subject) and depth.

Acceptance tests run on the rule fallback (no `[masks]` extra, no weights): they must pass,
not skip, on a plain dev install.
"""

import numpy as np
import pytest

from lumora.masks.render import rasterize
from lumora.masks.semantic import MASK_NAMES, compute_masks
from lumora.masks.spec import DepthRangeMask, MaskSpec, NamedMask
from tests.synthetic import landscape_scene


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


@pytest.fixture
def land():
    return landscape_scene()


def test_sky_iou_on_rule_fallback(land):
    img, truth = land
    ms = compute_masks(img, backend="rule")
    assert ms.decided_by["sky"] == "rule"
    assert _iou(ms.masks["sky"] > 0.5, truth["sky"]) >= 0.9
    assert (ms.masks["sky"][truth["water"]] < 0.5).mean() > 0.95  # the sky's mirror is not sky


def test_masks_in_unit_range_and_sky_foreground_complementary(land):
    img, _ = land
    ms = compute_masks(img)
    for name, m in ms.masks.items():
        assert name in MASK_NAMES
        assert m.shape == img.shape[:2] and m.dtype == np.float32
        assert m.min() >= 0 and m.max() <= 1, name
    np.testing.assert_allclose(ms.masks["sky"] + ms.masks["foreground"], 1.0, atol=1e-3)


def test_depth_fallback_higher_is_farther(land):
    img, truth = land
    ms = compute_masks(img, backend="rule")
    d = ms.masks["depth"]
    assert ms.decided_by["depth"] == "rule"
    assert d[truth["sky"]].mean() > d[truth["mountain"]].mean() > d[-5:].mean()
    near = rasterize(MaskSpec.of(DepthRangeMask(lo=0.0, hi=0.3)), img, ms.masks)
    assert near[-3:].mean() > 0.9 and near[:5].mean() < 0.1


def test_tiled_and_whole_masks_agree(land):
    from lumora.core.params import EditParams, LocalAdjustment
    from lumora.single.render import render

    img, _ = land
    ms = compute_masks(img)
    p = EditParams(local=[
        LocalAdjustment(mask="sky", tone={"exposure_ev": -0.7}),
        LocalAdjustment(mask=MaskSpec.of(DepthRangeMask(lo=0.0, hi=0.4)),
                        tone={"exposure_ev": 0.5}),
        LocalAdjustment(mask=MaskSpec.of(NamedMask(name="foreground")),
                        color={"saturation": 0.2}),
    ])
    whole = render(img, p, masks=ms.masks, tile=0)
    tiled = render(img, p, masks=ms.masks, tile=40)
    assert np.abs(whole - tiled).max() <= 1e-3


def test_unknown_mask_name_is_a_one_line_error_with_available_names(land):
    from lumora.ai.plan import EditPlan, PlanError, apply_plan
    from lumora.core.params import EditParams

    img, _ = land
    ms = compute_masks(img)
    plan = EditPlan.model_validate({"local": [{"mask": {"components": [
        {"shape": {"type": "named", "name": "glacier"}}]}, "adjustments": {
            "tone": {"exposure_ev": -0.3}}}]})
    with pytest.raises(PlanError) as e:
        apply_plan(EditParams(), plan, set(ms.masks))
    msg = str(e.value)
    assert "\n" not in msg and "glacier" in msg
    assert all(n in msg for n in ("sky", "foreground", "depth"))


def test_prepare_edit_lists_masks_and_submit_uses_them(tmp_path):
    import json

    from lumora.ai.edit import prepare_edit, submit_edit
    from lumora.core.io import write_tiff16

    img, _ = landscape_scene()
    src = tmp_path / "lake.tif"
    write_tiff16(img, src)
    req = prepare_edit(src)
    meta = json.loads((req / "request.json").read_text(encoding="utf-8"))
    avail = meta["request"]["available_masks"]
    assert {"sky", "foreground", "depth"} <= set(avail)
    res = submit_edit(req, {"local": [{"target": "sky", "adjustments": {
        "tone": {"exposure_ev": -0.5}}}]}, out=tmp_path / "out.jpg")
    assert not any("approximated" in w or "dropped" in w for w in res["warnings"])
    assert res["params"]["local"][0]["mask"] == "sky"


def test_compute_masks_tool_writes_pngs(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_tiff16

    img, _ = landscape_scene()
    src = tmp_path / "lake.tif"
    write_tiff16(img, src)
    res = run_tool("compute_masks", {"input_path": str(src), "output_dir": str(tmp_path / "m")})
    assert {"sky", "foreground", "depth"} <= set(res["masks"])
    assert res["decided_by"]["sky"] == "rule"
    assert all((tmp_path / "m" / f"{k}.png").exists() for k in res["masks"])


def test_model_outputs_are_used_and_mapped(land, monkeypatch):
    """A segmentation model's ADE20K classes become Lumora names; no weights needed."""
    from lumora.masks import models

    class FakeSession:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})()]

        def run(self, _, feed):
            _, _, h, w = feed["x"].shape
            logits = np.zeros((1, 150, h, w), np.float32)
            logits[0, 2, : h // 3] = 9  # sky on top
            logits[0, 21, h // 3:] = 9  # water below
            return [logits]

    seg = models.OnnxSegmenter(models.cache_dir() / "none.onnx")
    seg._s = FakeSession()
    monkeypatch.setattr(models, "available", lambda download=False: [seg])
    img, _ = land
    ms = compute_masks(img)
    assert ms.decided_by["sky"] == ms.decided_by["water"] == "model"
    assert ms.masks["water"][-10:].mean() > 0.9 and ms.masks["sky"][-10:].mean() < 0.1
    assert ms.decided_by["depth"] == "rule"
