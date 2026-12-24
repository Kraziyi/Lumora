"""Mask "milky_way": the star clouds of the band, without its dust lanes and the plain sky."""

import cv2
import numpy as np
import pytest

from lumora.ai.plan import EditPlan, apply_plan
from lumora.core.params import EditParams
from lumora.masks.milky_way import milky_way_mask
from lumora.masks.semantic import compute_masks
from tests.synthetic import gradient_sky_scene, landscape_scene, night_with_band


def _mask(**kw):
    img, where = night_with_band(**kw)
    return milky_way_mask(img, where["sky"].astype(np.float32)), where


def test_finds_star_clouds_not_lanes_or_plain_sky():
    m, where = _mask()
    bright, lane, plain = (float(m[where[k]].mean()) for k in ("bright", "lane", "plain"))
    assert bright > 0.6
    assert lane < 0.35 * bright
    assert plain < 0.08
    assert lane > 2 * plain  # a lifted band keeps together across its lanes
    assert m[~where["sky"]].max() == 0
    assert m.dtype == np.float32 and m.min() >= 0 and m.max() <= 1


def test_no_stars_in_the_mask():
    m, where = _mask()
    inside = cv2.erode(where["bright"].astype(np.uint8), np.ones((9, 9))) > 0
    assert np.abs(m - cv2.GaussianBlur(m, (0, 0), 2))[inside].max() < 0.1


@pytest.mark.parametrize("kw", [{"band": 0.0}, {"clouds": True}])
def test_no_band_no_mask(kw):
    assert _mask(**kw)[0] is None


def test_day_photos_have_no_milky_way():
    for img in (landscape_scene()[0], gradient_sky_scene(240, 320)):
        assert "milky_way" not in compute_masks(img, backend="rule").masks


def test_same_mask_at_another_size():
    img, where = night_with_band(960, 1280)
    sky = where["sky"].astype(np.float32)
    large = milky_way_mask(img, sky)
    half = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
    small = milky_way_mask(half, cv2.resize(sky, (640, 480), interpolation=cv2.INTER_AREA))
    assert np.abs(cv2.resize(large, (640, 480), interpolation=cv2.INTER_AREA) - small).mean() < 0.03


def test_offered_as_a_target_of_local_edits():
    img, _ = night_with_band()
    ms = compute_masks(img, backend="rule")
    assert ms.decided_by["milky_way"] == "rule"
    plan = EditPlan.model_validate({"local": [
        {"target": "galaxy", "adjustments": {"tone": {"exposure_ev": 1.0}}}]})
    p, warnings = apply_plan(EditParams(), plan, set(ms.masks))
    assert not warnings
    assert p.local[0].mask == "milky_way"
