"""Person / background split for portraits (grade the subject and the backdrop apart)."""

import numpy as np
import pytest

from lumora.core.params import EditParams, LocalAdjustment, ToneParams
from lumora.masks.portrait import Face, portrait_masks
from tests.synthetic import portrait_scene


@pytest.mark.parametrize("kw", [{}, {"roll_deg": 15}, {"light_ev": 1.5},
                                {"stray_hairs": 4, "pores": 0.04}])
def test_person_mask_matches_the_person(kw):
    img, truth = portrait_scene(640, 480, **kw)
    m = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    person = ~truth["background"]
    p = m["person"] > 0.5
    assert (p & person).sum() / (p | person).sum() > 0.93
    assert np.allclose(m["background"], 1 - m["person"], atol=1e-5)
    rows = np.mgrid[0:640, 0:480][0]
    shirt = person & (rows > 0.9 * 640)
    assert float(m["clothes"][shirt].mean()) > 0.8
    assert float(m["clothes"][truth["skin"]].mean()) < 0.1
    assert float(m["hair"][truth["skin"] | truth["background"]].mean()) < 0.05


def test_no_faces_no_person_masks():
    img, _ = portrait_scene(200, 200)
    assert portrait_masks(img, [], ("person", "background")) == {}


def test_backdrop_grade_leaves_the_person_alone():
    from lumora.single.render import render

    img, truth = portrait_scene(400, 300)
    masks = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    p = EditParams(local=[LocalAdjustment(mask="background", tone=ToneParams(exposure_ev=-1))])
    base, out = render(img, EditParams(), masks=masks), render(img, p, masks=masks)
    import cv2

    inner = cv2.erode((~truth["background"]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    outer = cv2.erode(truth["background"].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert np.abs(out[inner] - base[inner]).max() < 0.02
    assert float((out[outer] / np.maximum(base[outer], 1e-6)).mean()) < 0.6


def test_plans_can_target_person_and_background():
    from lumora.ai.plan import EditPlan, apply_plan

    plan = EditPlan.model_validate({"local": [
        {"target": "subject", "adjustments": {"tone": {"exposure_ev": 0.2}}},
        {"target": "backdrop", "adjustments": {"color": {"saturation": -0.2}}}]})
    new, warnings = apply_plan(EditParams(), plan, {"person", "background", "face", "skin"})
    assert [la.mask for la in new.local] == ["person", "background"], warnings
