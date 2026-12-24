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


def _fake_models(monkeypatch, truth, calls):
    """Pretend the detector and EfficientSAM weights are cached: the detector finds the
    person (and a second person elsewhere), the segmenter cuts out the true person."""
    from lumora.masks import objects, person, segment

    person_true = (~truth["background"]).astype(np.float32)
    ys, xs = np.nonzero(person_true)
    h, w = person_true.shape
    box = (xs.min() / w, ys.min() / h, (xs.max() - xs.min()) / w, (ys.max() - ys.min()) / h)
    stranger = (0.0, 0.0, 0.08, 0.08)  # no face inside: not this portrait's person

    monkeypatch.setattr(segment, "ready", lambda: True)
    monkeypatch.setattr(person, "_detector_ready", lambda: True)
    monkeypatch.setattr(objects, "detect_objects", lambda img, backend="auto": (
        [objects.Found("person", 0.9, box), objects.Found("person", 0.8, stranger),
         objects.Found("dog", 0.9, (0.0, 0.0, 0.2, 0.2))], "model"))

    def cut(img, b, backend="auto"):
        calls.append(b)
        return person_true.copy()

    monkeypatch.setattr(objects, "object_mask", cut)


def test_person_mask_uses_the_segmentation_model_when_cached(monkeypatch):
    img, truth = portrait_scene(320, 240)
    calls: list = []
    _fake_models(monkeypatch, truth, calls)
    m = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    assert len(calls) == 1  # only the person whose box holds the face
    assert np.array_equal(m["person"] > 0.5, ~truth["background"])
    assert np.allclose(m["background"], 1 - m["person"], atol=1e-5)


def test_person_mask_falls_back_to_grabcut_without_the_models(monkeypatch):
    from lumora.masks import person, segment

    monkeypatch.setattr(segment, "ready", lambda: False)
    monkeypatch.setattr(person, "_detector_ready", lambda: False)
    img, truth = portrait_scene(320, 240)
    m = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    p, t = m["person"] > 0.5, ~truth["background"]
    assert (p & t).sum() / (p | t).sum() > 0.9


# ---- real-photo round 2 (2026-12-22) ---------------------------------------------------

def test_skin_stays_on_the_person_against_a_skin_coloured_backlit_sky():
    """9401/9411: a bright warm sky has the skin's chromaticity, and the skin mask became a
    large ellipse over the sky around the head."""
    import cv2

    img, truth = portrait_scene(480, 480, backdrop=(0.95, 0.74, 0.61), pores=0.04)
    img = img * (1 + np.random.default_rng(2).normal(0, 0.02, img.shape)).astype(np.float32)
    m = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    bg = cv2.erode(truth["background"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    assert float(m["skin"][bg].mean()) < 0.02
    assert float(m["skin"][truth["skin"]].mean()) > 0.8


def test_hair_mask_covers_long_hair():
    img, truth = portrait_scene(640, 480, long_hair=True, pores=0.04)
    # sensor noise: a flat synthetic backdrop gives GrabCut a degenerate colour model
    img = img * (1 + np.random.default_rng(1).normal(0, 0.02, img.shape)).astype(np.float32)
    m = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    assert float(m["hair"][truth["hair"]].mean()) > 0.6
    assert float(m["hair"][truth["skin"]].mean()) < 0.05
    assert float(m["hair"][truth["background"]].mean()) < 0.05
    assert float(m["clothes"][truth["hair"]].mean()) < 0.2
