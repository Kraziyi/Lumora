"""Birds: detection, the eye and head without a model, masks as edit targets (issue #118)."""

import numpy as np
import pytest

from lumora.masks import bird as bird_module
from lumora.masks import objects
from lumora.masks.bird import BIRD_NAMES, bird_masks, detect_birds
from lumora.masks.semantic import compute_masks
from tests.synthetic import bird_scene


@pytest.fixture
def seen(monkeypatch):
    """The object detector answers with these boxes: seen(("bird", 0.9, box), ...)."""
    def use(*found):
        out = [objects.Found(n, s, b) for n, s, b in found]
        monkeypatch.setattr(objects, "detect_objects", lambda img, backend="auto": (out, "model"))
        monkeypatch.setattr(bird_module, "detect_objects",
                            lambda img, backend="auto": (out, "model"))
    return use


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize("size", [(480, 720), (900, 1350)])
def test_finds_the_eye_and_which_way_the_bird_looks(seen, right, size):
    img, truth = bird_scene(*size, right=right)
    seen(("bird", 0.9, truth["box"]))
    (b,), by = detect_birds(img)
    ex, ey, er = truth["eye"]
    h, w = img.shape[:2]
    assert by == "model" and b.eye is not None
    head_width = 104 * h / 480
    assert np.hypot(b.eye.x * w - ex, b.eye.y * h - ey) < 0.1 * head_width
    assert 0.5 * er < b.eye.r * w < 2 * er
    assert b.faces == (1 if right else -1)
    assert b.to_json()["faces"] == ("right" if right else "left")


def test_a_bird_without_a_visible_eye_gets_none(seen):
    img, truth = bird_scene(eye=False)
    seen(("bird", 0.9, truth["box"]))
    (b,), _ = detect_birds(img)
    assert b.eye is None and b.head is None and b.faces == 0
    assert set(bird_masks(img, b)) == {"bird", "background"}


def test_masks_nest_and_the_background_is_the_rest(seen):
    img, truth = bird_scene()
    seen(("bird", 0.9, truth["box"]))
    m = compute_masks(img, BIRD_NAMES).masks
    assert set(m) == set(BIRD_NAMES)
    assert (m["bird_eye"] <= m["bird_head"] + 1e-6).all()
    assert (m["bird_head"] <= m["bird"] + 1e-6).all()
    assert np.abs(m["background"] + m["bird"] - 1).max() < 1e-3
    both = np.minimum(m["bird"], truth["bird"]).sum()
    assert both / np.maximum(m["bird"], truth["bird"]).sum() > 0.85


def test_the_largest_clear_bird_comes_first(seen):
    img, truth = bird_scene()
    seen(("bird", 0.6, (0.01, 0.02, 0.06, 0.06)), ("bird", 0.9, truth["box"]))
    birds, _ = detect_birds(img)
    assert [b.score for b in birds] == [0.9, 0.6]


def test_without_weights_a_known_bird_is_guessed_and_says_so():
    img, truth = bird_scene(background=0.01)
    birds, by = detect_birds(img, "rule", assume=True)
    assert by == "rule" and len(birds) == 1
    x, y, w, h = birds[0].box
    tx, ty, tw, th = truth["box"]
    ix = max(0, min(x + w, tx + tw) - max(x, tx)) * max(0, min(y + h, ty + th) - max(y, ty))
    assert ix / (w * h + tw * th - ix) >= 0.5
    assert detect_birds(img, "rule")[0] == []  # nobody said there is a bird
    assert not set(BIRD_NAMES) & set(compute_masks(img, backend="rule").masks)


def test_subject_is_the_same_cutout_as_the_bird(seen):
    img, truth = bird_scene()
    seen(("bird", 0.9, truth["box"]))
    m = compute_masks(img, ["bird", "subject"]).masks
    np.testing.assert_array_equal(m["bird"], m["subject"])


def test_a_plan_can_edit_the_parts_of_a_bird(seen):
    from lumora.ai.plan import EditPlan, apply_plan
    from lumora.core.params import EditParams

    plan = EditPlan.model_validate({"local": [
        {"target": t, "adjustments": {"tone": {"exposure_ev": 0.2}}} for t in BIRD_NAMES]})
    params, warnings = apply_plan(EditParams(), plan, set(BIRD_NAMES))
    assert len(params.local) == 4 and not warnings
