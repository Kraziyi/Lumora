"""Half of an edit must look like half of it: used by a plan's strength and between
timelapse keyframes. Found 2026-12-25: a violet tint at half strength came out green, and
curves, film looks and light rays were not scaled at all."""

import numpy as np
import pytest

from lumora.ai.plan import EditPlan, apply_plan
from lumora.core.color import rgb_to_lab
from lumora.core.params import EditParams
from lumora.single.render import render

LOOKS = {
    "wheel": {"grading": {"shadows": {"hue_deg": 265, "saturation": 0.6},
                          "highlights": {"hue_deg": 35, "saturation": 0.6}}},
    "palette": {"palette": {"amount": 1, "warm_hue_deg": 340, "cool_hue_deg": 190,
                            "saturation": 0.3}},
    "curve": {"curve": {"master": [(0, 0.08), (0.3, 0.2), (0.75, 0.85), (1, 0.97)],
                        "blue": [(0, 0.1), (1, 0.9)]}},
    "gradient_map": {"gradient_map": {"stops": [(0, (0.1, 0, 0.3)), (1, (1, 0.9, 0.6))],
                                      "opacity": 0.6, "blend": "soft_light"}},
    "film": {"film": {"stock": "mono"}},
    "rays": {"light": {"rays": [{"x": 0.5, "y": 0, "strength": 0.8}]}},
}


def _scene() -> np.ndarray:
    rng = np.random.default_rng(0)
    yy = np.linspace(0, 1, 90, dtype=np.float32)[:, None, None]
    img = (1 - yy) * np.float32([0.75, 0.45, 0.4]) + yy * np.float32([0.05, 0.08, 0.14])
    return np.clip(np.repeat(img, 120, 1) + rng.normal(0, 0.003, (90, 120, 3)), 0, 1
                   ).astype(np.float32)


@pytest.mark.parametrize("name", list(LOOKS))
def test_strength_goes_from_the_photo_to_the_look_in_one_direction(name):
    img = _scene()
    if name == "film":
        from lumora.single.film import STOCKS

        look = {"film": {"stock": sorted(STOCKS)[0]}}
    else:
        look = LOOKS[name]
    plan = EditPlan.model_validate({"adjustments": look})
    lab = [rgb_to_lab(render(img, apply_plan(EditParams(), plan, strength=s)[0]))
           for s in (0, 0.25, 0.5, 0.75, 1)]
    np.testing.assert_allclose(lab[0], rgb_to_lab(render(img, EditParams())), atol=1e-3)
    whole = lab[-1] - lab[0]
    size = np.linalg.norm(whole)
    assert size > 0
    done = [float(np.sum((x - lab[0]) * whole)) / size ** 2 for x in lab]
    aside = [np.linalg.norm((x - lab[0]) - d * whole) / size
             for x, d in zip(lab, done, strict=True)]
    assert np.all(np.diff(done) > 0.05), done
    assert max(aside) < 0.35, aside  # half of it does not lead somewhere else


def test_hues_between_two_keyframes_take_the_short_way():
    def wheel(hue):
        return EditParams.model_validate(
            {"grading": {"shadows": {"hue_deg": hue, "saturation": 0.4}}})

    assert wheel(350).lerp(wheel(10), 0.5).grading.shadows.hue_deg % 360 == pytest.approx(0)
    assert EditParams().lerp(wheel(265), 0.5).grading.shadows.hue_deg == 265


def test_a_curve_between_two_keyframes_does_not_jump():
    a = EditParams.model_validate({"curve": {"master": [(0, 0), (0.5, 0.35), (1, 1)]}})
    b = EditParams.model_validate({"curve": {"master": [(0, 0.1), (0.4, 0.55), (1, 0.95)]}})
    img = _scene()
    means = [float(render(img, a.lerp(b, t)).mean()) for t in np.linspace(0, 1, 11)]
    steps = np.diff(means)
    assert steps.min() > 0 and steps.max() < 0.2 * (means[-1] - means[0])
    assert a.lerp(b, 0) == a and a.lerp(b, 1) == b
