"""A brightness-range mask must not turn tones round: a bright cloud pulled down through a
narrow range came out darker than its own edge, with a dark outline (part of #124)."""

import numpy as np
import pytest

from lumora.ai.plan import EditPlan, apply_plan
from lumora.core.color import luminance
from lumora.core.image import srgb_to_linear
from lumora.core.params import EditParams
from lumora.single.render import render


def plan(ev, invert=False, **shape):
    mask = {"components": [{"shape": {"type": "luminance", "feather": 0.05, **shape},
                            "invert": invert}]}
    return EditPlan.model_validate({"local": [
        {"mask": mask, "adjustments": {"tone": {"exposure_ev": ev}}}]})


def cloud():
    """From dark sky to the bright middle of a cloud, evenly in display tones."""
    y = np.linspace(0.02, 0.98, 400, dtype=np.float32)
    return srgb_to_linear(np.repeat(np.repeat(y[None, :, None], 16, 0), 3, 2))


@pytest.mark.parametrize("p", [
    plan(-1.0, lo=0.7), plan(-1.5, lo=0.6), plan(1.0, hi=0.3), plan(1.0, invert=True, lo=0.4),
    plan(-0.8, lo=0.6, hi=0.9)])
def test_brighter_places_stay_brighter(p):
    params, warnings = apply_plan(EditParams(), p)
    out = luminance(render(cloud(), params))[8]
    # the far side of a closed range may fall only as the plan asked, never at its own edge
    assert np.diff(out).min() > -1e-3
    assert any("feather" in w for w in warnings)


@pytest.mark.parametrize("p", [plan(-0.1, lo=0.7), plan(1.0, lo=0.7), plan(-1.0, hi=0.3)])
def test_a_range_that_keeps_the_order_is_left_alone(p):
    params, warnings = apply_plan(EditParams(), p)
    assert params.local[0].mask.components[0].shape.feather == 0.05
    assert not warnings


def test_a_drawn_mask_is_left_alone():
    p = EditPlan.model_validate({"local": [{
        "mask": {"components": [{"shape": {"type": "radial"}}]},
        "adjustments": {"tone": {"exposure_ev": -2}}}]})
    assert not apply_plan(EditParams(), p)[1]


def test_the_amount_counts():
    p = plan(-1.0, lo=0.7)
    p.local[0].amount = 0.1
    assert not apply_plan(EditParams(), p)[1]
