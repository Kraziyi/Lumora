"""Each portrait retouch step says all about itself in its own file (issue #269)."""

import inspect
import re
from pathlib import Path

import numpy as np
import pytest

from lumora.core.params import RetouchParams
from lumora.single import render, retouch

# what is healed, rebuilt or left alone on the photo itself, before the steps run
REPAIRS = {"blemish_removal", "keep_moles", "mole_heal", "freckles", "blemish_body", "heal_skip",
           "keep_marks", "not_face", "stray_hair_removal", "skin_rebuild"}


def test_every_retouch_parameter_belongs_to_one_step():
    owned = [k for s in retouch.STEPS for k in (*s.strengths, *s.options)]
    assert len(owned) == len(set(owned))
    assert set(owned) | REPAIRS == set(RetouchParams.model_fields)
    assert not set(owned) & REPAIRS


def test_the_renderer_names_no_step():
    named = set(re.findall(r"\bretouch\.(\w+)", inspect.getsource(render)))
    assert named & set(RetouchParams.model_fields) <= REPAIRS


@pytest.mark.parametrize("step", retouch.STEPS, ids=lambda s: s.strengths[0])
def test_a_step_that_is_off_or_has_no_masks_leaves_the_picture(step):
    img = np.full((8, 8, 3), 0.3, np.float32)
    off = RetouchParams()
    assert step.apply(img, None, off) is img
    assert not step.on(off) and not step.measures(off)
    strength = step.strengths[0]
    on = RetouchParams(**{strength: 0.5})
    assert step.on(on) and step.measures(on) == bool(step.field)
    assert retouch.fields(on, None) == set()
    with pytest.warns(UserWarning, match=strength):
        assert np.array_equal(step.apply(img, None, on), img)


def test_files_stay_small():
    big = {p.name: n for p in Path(retouch.__file__).parent.glob("*.py")
           if (n := len(p.read_text(encoding="utf-8").splitlines())) > 600}
    assert big == {}
