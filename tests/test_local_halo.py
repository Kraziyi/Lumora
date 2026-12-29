"""Masks of local adjustments all read the picture from before the first of them, so the
margins their smoothing needs do not add up from one local to the next."""

import numpy as np

from lumora.core.params import EditParams
from lumora.single import render as r
from tests.synthetic import gradient_sky_scene


def _local(lo, smooth, clarity=0.0):
    return {"mask": {"components": [{"shape": {"type": "luminance", "lo": lo}}],
                     "smooth": smooth},
            "tone": {"exposure_ev": 0.4}, "presence": {"clarity": clarity}}


def test_margin_is_that_of_the_widest_mask():
    one = r._late_halo(EditParams(local=[_local(0.3, 0.02)]), 400, 600)
    many = r._late_halo(EditParams(local=[_local(0.1 * i, 0.02) for i in range(6)]), 400, 600)
    assert many == one


def test_margins_of_the_adjustments_still_add_up():
    one = r._late_halo(EditParams(local=[_local(0.3, 0.0, 0.5)]), 400, 600)
    two = r._late_halo(EditParams(local=[_local(0.3, 0.0, 0.5)] * 2), 400, 600)
    assert two >= 2 * one - 2  # each rounds up by itself


def test_tiles_match_the_whole_picture():
    img = gradient_sky_scene(420, 560)
    p = EditParams(local=[_local(0.1, 0.02, 0.4), _local(0.3, 0.01), _local(0.5, 0.02, 0.3),
                          _local(0.2, 0.015)])
    np.testing.assert_allclose(r.render(img, p, tile=64), r.render(img, p, tile=4096), atol=2e-3)


def test_a_local_that_touches_nothing_is_not_computed(monkeypatch):
    seen, apply = [], r._apply_local
    monkeypatch.setattr(r, "_apply_local", lambda *a, **k: seen.append(1) or apply(*a, **k))
    r.render(gradient_sky_scene(200, 300), EditParams(local=[{
        "mask": {"components": [{"shape": {"type": "radial", "cx": 0.1, "cy": 0.1,
                                           "rx": 0.05, "ry": 0.05}}]},
        "tone": {"exposure_ev": 1.0}}]), tile=64)
    assert len(seen) < 6


def test_a_local_dehaze_too_small_for_the_analysis_copy_is_the_same_in_tiles():
    """Its mask is empty on the small copy that measures the haze of the whole picture; the
    measurement must be there all the same, or every tile takes its own."""
    rng = np.random.default_rng(0)
    img = gradient_sky_scene(1400, 1800) + 0.25
    img[701:703, 200:1700] = 0.02 + 0.01 * rng.random((2, 1500, 1))
    p = EditParams(local=[{
        "mask": {"components": [{"shape": {"type": "luminance", "lo": 0, "hi": 0.2,
                                           "feather": 0.05}}]},
        "presence": {"dehaze": 0.8}}])
    a, b = r.render(img, p, tile=256), r.render(img, p, tile=4096)
    np.testing.assert_allclose(a[701:703], b[701:703], atol=2e-3)
