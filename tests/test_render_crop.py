"""A crop is rendered without the parts it throws away, and looks exactly the same."""

import numpy as np
import pytest

from lumora.core.params import EditParams
from lumora.single import render as r
from tests.synthetic import gradient_sky_scene

H, W = 420, 560
LOCAL = {"mask": {"components": [{"shape": {"type": "luminance", "lo": 0.3}}], "smooth": 0.01},
         "tone": {"exposure_ev": 0.4}, "presence": {"clarity": 0.3}}
EDITS = {
    "plain": {"tone": {"exposure_ev": 0.5}},
    "wide filters": {"presence": {"clarity": 0.5, "texture": 0.4, "dehaze": 0.3},
                     "detail": {"noise_luminance": 0.4, "noise_color": 0.5,
                                "sharpen_amount": 0.8}},
    "local": {"local": [LOCAL]},
    "light": {"light": {"sculpt": 0.6, "glow": 0.3}},
    "after the crop": {"effects": {"vignette": -0.4, "grain": 0.3},
                       "geometry": {"flip_h": True}},
    "turned": {"geometry": {"rotate_deg": 3.0}, "presence": {"clarity": 0.3}},
    "stars": {"stars": {"separate": True}},
}
CROPS = [(0.1, 0.55, 0.3, 0.25), (0.0, 0.0, 0.35, 0.3), (0.7, 0.6, 0.3, 0.4)]


@pytest.mark.parametrize("name", EDITS)
@pytest.mark.parametrize("crop", CROPS)
def test_same_pixels_as_the_whole_frame(name, crop, monkeypatch):
    img = gradient_sky_scene(H, W)
    e = dict(EDITS[name])
    e["geometry"] = {**e.get("geometry", {}), "crop": crop}
    p = EditParams.model_validate(e)
    out = r.render(img, p, tile=64)
    monkeypatch.setattr(r, "_kept", lambda *a: None)
    np.testing.assert_array_equal(out, r.render(img, p, tile=64))


def test_tiles_outside_the_crop_are_not_rendered(monkeypatch):
    img, seen = gradient_sky_scene(H, W), []
    late = r._late
    monkeypatch.setattr(r, "_late", lambda *a, **k: seen.append(1) or late(*a, **k))
    r.render(img, EditParams(geometry={"crop": (0.1, 0.1, 0.2, 0.2)}), tile=64)
    small = len(seen)
    r.render(img, EditParams(), tile=64)
    assert small <= (len(seen) - small) / 4
