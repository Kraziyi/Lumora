"""Does a heavy colour grade still look like light, or like dye? Measured against the photo the
edit started from (lumora.ai.colour_checks)."""

from __future__ import annotations

import numpy as np
import pytest

from lumora.ai.checks import run_checks
from lumora.ai.colour_checks import colour_causes, colour_metrics
from lumora.ai.session import EditSession
from lumora.core.color import srgb_to_work
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.core.params import EditParams
from lumora.single.render import render


def _dusk() -> np.ndarray:
    """sRGB display: blue sky with a pink band, dark city, white ferries on blue water."""
    h, w = 240, 360
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = np.broadcast_to((1 - yy) * np.array([.30, .42, .62], np.float32)
                          + yy * np.array([.45, .50, .62], np.float32), (h, w, 3)).copy()
    img[70:95] = [.80, .62, .62]
    img[120:160] = [.16, .18, .22]
    img[165:185, 60:150] = [.86, .87, .88]
    return img


def _edit(**sections) -> np.ndarray:
    linear = srgb_to_work(srgb_to_linear(_dusk())).astype(np.float32)
    from lumora.core.io import to_display

    return to_display(render(linear, EditParams.model_validate(sections)))


BOLD = {"grading": {"shadows": {"hue_deg": 262, "saturation": .45},
                    "midtones": {"hue_deg": 300, "saturation": .35},
                    "highlights": {"hue_deg": 38, "saturation": .45}},
        "color": {"saturation": .25}}
NATURAL = {"grading": {"shadows": {"hue_deg": 262, "saturation": .055},
                       "midtones": {"hue_deg": 300, "saturation": .015},
                       "highlights": {"hue_deg": 38, "saturation": .06}},
           "hsl": {"magenta": {"saturation": .08}, "blue": {"saturation": -.1}}}
DESIGN = {"light": "low sun from the left, through the gap", "first_look": "the lit ridge",
          "quiet": "upper sky and foreground", "depth": "ridges paler with distance",
          "colour": "warm light, blue-grey shade"}


def test_a_grade_that_dyes_everything_is_named_and_a_natural_one_is_not():
    bold = colour_metrics(_edit(**BOLD), _dusk())
    assert len(run_checks({"colour": bold})) == 2, bold
    natural = colour_metrics(_edit(**NATURAL), _dusk())
    assert run_checks({"colour": natural}) == [], natural
    assert colour_metrics(_dusk(), _dusk()) == {"colour_push_pct": 0.0, "white_cast": 0.0}


@pytest.mark.parametrize("hues", [{}, {"warm_hue_deg": 335, "cool_hue_deg": 225}])
def test_a_strong_palette_moves_hues_without_dyeing(hues):
    m = colour_metrics(_edit(palette={"amount": .8, **hues}), _dusk())
    assert run_checks({"colour": m}) == [], m


def test_brighter_or_darker_alone_is_no_colour_push():
    for ev in (-.7, .4):
        m = colour_metrics(_edit(tone={"exposure_ev": ev}), _dusk())
        assert run_checks({"colour": m}) == [], (ev, m)


def test_a_white_sky_may_take_colour_but_white_things_may_not():
    """Pale clouds lit pink are the point of a dusk grade; a pink ferry is a mistake."""
    start = _dusk()
    start[:100] = [.86, .87, .88]
    sky = np.zeros(start.shape[:2], np.float32)
    sky[:110] = 1
    pink = start.copy()
    pink[:100] = [.95, .80, .82]
    assert colour_metrics(pink, start, sky)["white_cast"] == 0.0
    pink[165:185, 60:150] = [.95, .80, .82]
    assert colour_metrics(pink, start, sky)["white_cast"] > 8


def test_whites_that_lose_a_cast_do_not_count():
    start = _dusk()
    start[165:185, 60:150] = [.86, .87, .84]
    clean = start.copy()
    clean[165:185, 60:150] = [.86, .86, .86]
    assert colour_metrics(clean, start)["white_cast"] == 0.0


def _white_sands() -> np.ndarray:
    """A sandstorm: white air over white dunes, a few dark shrubs."""
    img = np.full((240, 360, 3), .88, np.float32)
    img[140:] = .82
    img[200:210, 40:90] = [.30, .30, .26]
    return img


def test_a_white_scene_shows_a_tint_that_a_city_hides():
    """2026-12-25: a white with a cast of 2 was called yellowish when it filled the frame."""
    start, warm = _white_sands(), np.array([1.0, .995, .968], np.float32)
    sky = np.zeros(start.shape[:2], np.float32)
    sky[:140] = 1  # the white air is part of the white here
    m = colour_metrics(start * warm, start, sky)
    assert 1.5 < m["white_scene_cast"] < 4
    found = run_checks({"colour": m})
    assert len(found) == 1 and "white scene" in found[0]
    assert run_checks({"colour": colour_metrics(start * .97, start, sky)}) == []
    city = _dusk()
    city[165:185, 60:150] *= warm
    m = colour_metrics(city, _dusk())
    assert "white_scene_cast" not in m and run_checks({"colour": m}) == []


def test_other_framings_are_not_compared():
    assert colour_metrics(_dusk()[:100], _dusk()) == {}


def test_the_causes_name_what_pushed_the_colour():
    p = EditParams.model_validate({
        **BOLD, "color": {"saturation": .8}, "tone": {"exposure_ev": .2},
        "local": [{"mask": "sky", "tone": {"exposure_ev": .3}}]})
    linear = srgb_to_work(srgb_to_linear(_dusk())).astype(np.float32)
    from lumora.core.io import to_display

    causes = colour_causes(lambda q: to_display(render(
        linear, q, masks={"sky": np.ones(linear.shape[:2], np.float32)})), p, _dusk())
    assert causes[0] == "grading" and "color" in causes
    assert not {"tone", "local", "curve", "hsl"} & set(causes)


@pytest.mark.parametrize("finish", ["natural", "crafted"])
def test_an_edit_session_warns_on_both_finishes_and_names_the_cause(tmp_path, finish):
    from PIL import Image

    photo = tmp_path / "dusk.png"
    Image.fromarray((_dusk() * 255).round().astype(np.uint8)).save(photo)
    s = EditSession.open(photo)
    plan = {"intent": "violet and gold", "adjustments": BOLD}
    if finish == "crafted":
        plan["light_design"] = DESIGN
    res = s.submit(s.prepare(finish=finish), plan)
    assert any("white" in c and "colour" in c for c in res["checks"]), res["checks"]
    assert "grading" in res["metrics"]["colour"]["pushed_by"]
    # one warning per fault: colour gained is said once
    assert sum("more colourful" in c for c in res["checks"]) == 1, res["checks"]


def test_linear_round_trip_of_the_scene():
    linear = srgb_to_linear(_dusk())
    np.testing.assert_allclose(linear_to_srgb(linear), _dusk(), atol=1e-4)
