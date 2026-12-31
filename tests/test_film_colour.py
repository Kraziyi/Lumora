"""Tone and colour of a film: read from finished photos, kept in a version, drawn on a photo."""

import json

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.core.color import lab_to_rgb, rgb_to_lab, work_to_srgb
from lumora.core.image import linear_to_srgb
from lumora.filmdata import library
from lumora.filmdata.colour import AXIS, BASELINE, look_numbers, look_table, transfer
from lumora.filmdata.look import photo_reading, read_photo, thing_reading
from lumora.filmdata.schema import Look

GREY, SKY, LEAF = (62.0, 8.0, -5.0), (58.0, 7.0, -46.0), (38.0, -14.0, 22.0)
BOXES = {"concrete": [.05, .6, .3, .9], "blue-sky": [.05, .1, .95, .4],
         "foliage": [.4, .6, .6, .9]}


def lab_photo(grey=GREY, sky=SKY, leaf=LEAF, dark=(5.0, 3.0, 0.0), h=400, w=600):
    """Sky over a grey wall, a bush and a dark corner, as sRGB 0..1."""
    lab = np.empty((h, w, 3), np.float32)
    lab[:h // 2] = sky
    lab[h // 2:] = grey
    lab[h // 2:, w * 3 // 8:w * 5 // 8] = leaf
    lab[h // 2:, w * 6 // 8:] = dark
    return linear_to_srgb(np.clip(work_to_srgb(lab_to_rgb(lab)), 0, 1))


def write(path, srgb, *flags):
    cv2.imwrite(str(path), (srgb[..., ::-1] * 255).round().astype(np.uint8), flags)
    return str(path)


@pytest.mark.parametrize("name,size,flags,near", [
    ("a.png", (400, 600), (), 0.4), ("big.png", (1600, 2400), (), 0.4),
    # at quality 75 JPEG itself rounds an even colour by up to about 2 Lab
    ("a.jpg", (400, 600), (cv2.IMWRITE_JPEG_QUALITY, 75), 2.0),
    ("small.jpg", (133, 200), (cv2.IMWRITE_JPEG_QUALITY, 90), 0.7)])
def test_known_colours_come_back(tmp_path, name, size, flags, near):
    img = read_photo(write(tmp_path / name, lab_photo(h=size[0], w=size[1]), *flags))
    for kind, want in zip(BOXES, (GREY, SKY, LEAF), strict=True):
        assert thing_reading(img, BOXES[kind]) == pytest.approx(want, abs=near), kind
    assert photo_reading(img)["darkest"] == pytest.approx((5, 3, 0), abs=2)


def test_a_box_over_two_things_or_burnt_out_gives_nothing(tmp_path):
    img = read_photo(write(tmp_path / "a.png", lab_photo(sky=(100, 0, 0))))
    assert "more than one colour" in thing_reading(img, [.3, .6, .45, .9])
    assert "clipped" in thing_reading(img, BOXES["blue-sky"])
    assert "small" in thing_reading(img, [.5, .5, .501, .501])


def test_the_black_border_of_a_scan_is_not_the_films_black(tmp_path):
    photo = lab_photo(dark=(30, 0, 0))
    framed = cv2.copyMakeBorder(photo, 20, 20, 25, 25, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    got = photo_reading(read_photo(write(tmp_path / "a.png", framed)))
    assert got["darkest"][0] == pytest.approx(30, abs=1)


def look(n=4, things=None, lights=("sun",), tones=None, darkest=(5, 3, 0)):
    things = {"concrete": GREY, "blue-sky": SKY} if things is None else things
    return Look.model_validate({"photos": [{
        "frame": i, "light": lights[i % len(lights)],
        "tones": tones or [2, 5, 12, 30, 50, 65, 78, 88, 92], "darkest": darkest,
        "lightest": (94, 1, 0), "chroma": 20,
        "things": [{"kind": k, "lab": v, "box": BOXES[k]} for k, v in things.items()]}
        for i in range(n)]})


SLIDE = "fujifilm-provia-100f"


def draw(lab, readings, cast=1.0, film=None):
    return transfer(np.array(lab, np.float64), look_numbers(readings, film), cast)


def test_ordinary_things_take_on_the_films_colour():
    sky = draw(BASELINE["blue-sky"], look(n=30))
    assert sky[1:] == pytest.approx(SKY[1:], abs=2.5)
    grey = draw((62, 0, 0), look(n=30))
    assert grey[1:] == pytest.approx(GREY[1:], abs=1)


def test_greys_can_stay_grey_while_the_sky_keeps_the_films_blue():
    assert np.abs(draw((62, 0, 0), look(), cast=0)[1:]).max() < 0.01
    with_cast, without = (draw(BASELINE["blue-sky"], look(n=30), c) for c in (1, 0))
    assert with_cast == pytest.approx(without, abs=2)


def test_what_nobody_saw_is_left_alone():
    assert draw(LEAF, look(), cast=0)[1:] == pytest.approx(LEAF[1:], abs=0.3)
    nothing = look(things={}, darkest=(1, 0, 0))
    assert draw((50, 10, 10), nothing)[1:] == pytest.approx((10, 10), abs=0.3)


def test_few_photos_move_colour_less_than_many():
    def moved(n):
        return np.abs(draw(BASELINE["blue-sky"], look(n=n)) - BASELINE["blue-sky"])[2]
    assert moved(1) < moved(4) < moved(30)


def test_a_slide_has_the_makers_contrast_even_from_four_photos():
    """Provia data sheet: three stops under middle grey is nearly black."""
    four = look(darkest=(1.8, 2, 0))
    deep, dark, mid, light = (draw((v, 0, 0), four, film=SLIDE)[0] for v in (10, 25, 50, 85))
    assert 1 < deep < 5 and dark < 17 and light > 78
    assert (light - dark) / (85 - 25) > 1.08 and 35 < mid < 50
    assert look_numbers(four, SLIDE)["curve"] == look_numbers(four, "fujifilm-rdp")["curve"]
    assert look_numbers(four, "kodak-gold-200")["curve"] is None
    assert draw((25, 0, 0), four)[0] == pytest.approx(25, abs=2.5)


def test_the_roll_sets_how_light_its_sky_is_and_different_blues_come_together():
    for want in (52, 58, 64):
        four = look(things={"blue-sky": (want, 7, -46)})
        assert draw(BASELINE["blue-sky"], four, film=SLIDE)[0] == pytest.approx(want, abs=1.5)
    skies = np.array([(60, 14, -38), (60, -3, -38), (45, 8, -52)], np.float64)
    out = draw(skies, look(), film=SLIDE)

    def hue(x):
        return np.degrees(np.arctan2(x[:, 2], x[:, 1]))
    assert np.ptp(hue(out)[:2]) < 0.75 * np.ptp(hue(skies)[:2])
    assert hue(out)[0] > hue(out)[1]  # in the same order
    assert np.hypot(*out[2, 1:]) < 56


def test_skin_keeps_its_hue_on_a_slide_with_pink_greys():
    for skin in ((70, 14, 20), (55, 22, 28), (40, 20, 22)):
        out = draw(skin, look(), film=SLIDE)
        turn = np.degrees(np.arctan2(skin[2], skin[1]) - np.arctan2(out[2], out[1]))
        assert abs(turn) < 11 and np.hypot(*out[1:]) < 1.25 * np.hypot(*skin[1:])


def test_a_dark_thing_with_a_colour_is_no_black():
    pink = look(things={}, darkest=(19, 11, 1))
    assert np.abs(draw((10, 0, 0), pink)[1:]).max() < 0.01


def test_the_spread_of_the_photos_counts_more_with_more_photos_and_light():
    hard = [1, 2, 5, 15, 45, 75, 90, 95, 97]

    def spread(film=None, **kw):
        dark, light = (draw((v, 0, 0), look(tones=hard, things={}, **kw), film=film)[0]
                       for v in (20, 75))
        return light - dark
    both = ("sun", "shade")
    assert spread(n=4) < spread(n=4, lights=both) < spread(n=30, lights=both)
    assert spread(n=30, lights=both) > 58
    # one kind of light says too little about the film to change the maker's curve
    assert spread(SLIDE, n=30) == pytest.approx(spread(SLIDE, n=4), abs=0.01)


@pytest.mark.parametrize("film", [None, SLIDE])
@pytest.mark.parametrize("readings", [
    look(), look(n=30, tones=[0, 0, 0, 0, 5, 99, 100, 100, 100], lights=("sun", "shade")),
    look(things={"concrete": (60, 90, -90), "blue-sky": (50, 60, -100)}, darkest=(24, 40, 0))])
def test_a_grey_ramp_stays_smooth_and_rising_whatever_was_read(readings, film):
    ramp = np.zeros((201, 3))
    ramp[:, 0] = np.linspace(0, 100, 201)
    out = draw(ramp, readings, film=film)
    steps = np.diff(out, axis=0)
    assert steps[:, 0].min() >= 0 and np.abs(steps[:, 1:]).max() < 1.5
    assert np.hypot(*out[:, 1:].T).max() < 16
    assert np.hypot(*out[-1, 1:]) < 4  # paper white stays nearly white


def test_the_table_draws_what_the_numbers_say():
    from lumora.single.lut import apply_lut

    n = look_numbers(look(darkest=(1.8, 2, 0)), SLIDE)
    grey = np.zeros((1, 101, 3), np.float32)
    grey[0, :, 0] = np.linspace(0, 100, 101)
    lab = rgb_to_lab(apply_lut(lab_to_rgb(grey), look_table(n), 1.0))[0]
    assert np.diff(lab[:, 0]).min() > -0.05
    assert np.abs(lab[:, 0] - np.interp(grey[0, :, 0], AXIS, n["tone"])).max() < 1.5


@pytest.fixture
def films(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMORA_FILMS", str(tmp_path / "films"))
    monkeypatch.setattr(library, "SHIPPED", tmp_path / "none")
    return tmp_path / "films"


def plan(n, **more):
    return {"photos": [{"photo": i, "light": "sun", "things": [
        {"kind": k, "box": b} for k, b in BOXES.items()]} for i in range(n)],
        "name": {"scene": "street", "light": "sunny"}, "confidence": 0.5,
        "about": {"summary": "Pink greys, deep blue."}, "reason": "Two sure greys.", **more}


FILM = {"id": "Provia 100F", "identity": "box", "format": "135", "process": "E-6"}


def roll(tmp_path, n=2):
    return [write(tmp_path / f"secret-{i}.png", lab_photo(sky=(58 + i, 7, -46)))
            for i in range(n)]


def test_from_photos_to_a_version_to_another_photo(tmp_path, films):
    """The roll's sky and greys show up on an ordinary photo rendered with the version."""
    from lumora.core.params import EditParams
    from lumora.single.render import render

    prep = run_tool("prepare_film_look", {"files": roll(tmp_path)})
    assert len(prep["images"]) == 2
    got = run_tool("submit_film_look", {"request": prep["request"], "plan": plan(2),
                                        "film": FILM})
    assert got["id"] == "fujifilm-provia-100f/street-sunny" and got["ok"]
    assert got["reads"] == {"greys": 2, "colours": ["blue-sky", "foliage"], "contrast_from": SLIDE}
    assert not any("contrast" in w for w in got["warnings"])
    text = (films / f"{got['id']}.json").read_text(encoding="utf-8")
    assert "secret" not in text and str(tmp_path) not in text

    plain = lab_to_rgb(np.array([[(62, 0, 0), BASELINE["blue-sky"]]], np.float32))
    plain = np.repeat(np.repeat(plain, 40, 0), 40, 1)
    p = EditParams.model_validate({"film": {"look_film": got["id"]}})
    lab = rgb_to_lab(np.asarray(render(plain, p)))
    grey, sky = lab[20, 20], lab[20, 60]
    assert 4 < grey[1] < GREY[1] + 1 and -6 < grey[2] < -2  # towards the roll, not past it
    assert -46 < sky[2] < BASELINE["blue-sky"][2] - 3
    off = EditParams.model_validate({"film": {"look_film": got["id"], "strength": 0}})
    assert np.asarray(render(plain, off)) == pytest.approx(plain, abs=1e-5)


def test_colour_is_added_to_a_version_with_grain_and_leaves_the_grain_alone(tmp_path, films):
    from tests.synthetic import film_grain

    files = []
    for i in range(2):
        img = lab_photo(h=700, w=900) + film_grain(700, 900, 40.0, seed=i)
        files.append(write(tmp_path / f"{i}.png", np.clip(img, 0, 1)))
    prep = run_tool("prepare_film_grain", {"files": files, "um_per_px": 10.0})
    first = run_tool("submit_film_grain", {"request": prep["request"], "film": FILM})
    before = library.grain(first["id"])
    look_prep = run_tool("prepare_film_look", {"files": files[::-1], "um_per_px": 10.0})
    args = {"request": look_prep["request"], "plan": plan(2), "add_to": first["id"]}
    got = run_tool("submit_film_look", args)
    assert got["id"] == first["id"] and set(got["grades"]) == {"grain", "look"}
    assert library.grain(first["id"]) == before
    doc = library.read(library._paths()[got["id"]])
    assert len(doc.sources) == 2 and [p.frame for p in doc.measurements.look.photos] == [1, 0]
    assert doc.about.summary == "Pink greys, deep blue."
    with pytest.raises(ValueError, match="has look already"):
        run_tool("submit_film_look", args)


def test_a_version_cleared_for_publishing_does_not_change(tmp_path, films):
    prep = run_tool("prepare_film_look", {"files": roll(tmp_path)})
    args = {"request": prep["request"], "plan": plan(2)}
    got = run_tool("submit_film_look", {**args, "film": FILM, "rights_confirmed": True})
    assert got["publishable"]
    with pytest.raises(ValueError, match="may be published already"):
        run_tool("submit_film_look", {**args, "add_to": got["id"]})
    with pytest.raises(ValueError, match="film is needed"):
        run_tool("submit_film_look", args)


def test_without_an_ai_no_thing_is_named(tmp_path, films):
    prep = run_tool("prepare_film_look", {"files": roll(tmp_path)})
    got = run_tool("submit_film_look", {"request": prep["request"], "film": FILM})
    assert got["ok"] and got["reads"]["greys"] == 0
    assert any("no grey thing" in w for w in got["warnings"])
    assert run_tool("submit_film_look", {"request": prep["request"], "film": FILM,
                                         "plan": {"photos": [{"photo": 0}]}})["rejected"]


def test_a_plan_may_only_name_a_look_that_is_there(tmp_path, films):
    from lumora.ai.plan import EditPlan, apply_plan
    from lumora.core.params import EditParams

    prep = run_tool("prepare_film_look", {"files": roll(tmp_path)})
    key = run_tool("submit_film_look", {"request": prep["request"], "plan": plan(2),
                                        "film": FILM})["id"]

    def film(**f):
        params, *rest = apply_plan(EditParams(), EditPlan.model_validate(
            {"adjustments": {"film": f}}))
        return params.film, str(rest)
    assert film(look_film="RDP III", look_cast=0.3)[0].look_film == key
    got, warnings = film(look_film="kodak-gold-200")
    assert got.look_film is None and "look_film" in warnings
    got, warnings = film(grain_film=key)
    assert got.grain_film == "gold-400" and "has no grain" in warnings


def test_the_catalogue_lists_versions_that_only_have_colour(tmp_path, films):
    prep = run_tool("prepare_film_look", {"files": roll(tmp_path)})
    run_tool("submit_film_look", {"request": prep["request"], "plan": plan(2), "film": FILM})
    row = run_tool("list_film_grains", {"film": "provia"})["library"][0]
    assert set(row["confidence"]) == {"look"}
    doc = json.loads(next(films.glob("*/*.json")).read_text(encoding="utf-8"))
    assert doc["confidence"]["look"]["value"] == row["confidence"]["look"]
