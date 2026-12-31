"""Colour looks in several strengths on one labelled sheet, for one photo or a set
(lumora.ai.looks)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from lumora.agent.tools import REGISTRY
from lumora.ai.looks import LOOKS, match_set, side_hues, try_looks
from lumora.ai.session import EditSession
from lumora.core.color import srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import PaletteParams
from lumora.single.palette import apply_palette


def _dusk(sky=(.30, .42, .62), glow=(.85, .62, .50), h=160, w=240) -> np.ndarray:
    img = np.empty((h, w, 3), np.float32)
    img[:] = sky
    img[60:90] = glow
    img[90:130] = [.16, .17, .19]
    img[130:140, 40:100] = [.87, .87, .87]
    return img


def _save(path, img):
    cv2.imwrite(str(path), (img[..., ::-1] * 255).round().astype(np.uint8))
    return path


@pytest.fixture
def photo(tmp_path):
    return _save(tmp_path / "a.png", _dusk())


def test_every_look_is_a_palette_and_nothing_else():
    assert "violet_gold" in LOOKS
    for look in LOOKS.values():
        PaletteParams(amount=.5, **look.palette)


def test_variants_leave_the_edit_where_it_is_and_come_with_a_sheet(photo):
    s = EditSession.open(photo)
    head = s.tweak({"tone.exposure_ev": .2}, lock=False)
    r = try_looks([photo], ["violet_gold", "rose_blue"], [.4, .7])
    s = EditSession.open(photo)
    assert s.state.head == head.id
    v = r["photos"][0]["variants"]
    assert [(x["look"], x["strength"]) for x in v] == [
        ("violet_gold", .4), ("violet_gold", .7), ("rose_blue", .4), ("rose_blue", .7)]
    for x in v:
        n = s.node(x["node"])
        assert n.parent == head.id and n.kind == "variant"
        assert n.params.palette.amount == x["strength"]
        assert n.params.tone.exposure_ev == .2  # the edit below the look is untouched
        assert n.changed and all(c.startswith("palette.") for c in n.changed)
    sheet = cv2.imread(r["images"][0])
    assert sheet.shape[1] > 2.5 * 240 and sheet.shape[0] > 1.5 * 160  # 2 rows of 3 pictures


def test_looks_do_not_pile_up(photo):
    """Another look tried from a look replaces it, on the same edit below."""
    a = try_looks([photo], ["violet_gold"], [.7])["photos"][0]["variants"][0]["node"]
    s = EditSession.open(photo)
    s.select(a)
    b = try_looks([photo], ["gold_teal"], [.3])["photos"][0]["variants"][0]["node"]
    s = EditSession.open(photo)
    assert s.node(b).parent == s.node(a).parent
    assert s.node(b).params.palette.cool_hue_deg == LOOKS["gold_teal"].palette["cool_hue_deg"]


def test_the_dose_of_a_chosen_look_can_still_be_changed(photo):
    n = try_looks([photo], ["violet_gold"], [.8])["photos"][0]["variants"][0]["node"]
    half = EditSession.open(photo).strength(n, .5)
    assert half.params.palette.amount == pytest.approx(.4)
    assert half.params.palette.cool_hue_deg == pytest.approx(276)


def test_one_evening_across_photos_with_different_light(tmp_path):
    """A blue, a cyan and a violet sky end closer to each other than the same settings would
    bring them, and stay within reach of the look."""
    skies = [(.30, .42, .62), (.28, .47, .58), (.42, .40, .62)]
    small = [srgb_to_work(srgb_to_linear(_dusk(sky=s))).astype(np.float32) for s in skies]
    look = PaletteParams(amount=.6)
    fitted = match_set(small, look)

    def spread(ps):
        hues = np.radians([side_hues(im, apply_palette(im, p))["cool"]
                           for im, p in zip(small, ps, strict=True)])
        return float(np.degrees(np.sqrt(-2 * np.log(abs(np.exp(1j * hues).mean())))))

    assert spread(fitted) < .7 * spread([look] * 3)
    for p in fitted:
        assert abs(p.cool_hue_deg - look.cool_hue_deg) <= 30
        assert abs(p.warm_hue_deg - look.warm_hue_deg) <= 30
        assert p.amount == look.amount


def test_a_photo_without_warm_light_does_not_steer_the_set():
    cold = srgb_to_work(srgb_to_linear(_dusk(glow=(.30, .42, .62)))).astype(np.float32)
    warm = srgb_to_work(srgb_to_linear(_dusk())).astype(np.float32)
    look = PaletteParams(amount=.6)
    assert side_hues(cold, cold)["warm"] is None
    fitted = match_set([cold, warm, warm], look)
    assert [p.warm_hue_deg for p in fitted] == [look.warm_hue_deg] * 3


def test_a_set_gets_a_row_per_photo_and_a_locked_palette_is_left_alone(tmp_path):
    a, b = _save(tmp_path / "a.png", _dusk()), _save(tmp_path / "b.png", _dusk((.28, .47, .58)))
    EditSession.open(b).tweak({"palette.amount": 0.0})
    r = try_looks([a, b], ["violet_gold"], [.5])
    assert len(r["photos"][0]["variants"]) == 1
    assert "locked" in r["photos"][1]["skipped"]


@pytest.mark.parametrize("bad", [
    {"looks": ["purple_rain"]}, {"strengths": [1.4]}, {"strengths": []}, {"files": []}])
def test_the_tool_refuses_what_it_does_not_know(photo, bad):
    r = REGISTRY["edit_looks"]({"files": [str(photo)], **bad})
    assert r.get("rejected"), r


def test_own_colours_work_as_a_look(photo):
    r = REGISTRY["edit_looks"]({"files": [str(photo)], "strengths": [.5], "looks": [
        {"name": "copper", "warm_hue_deg": 18, "cool_hue_deg": 205}]})
    s = EditSession.open(photo)
    p = s.node(r["photos"][0]["variants"][0]["node"]).params.palette
    assert (p.warm_hue_deg, p.cool_hue_deg) == (18, 205)
    assert "copper" in s.node(r["photos"][0]["variants"][0]["node"]).label


def test_a_dyed_variant_says_so(photo):
    r = REGISTRY["edit_looks"]({"files": [str(photo)], "strengths": [1.0], "looks": [
        {"name": "loud", "warm_hue_deg": 28, "cool_hue_deg": 276, "saturation": 1.0}]})
    assert any("colourful" in c for c in r["photos"][0]["variants"][0]["checks"])


def test_looks_can_start_from_another_state(photo):
    s = EditSession.open(photo)
    root = s._ensure_root()
    head = s.tweak({"tone.exposure_ev": .5}, lock=False)
    r = REGISTRY["edit_looks"]({"files": [str(photo)], "strengths": [.4], "from_node": root.id})
    s = EditSession.open(photo)
    n = s.node(r["photos"][0]["variants"][0]["node"])
    assert n.parent == root.id and n.params.tone.exposure_ev != .5
    assert s.state.head == head.id
    for bad in ({"from_node": "n99"}, {"images": [str(photo), str(photo) + "x"],
                                       "from_node": root.id}):
        assert "variants" not in str(REGISTRY["edit_looks"]({"files": [str(photo)], **bad}))


def test_a_tall_crop_is_as_large_on_the_sheet_as_a_wide_one():
    from lumora.ai.looks import SHEET_WIDTH, labelled_grid

    def filled(sheet, colour):
        return int((np.abs(sheet - colour).max(axis=2) < .02).sum())

    red, blue = np.float32([.9, .1, .1]), np.float32([.1, .1, .9])
    wide, tall = np.ones((600, 900, 1), np.float32) * red, np.ones((900, 450, 1), "f") * blue
    sheet = labelled_grid([[("a", wide)] * 3, [("b", tall)] * 3])
    assert sheet.shape[1] <= SHEET_WIDTH
    assert filled(sheet, blue) == pytest.approx(filled(sheet, red), rel=.03)


def test_labels_and_pictures_stay_on_the_sheet_when_they_are_small():
    from lumora.ai.looks import labelled_grid

    sheet = labelled_grid([[("a long label for a small picture", np.zeros((40, 30, 3), "f"))]])
    assert sheet.shape[0] >= 40 and sheet.shape[1] >= 30
