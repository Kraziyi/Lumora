"""Issue #155: editorial portrait tone (shine control, skin highlight roll-off, B&W mixer,
tonal recipes, skin clarity clamp, rule fallback)."""

import numpy as np
import pytest

from lumora.core.color import luminance, rgb_to_lab
from lumora.core.params import EditParams, MonoParams
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.portrait_tone import measure_portrait_tone
from lumora.single.render import render
from tests.synthetic import portrait_scene


def _scene(**kw):
    img, truth = portrait_scene(**kw)
    return img, truth, portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])


def _hue(x):
    lab = rgb_to_lab(x)
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))


def test_defaults_bit_identical():
    img, _, masks = _scene()
    np.testing.assert_array_equal(
        render(img, EditParams(mono=MonoParams()), masks=masks),
        render(img, EditParams(), masks=masks))


def test_shine_reduction():
    img, truth, masks = _scene(hotspot=True, h=320, w=320)
    before = measure_portrait_tone(img, masks)
    out = render(img, EditParams(retouch={"shine_reduction": 1.0}), masks=masks)
    after = measure_portrait_tone(out, masks)
    assert before["skin_clipped_pct"] > 0.5
    assert after["skin_clipped_pct"] <= 0.2 * before["skin_clipped_pct"]
    skin_hue = float(np.median(_hue(img)[truth["skin"]]))
    spot = truth["shine"]
    assert abs(float(np.median(_hue(out)[spot])) - skin_hue) < 15  # skin colour comes back
    assert luminance(out)[spot].mean() > np.median(luminance(img)[truth["skin"]])  # still lit
    face = masks["face"] > 1e-4
    np.testing.assert_allclose(out[~face], render(img, EditParams(), masks=masks)[~face],
                               atol=1e-5)


def test_skin_highlight_rolloff_only_compresses_bright_skin():
    img, truth, masks = _scene(light_ev=1.5)
    base = render(img, EditParams(), masks=masks)
    out = render(img, EditParams(retouch={"skin_highlight_rolloff": 1.0}), masks=masks)
    y0, y1 = luminance(base), luminance(out)
    skin = truth["skin"]
    bright = skin & (y0 > np.percentile(y0[skin], 80))
    dark = skin & (y0 < np.percentile(y0[skin], 20))
    assert (y1[bright] < y0[bright]).mean() > 0.95
    np.testing.assert_allclose(y1[dark], y0[dark], rtol=1e-3)
    np.testing.assert_allclose(out[truth["background"]], base[truth["background"]], atol=1e-5)


def test_mono_equal_weights_is_luminance_and_red_weight_brightens_skin():
    img, truth, masks = _scene()
    out = render(img, EditParams(mono={"enabled": True}), masks=masks)
    np.testing.assert_allclose(out[..., 0], out[..., 1], atol=1e-5)
    np.testing.assert_allclose(out[..., 1], out[..., 2], atol=1e-5)
    np.testing.assert_allclose(out[..., 0], luminance(render(img, EditParams(), masks=masks)),
                               rtol=1e-4, atol=1e-6)
    warm = render(img, EditParams(mono={"enabled": True, "red": 0.6, "orange": 0.6}),
                  masks=masks)
    assert warm[truth["skin"]].mean() > out[truth["skin"]].mean() * 1.1
    bg = truth["background"]
    np.testing.assert_allclose(warm[bg].mean(), out[bg].mean(), rtol=0.03)


def test_recipes_land_in_their_targets():
    from lumora.ai.portrait_looks import RECIPES, check_recipe

    assert {"high_key_beauty", "low_key_dramatic", "matte_editorial", "clean_commercial",
            "bw_editorial"} <= set(RECIPES)
    img, truth, masks = _scene(light_ev=1.0, h=320, w=320)
    img = img * 0.75  # a well-exposed start: no clipped skin
    for name, recipe in RECIPES.items():
        out = render(img, recipe.params(), masks=masks)
        misses = check_recipe(measure_portrait_tone(out, masks), name)
        assert misses == [], (name, misses)


def test_skin_clarity_is_clamped():
    from lumora.ai.plan import EditPlan, apply_plan

    plan = EditPlan.model_validate({"intent": "softer skin", "local": [{
        "target": "skin", "adjustments": {"presence": {"clarity": -0.9, "texture": -0.9}}}]})
    params, warnings = apply_plan(EditParams(), plan, {"skin"})
    assert params.local[0].presence.clarity == pytest.approx(-0.3)
    assert params.local[0].presence.texture == pytest.approx(-0.5)
    assert any("wax" in w for w in warnings)


def test_rule_fallback_reduces_shine_only_when_skin_clips():
    from lumora.ai.providers.rule import RuleBasedProvider
    from lumora.ai.request import build_request

    img, _, masks = _scene(hotspot=True, h=320, w=320)
    plan = RuleBasedProvider().propose(build_request(img, EditParams(), masks=masks))
    assert plan.adjustments.get("retouch", {}).get("shine_reduction", 0) > 0
    clean, _, m2 = _scene(h=320, w=320)
    plan = RuleBasedProvider().propose(build_request(clean, EditParams(), masks=m2))
    assert "retouch" not in plan.adjustments


def test_tiled_matches_whole():
    img, _, masks = _scene(hotspot=True, light_ev=1.0, h=300, w=280)
    p = EditParams(retouch={"shine_reduction": 0.8, "skin_highlight_rolloff": 0.6},
                   mono={"enabled": True, "orange": 0.3})
    np.testing.assert_allclose(render(img, p, masks=masks, tile=64),
                               render(img, p, masks=masks, tile=0), atol=1e-4)


def test_portrait_looks_tool():
    from lumora.agent.tools import run_tool

    res = run_tool("portrait_looks", {})
    names = {r["name"] for r in res["recipes"]}
    assert "bw_editorial" in names
    assert all("targets" in r and "adjustments" in r for r in res["recipes"])


def test_natural_and_commercial_cleanup_differ_only_in_retouching():
    """yi 2026-12-22: make both strengths and compare them; with everything else in the
    edit equal, the difference seen is only the cleanup."""
    from lumora.ai.portrait_looks import RECIPES

    nat, com = RECIPES["cleanup_natural"], RECIPES["cleanup_commercial"]
    assert set(nat.adjustments) == set(com.adjustments) == {"retouch"}
    n, c = nat.adjustments["retouch"], com.adjustments["retouch"]
    assert set(n) == set(c) >= {"blemish_removal", "freckles", "smile_lines",
                                "micro_dodge_burn", "skin_color_evening", "under_eye"}
    assert all(c[k] >= n[k] for k in n if isinstance(n[k], float))
    assert all(c[k] > n[k] for k in ("freckles", "smile_lines"))
    nat.params(), com.params()  # valid EditParams
