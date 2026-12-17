"""Issue #157: layer-style local adjustments (blend modes, frequency bands, regrain) and the
gradient map."""

import numpy as np
import pytest

from lumora.core.color import luminance, rgb_to_lab
from lumora.core.params import EditParams, GradientMapParams, LocalAdjustment
from lumora.masks.spec import MaskSpec, RadialGradientMask
from lumora.single.filters import gaussian
from lumora.single.render import render
from tests.synthetic import detail_scene

EVERYWHERE = MaskSpec.of(RadialGradientMask(cx=0.5, cy=0.5, rx=5, ry=5, feather=0))


def _chroma(img):
    lab = rgb_to_lab(img)
    return np.hypot(lab[..., 1], lab[..., 2])


@pytest.fixture
def saturated():
    rng = np.random.default_rng(0)
    base = np.array([0.45, 0.12, 0.06], np.float32)
    img = base * rng.uniform(0.3, 1.2, (48, 64, 1)).astype(np.float32)
    return img.astype(np.float32)


def test_defaults_are_identity_and_normal_is_todays_behaviour(saturated):
    adj = LocalAdjustment(mask=EVERYWHERE, tone={"exposure_ev": 0.4})
    assert adj.blend == "normal" and adj.band == "all" and adj.regrain == 0
    np.testing.assert_array_equal(render(saturated, EditParams(gradient_map=GradientMapParams())),
                                  render(saturated, EditParams()))


def test_luminosity_curve_keeps_saturation(saturated):
    s_curve = {"master": [(0, 0), (0.25, 0.15), (0.75, 0.85), (1, 1)]}
    normal = render(saturated, EditParams(local=[LocalAdjustment(mask=EVERYWHERE,
                                                                 curve=s_curve)]))
    lum = render(saturated, EditParams(local=[LocalAdjustment(mask=EVERYWHERE, curve=s_curve,
                                                              blend="luminosity")]))
    np.testing.assert_allclose(luminance(lum), luminance(normal), rtol=1e-3, atol=1e-5)
    # the chromaticity is the source's: only the chroma that lightness implies changes
    np.testing.assert_allclose(lum / np.maximum(luminance(lum), 1e-6)[..., None],
                               saturated / np.maximum(luminance(saturated), 1e-6)[..., None],
                               rtol=1e-3, atol=1e-4)
    assert not np.allclose(normal, lum)


def test_color_blend_keeps_luminance(saturated):
    adj = LocalAdjustment(mask=EVERYWHERE, color={"saturation": -0.8, "temperature_shift": 0.5},
                          blend="color")
    out = render(saturated, EditParams(local=[adj]))
    np.testing.assert_allclose(luminance(out), luminance(saturated), rtol=1e-3, atol=1e-5)
    assert _chroma(out).mean() < _chroma(saturated).mean()


@pytest.mark.parametrize("mode", ["soft_light", "overlay", "multiply", "screen"])
def test_blend_formulas(mode):
    from lumora.core.image import linear_to_srgb, srgb_to_linear
    from lumora.single.blend import blend

    rng = np.random.default_rng(1)
    b = rng.uniform(0.02, 0.9, (8, 8, 3)).astype(np.float32)
    s = rng.uniform(0.02, 0.9, (8, 8, 3)).astype(np.float32)
    B, S = linear_to_srgb(b), linear_to_srgb(s)
    ref = {"multiply": B * S, "screen": B + S - B * S,
           "overlay": np.where(B <= 0.5, 2 * B * S, 1 - 2 * (1 - B) * (1 - S)),
           "soft_light": np.where(S <= 0.5, B - (1 - 2 * S) * B * (1 - B),
                                  B + (2 * S - 1) * (np.where(B <= 0.25,
                                                              ((16 * B - 12) * B + 4) * B,
                                                              np.sqrt(B)) - B))}[mode]
    np.testing.assert_allclose(blend(b, s, mode), srgb_to_linear(ref), atol=1e-5)


def test_band_low_changes_only_coarse_tone():
    img = detail_scene()
    adj = LocalAdjustment(mask=EVERYWHERE, tone={"exposure_ev": 0.5}, band="low",
                          band_radius=0.01)
    out = render(img, EditParams(local=[adj]))
    change = luminance(out) - luminance(img)
    sigma = 0.01 * float(np.hypot(*img.shape[:2]))
    fine = change - gaussian(change, sigma)
    assert np.abs(fine).mean() < 0.05 * np.abs(change).mean()
    assert change.mean() > 0


def test_band_high_changes_only_texture():
    img = detail_scene()
    adj = LocalAdjustment(mask=EVERYWHERE, presence={"texture": 0.8}, tone={"exposure_ev": 0.5},
                          band="high", band_radius=0.01)
    out = render(img, EditParams(local=[adj]))
    change = luminance(out) - luminance(img)
    sigma = 0.01 * float(np.hypot(*img.shape[:2]))
    assert np.abs(gaussian(change, sigma)).mean() < 0.15 * np.abs(change).mean()
    assert np.abs(change).mean() > 1e-3


def test_regrain_restores_removed_noise():
    rng = np.random.default_rng(2)
    img = (0.25 + rng.normal(0, 0.02, (96, 96, 1)) * np.ones(3)).astype(np.float32)
    smooth = LocalAdjustment(mask=EVERYWHERE, detail={"noise_luminance": 1.0})
    flat = render(img, EditParams(local=[smooth]))
    regrained = render(img, EditParams(local=[smooth.model_copy(update={"regrain": 1.0})]))

    def hp_std(x):
        y = luminance(x)
        return float((y - gaussian(y, 2.0))[8:-8, 8:-8].std())

    assert hp_std(flat) < 0.6 * hp_std(img)
    assert hp_std(regrained) == pytest.approx(hp_std(img), rel=0.25)
    assert abs(float(luminance(regrained).mean() - luminance(flat).mean())) < 2e-3


def test_gradient_map_unifies_colour_and_respects_opacity(saturated):
    gm = GradientMapParams(stops=[(0.0, (0.1, 0.05, 0.05)), (1.0, (1.0, 0.85, 0.75))],
                           opacity=1.0, blend="color")
    out = render(saturated, EditParams(gradient_map=gm))
    np.testing.assert_allclose(luminance(out), luminance(saturated), rtol=2e-3, atol=1e-5)
    half = render(saturated, EditParams(gradient_map=gm.model_copy(update={"opacity": 0.5})))
    base = render(saturated, EditParams())
    np.testing.assert_allclose(half, base + 0.5 * (out - base), atol=1e-5)


def test_tiled_matches_whole_with_bands_blend_and_regrain():
    img = detail_scene(h=200, w=240)
    p = EditParams(local=[
        LocalAdjustment(mask=EVERYWHERE, tone={"exposure_ev": 0.3}, band="low",
                        band_radius=0.02),
        LocalAdjustment(mask=EVERYWHERE, detail={"noise_luminance": 0.8}, regrain=0.7),
        LocalAdjustment(mask=EVERYWHERE, curve={"master": [(0, 0), (0.5, 0.6), (1, 1)]},
                        blend="soft_light")],
        gradient_map=GradientMapParams(stops=[(0, (0, 0, 0.1)), (1, (1, 1, 0.9))],
                                       opacity=0.3))
    np.testing.assert_allclose(render(img, p, tile=64), render(img, p, tile=0), atol=1e-4)


def test_plan_passes_layer_fields():
    from lumora.ai.plan import EditPlan, apply_plan

    plan = EditPlan.model_validate({
        "intent": "even skin tone", "adjustments": {"gradient_map": {
            "stops": [[0, [0.1, 0.05, 0.05]], [1, [1, 0.9, 0.8]]], "opacity": 0.2}},
        "local": [{"mask": {"components": [{"shape": {"type": "radial"}}]},
                   "blend": "luminosity", "band": "low", "band_radius": 0.02, "regrain": 0.5,
                   "adjustments": {"tone": {"exposure_ev": 0.2}}}]})
    params, _ = apply_plan(EditParams(), plan, set())
    la = params.local[0]
    assert (la.blend, la.band, la.band_radius, la.regrain) == ("luminosity", "low", 0.02, 0.5)
    assert params.gradient_map.opacity == 0.2
