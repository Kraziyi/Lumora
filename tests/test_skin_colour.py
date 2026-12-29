"""Issue #156: skin colour by red/yellow balance: selective colour, calibration primaries,
skin hue evening."""

import numpy as np
import pytest

from lumora.core.color import rgb_to_lab, srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import (
    CalibrationParams,
    EditParams,
    LocalAdjustment,
    RetouchParams,
    SelectiveColorParams,
)
from lumora.single.render import render


def col(r, g, b):
    return srgb_to_work(srgb_to_linear(np.array([[[r, g, b]]], np.float32)))[0, 0]


def _hue(img):
    lab = rgb_to_lab(img)
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))


@pytest.fixture
def chart():
    """Patches: red, yellow, green, cyan, blue, magenta, white, grey, black, skin."""
    cols = [(0.85, 0.15, 0.12), (0.9, 0.85, 0.15), (0.15, 0.75, 0.2), (0.15, 0.8, 0.85),
            (0.15, 0.2, 0.85), (0.8, 0.2, 0.8), (0.92, 0.92, 0.92), (0.5, 0.5, 0.5),
            (0.06, 0.06, 0.06), (0.86, 0.66, 0.54)]
    img = np.zeros((8, 8 * len(cols), 3), np.float32)
    for i, c in enumerate(cols):
        img[:, 8 * i:8 * i + 8] = col(*c)
    return img


def _patch(img, i):
    return img[:, 8 * i:8 * i + 8].mean(axis=(0, 1))


def test_defaults_are_identity(chart):
    p = EditParams(selective_color=SelectiveColorParams(), calibration=CalibrationParams(),
                   retouch=RetouchParams())
    np.testing.assert_array_equal(render(chart, p), render(chart, EditParams()))


def test_selective_colour_reds_minus_cyan_touches_only_reds(chart):
    p = EditParams(selective_color={"reds": {"cyan": -0.6}})
    out = render(chart, p)
    base = render(chart, EditParams())
    assert _patch(out, 0)[0] > _patch(base, 0)[0]  # less cyan = more red in the reds
    for i in (2, 3, 4, 6, 7, 8):  # greens, cyans, blues, white, grey, black untouched
        np.testing.assert_allclose(_patch(out, i), _patch(base, i), atol=2e-3)


def test_selective_colour_relative_vs_absolute(chart):
    rel = render(chart, EditParams(selective_color={"reds": {"cyan": 0.5},
                                                    "mode": "relative"}))
    ab = render(chart, EditParams(selective_color={"reds": {"cyan": 0.5},
                                                   "mode": "absolute"}))
    base = render(chart, EditParams())
    # relative scales the existing cyan ink (little in a strong red), absolute adds ink
    d_rel = base[..., 0][:, :8].mean() - rel[..., 0][:, :8].mean()
    d_abs = base[..., 0][:, :8].mean() - ab[..., 0][:, :8].mean()
    assert 0 <= d_rel < d_abs


def test_selective_colour_yellows_in_skin(chart):
    """The tutorial move: less yellow in reds/yellows makes skin less sallow."""
    out = render(chart, EditParams(selective_color={"yellows": {"yellow": -0.4},
                                                    "reds": {"yellow": -0.2}}))
    base = render(chart, EditParams())
    lab0, lab1 = rgb_to_lab(_patch(base, 9)[None, None]), rgb_to_lab(_patch(out, 9)[None, None])
    assert lab1[0, 0, 2] < lab0[0, 0, 2] - 1  # b* (yellowness) of skin drops


def test_calibration_red_hue_moves_skin_keeps_grey(chart):
    base = render(chart, EditParams())
    hues = []
    for s in (-1.0, 0.0, 1.0):
        out = render(chart, EditParams(calibration={"red_hue": s}))
        hues.append(float(_hue(_patch(out, 9)[None, None])[0, 0]))
        g0, g1 = rgb_to_lab(_patch(base, 7)[None, None]), rgb_to_lab(_patch(out, 7)[None, None])
        assert float(np.linalg.norm(g1 - g0)) < 0.5
    assert hues[0] < hues[1] < hues[2] or hues[0] > hues[1] > hues[2]
    sat = render(chart, EditParams(calibration={"red_saturation": 0.5}))
    lab0, lab1 = rgb_to_lab(_patch(base, 0)[None, None]), rgb_to_lab(_patch(sat, 0)[None, None])
    assert np.hypot(*lab1[0, 0, 1:]) > np.hypot(*lab0[0, 0, 1:])


@pytest.fixture
def blotchy_skin():
    import cv2

    rng = np.random.default_rng(0)
    h = w = 160
    skin = col(0.86, 0.66, 0.54)
    red = col(0.9, 0.55, 0.5)
    field = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 5)
    field = np.clip(field / field.std(), 0, None)
    t = np.clip(field / 2.5, 0, 1)[..., None]
    img = skin * (1 - t) + red * t
    img = img * rng.normal(1, 0.03, (h, w, 1)).astype(np.float32)  # pores / texture
    mask = np.ones((h, w), np.float32)
    return img.astype(np.float32), {"skin": mask}


def test_skin_colour_evening(blotchy_skin):
    from lumora.core.color import luminance
    from lumora.single.filters import gaussian

    img, masks = blotchy_skin
    out = render(img, EditParams(retouch={"skin_color_evening": 1.0}), masks=masks)
    h0, h1 = _hue(img)[16:-16, 16:-16], _hue(out)[16:-16, 16:-16]
    assert h1.std() < 0.4 * h0.std()
    assert abs(float(np.median(h1) - np.median(h0))) < 2.0
    y0, y1 = luminance(img), luminance(out)
    hp0, hp1 = y0 - gaussian(y0, 1.5), y1 - gaussian(y1, 1.5)
    assert float(hp1.std()) == pytest.approx(float(hp0.std()), rel=0.05)
    np.testing.assert_allclose(y1, y0, rtol=2e-3, atol=1e-5)  # colour only


def test_skin_colour_evening_without_skin_mask_is_skipped(blotchy_skin):
    img, _ = blotchy_skin
    with pytest.warns(UserWarning, match="skin"):
        out = render(img, EditParams(retouch={"skin_color_evening": 1.0}))
    np.testing.assert_array_equal(out, render(img, EditParams()))


def test_tiled_matches_whole(blotchy_skin):
    img, masks = blotchy_skin
    p = EditParams(retouch={"skin_color_evening": 0.8},
                   selective_color={"reds": {"cyan": -0.3, "black": 0.2}},
                   calibration={"red_hue": 0.3, "blue_saturation": -0.2},
                   local=[LocalAdjustment(mask="skin", selective_color={"yellows": {
                       "yellow": -0.3}})])
    np.testing.assert_allclose(render(img, p, masks=masks, tile=48),
                               render(img, p, masks=masks, tile=0), atol=1e-4)


def test_plan_sets_the_new_sections():
    from lumora.ai.plan import EditPlan, apply_plan

    plan = EditPlan.model_validate({"intent": "less sallow skin", "adjustments": {
        "selective_color": {"yellows": {"yellow": -0.3}}, "calibration": {"red_hue": 0.2},
        "retouch": {"skin_color_evening": 0.5}},
        "local": [{"target": "skin", "adjustments": {"selective_color": {"reds": {
            "magenta": -0.2}}}}]})
    params, _ = apply_plan(EditParams(), plan, {"skin"})
    assert params.selective_color.yellows.yellow == -0.3
    assert params.calibration.red_hue == 0.2
    assert params.retouch.skin_color_evening == 0.5
    assert params.local[0].selective_color.reds.magenta == -0.2


def test_skin_colour_evening_keeps_sunlit_and_shaded_skin_apart():
    """yi 2026-12-28 (9369, commercial): a pink-orange band ran along the light/shade
    boundary of a sunlit half face. Evening pulled each side toward a colour mixed from
    both, though sunlit skin is warmer than skin lit by the sky. Each side keeps its own
    colour, right up to the edge."""
    h, w = 160, 320
    rng = np.random.default_rng(1)
    lit, shade = col(0.95, 0.76, 0.6), col(0.4, 0.35, 0.4)  # sun vs. blue sky
    xx = np.mgrid[0:h, 0:w][1]
    img = np.where((xx < w // 2)[..., None], lit, shade).astype(np.float32)
    img = (img * rng.normal(1, 0.02, (h, w, 1))).astype(np.float32)
    masks = {"skin": np.ones((h, w), np.float32)}
    out = render(img, EditParams(retouch={"skin_color_evening": 0.45}), masks=masks)

    def rg(x):
        return np.log(x[..., 0] / x[..., 1])
    for d in (3, 8, 20):
        for x in (w // 2 - 1 - d, w // 2 + d):
            assert float(np.median(rg(out)[:, x])) == pytest.approx(
                float(np.median(rg(img)[:, x])), abs=0.01), (x, d)
