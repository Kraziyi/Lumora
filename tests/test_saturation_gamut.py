"""Nebula colour without clipping (issue #63): soft gamut compression for saturation, a
cap on stacked hue shifts, colour metrics, and the submit-time saturation guard."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from lumora.ai.color_guard import guard_saturation, raised_saturation
from lumora.ai.plan import EditPlan, LocalEdit, apply_plan
from lumora.core.color import luminance, srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.io import to_display
from lumora.core.params import ColorParams, EditParams, HSLBand, HSLParams
from lumora.single.color import apply_color, apply_hsl
from lumora.single.gamut import KNEE, chroma_position, color_metrics, soft_knee
from lumora.single.render import render

HALPHA = (1.0, 0.15, 0.45)  # deep red with some blue: R and B clip at different points


def halpha_ramp(w: int = 256, h: int = 8) -> np.ndarray:
    ramp = np.linspace(0.02, 0.9, w, dtype=np.float32)
    lin = ramp[None, :, None] * np.array(HALPHA, np.float32) * np.ones((h, 1, 1), np.float32)
    return srgb_to_work(lin)


def _hue(work: np.ndarray) -> np.ndarray:
    """Hue (degrees) of what the export shows, in linear sRGB."""
    lin = srgb_to_linear(to_display(work)).astype(np.float32)
    return cv2.cvtColor(lin, cv2.COLOR_RGB2HSV)[..., 0]


def _hue_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs((a - b + 180.0) % 360.0 - 180.0).max())


def _old_saturation(img: np.ndarray, s: float) -> np.ndarray:
    """The implementation before #63: a plain chroma multiply."""
    y = luminance(img)[..., None]
    return y + (img - y) * (1.0 + s)


def test_strong_saturation_keeps_halpha_hue_and_does_not_clip():
    img = halpha_ramp()
    out = apply_color(img, ColorParams(saturation=1.0))
    assert _hue_diff(_hue(out), _hue(img)) < 5.0
    assert max(color_metrics(to_display(out))["clip_pct"]) < 0.1
    # regression guard: the plain multiply fails both
    old = _old_saturation(img, 1.0)
    assert _hue_diff(_hue(old), _hue(img)) > 5.0
    assert max(color_metrics(to_display(old))["clip_pct"]) > 0.1


def test_strong_hsl_saturation_does_not_clip():
    img = halpha_ramp()
    out = apply_hsl(img, HSLParams(red=HSLBand(saturation=1.0), magenta=HSLBand(saturation=1.0)))
    assert max(color_metrics(to_display(out))["clip_pct"]) < 0.1
    # HSL works on display-encoded HSV: hue is kept there
    disp_hue = lambda x: cv2.cvtColor(to_display(x), cv2.COLOR_RGB2HSV)[..., 0]  # noqa: E731
    assert _hue_diff(disp_hue(out), disp_hue(img)) < 5.0


def test_soft_knee_is_monotonic_and_identity_below_the_knee():
    r = np.linspace(0, 5, 2001, dtype=np.float32)
    f = soft_knee(r, 0.8, 0.97)
    assert np.all(np.diff(f) >= 0)
    assert np.array_equal(f[r <= 0.8], r[r <= 0.8])
    assert f.max() <= 0.97


def test_saturation_below_the_knee_matches_the_old_result():
    from tests.synthetic import color_checker

    img = color_checker()
    y = luminance(img)[..., None]
    r0 = chroma_position(y, img - y)
    for s in (-0.3, 0.1, 0.2, 0.5):
        below = r0 * max(1.0, 1.0 + s) <= KNEE
        assert below.mean() > 0.3
        new = to_display(apply_color(img, ColorParams(saturation=s)))
        old = to_display(_old_saturation(img, s))
        assert np.abs(new - old)[below].max() <= 1 / 255, s
        if s < 0:  # less saturation is never compressed
            assert np.abs(new - old).max() <= 1 / 255


def test_more_saturation_never_means_less_chroma():
    img = halpha_ramp()
    y = luminance(img)[..., None]
    prev = np.abs(img - y).sum(axis=-1)
    for s in (0.1, 0.3, 0.6, 1.0):
        c = np.abs(apply_color(img, ColorParams(saturation=s)) - y).sum(axis=-1)
        assert np.all(c >= prev - 1e-6)
        prev = c


def test_stacked_hue_shifts_are_capped_with_a_warning():
    plan = EditPlan(adjustments={"hsl": {"red": {"hue": 1.0}}},
                    local=[LocalEdit(mask={"components": [{"shape": {
                        "type": "radial", "cx": 0.5, "cy": 0.5, "rx": 0.3, "ry": 0.3}}]},
                        adjustments={"hsl": {"red": {"hue": 1.0}}})])
    params, warnings = apply_plan(EditParams(), plan)
    # stacked shifts may not go past the strongest single one (30 deg here)
    total = (params.hsl.red.hue + params.local[0].hsl.red.hue) * 30
    assert total == pytest.approx(30.0, abs=0.01)
    assert any("capped at 30 deg" in w and "red.hue" in w for w in warnings)
    # several moderate shifts may not add up past 20 deg
    plan2 = plan.model_copy(update={"adjustments": {"hsl": {"red": {"hue": 0.5}}}})
    plan2.local[0].adjustments = {"hsl": {"red": {"hue": 0.5}}}
    p2, w2 = apply_plan(EditParams(), plan2)
    assert (p2.hsl.red.hue + p2.local[0].hsl.red.hue) * 30 == pytest.approx(20.0, abs=0.01)
    assert any("capped at 20 deg" in w for w in w2)
    # within the cap: untouched, no warning
    ok, w3 = apply_plan(EditParams(), EditPlan(adjustments={"hsl": {"red": {"hue": 1.0}}}))
    assert ok.hsl.red.hue == 1.0 and not any("capped" in w for w in w3)


def test_hue_set_by_the_photographer_is_not_scaled():
    cur = EditParams(hsl=HSLParams(red=HSLBand(hue=0.9)))
    params, warnings = apply_plan(cur, EditPlan(adjustments={"hsl": {"orange": {"hue": 0.1}},
                                                             "color": {"vibrance": 0.1}}))
    assert params.hsl.red.hue == 0.9


def _display(img: np.ndarray):
    return lambda p: to_display(render(img, p))


def _nebula_scene() -> np.ndarray:
    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blob = np.exp(-(((yy - 32) / 20) ** 2 + ((xx - 48) / 30) ** 2))
    lin = (0.02 + 0.8 * blob)[..., None] * np.array(HALPHA, np.float32)
    return srgb_to_work(lin.astype(np.float32))


def test_a_plan_that_clips_is_scaled_back_and_reported():
    img = _nebula_scene()
    before = EditParams()
    after = EditParams(hsl=HSLParams(red=HSLBand(saturation=1.0),
                                     magenta=HSLBand(saturation=1.0)),
                       color=ColorParams(saturation=1.0, vibrance=1.0))
    from lumora.ai import color_guard

    m = color_metrics(_display(img)(after))
    assert color_guard.over_limit(m), m  # the test scene does hit the edge
    kept, rep = guard_saturation(before, after, _display(img))
    assert rep is not None
    assert "color.saturation" in rep["fields"]
    assert kept.color.saturation < after.color.saturation
    assert not color_guard.over_limit(rep["metrics"]["kept"]) or kept.color.saturation == 0
    assert "limit" in rep["reason"]


def test_a_locked_saturation_is_kept():
    img = _nebula_scene()
    before = EditParams()
    after = EditParams(color=ColorParams(saturation=1.0, vibrance=1.0),
                       hsl=HSLParams(red=HSLBand(saturation=1.0)))
    kept, rep = guard_saturation(before, after, _display(img), locks=["color.saturation"])
    assert kept.color.saturation == 1.0
    if rep is not None:
        assert "color.saturation" not in rep["fields"]
    assert raised_saturation(before, after, ["color"]) == ["hsl.red.saturation"]


def test_a_gentle_plan_is_left_alone():
    img = _nebula_scene() * 0.3
    after = EditParams(color=ColorParams(saturation=0.1))
    kept, rep = guard_saturation(EditParams(), after, _display(img))
    assert rep is None and kept == after


# ---- luminance clipping is not saturation's fault (#182) ---------------------------------

def _skin_patch() -> np.ndarray:
    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = 0.6 + 0.4 * xx / w
    skin = srgb_to_work(srgb_to_linear(np.array([[[0.86, 0.66, 0.54]]], np.float32)))
    return (shade[..., None] * skin * 0.5).astype(np.float32)


def test_exposure_clipping_does_not_zero_saturation():
    from lumora.ai.color_guard import luminance_clipping
    from lumora.core.params import ToneParams

    img = _skin_patch()
    before = EditParams()
    after = EditParams(tone=ToneParams(exposure_ev=2.5), color=ColorParams(saturation=0.2))
    kept, rep = guard_saturation(before, after, _display(img))
    assert kept.color.saturation == pytest.approx(0.2)  # exposure clipped, not saturation
    assert rep is None or "color.saturation" not in rep["fields"]
    lum = luminance_clipping(before, after, _display(img))
    assert lum is not None and lum["kind"] == "luminance"
    assert "tone.exposure_ev" in lum["fields"] and "exposure" in lum["reason"]
    out = to_display(render(img, kept))
    sat = (out.max(-1) - out.min(-1)) / np.maximum(out.max(-1), 1e-6)
    assert float(np.median(sat)) > 0.05  # skin keeps colour


def test_saturation_alone_still_scaled_back_and_named():
    img = _nebula_scene()
    after = EditParams(color=ColorParams(saturation=1.0, vibrance=1.0),
                       hsl=HSLParams(red=HSLBand(saturation=1.0)))
    kept, rep = guard_saturation(EditParams(), after, _display(img))
    assert rep is not None and rep["kind"] == "chroma"
    assert "color.saturation" in rep["fields"] and kept.color.saturation < 1.0
    from lumora.ai.color_guard import luminance_clipping

    assert luminance_clipping(EditParams(), after, _display(img)) is None  # no tone change


def test_both_at_once_scale_saturation_only_for_its_own_part():
    from lumora.ai.color_guard import luminance_clipping
    from lumora.core.params import ToneParams

    img = _nebula_scene()
    after = EditParams(tone=ToneParams(exposure_ev=1.5),
                       color=ColorParams(saturation=1.0, vibrance=1.0))
    only_sat = EditParams(color=ColorParams(saturation=1.0, vibrance=1.0))
    kept, rep = guard_saturation(EditParams(), after, _display(img))
    lum = luminance_clipping(EditParams(), after, _display(img))
    assert lum is not None and "tone.exposure_ev" in lum["fields"]
    if rep is not None:
        assert set(rep["fields"]) <= {"color.saturation", "color.vibrance"}
    kept_alone, _ = guard_saturation(EditParams(), only_sat, _display(img))
    # exposure's own clipping does not make the guard take away more saturation
    assert kept.color.saturation >= kept_alone.color.saturation - 0.05


def test_a_photo_that_starts_at_the_gamut_edge_can_still_get_more_colour():
    # a deep blue lake: a quarter of the frame sits at the edge before any edit
    img = np.full((64, 96, 3), 0.2, np.float32) * np.array([1.0, 0.95, 0.9], np.float32)
    img[40:, :64] = srgb_to_work(np.array([[[0.0, 0.05, 0.6]]], np.float32))
    before, after = EditParams(), EditParams(color=ColorParams(vibrance=0.2, saturation=0.1))
    from lumora.ai import color_guard

    assert color_guard.over_limit(color_metrics(_display(img)(before)))
    kept, rep = guard_saturation(before, after, _display(img))
    assert rep is None and kept == after


def test_clipping_the_photo_already_had_is_not_reported_again():
    """Round 3: 'highlights clip on 25 % (limit 0.5 %)' fired on every turn of a photo
    whose camera JPEG had a quarter of its frame burnt white, for a 0.1 % change."""
    from lumora.ai.color_guard import luminance_clipping
    from lumora.core.params import ToneParams

    img = _skin_patch().copy()
    img[: img.shape[0] // 4] = 50.0  # a burnt-out sky
    small = EditParams(tone=ToneParams(exposure_ev=0.05))
    assert luminance_clipping(EditParams(), small, _display(img)) is None
    big = EditParams(tone=ToneParams(exposure_ev=2.5))
    rep = luminance_clipping(EditParams(), big, _display(img))
    assert rep is not None and "more than" in rep["reason"]
