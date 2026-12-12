import numpy as np

from lumora.core.image import linear_to_srgb
from lumora.core.params import EditParams, LocalAdjustment, ToneParams
from lumora.masks.render import rasterize
from lumora.masks.spec import (
    BrushMask,
    BrushStroke,
    ColorRangeMask,
    LinearGradientMask,
    LuminanceRangeMask,
    MaskComponent,
    MaskSpec,
    NamedMask,
    RadialGradientMask,
)
from lumora.single.render import render


def test_linear_gradient(scene):
    m = rasterize(MaskSpec.of(LinearGradientMask(y0=0.0, y1=0.5)), scene)
    assert m[0].min() > 0.99 and m[60:].max() < 1e-6
    assert np.all(np.diff(m[:, 10]) <= 1e-6)


def test_radial_gradient(scene):
    m = rasterize(MaskSpec.of(RadialGradientMask(rx=0.2, ry=0.2, feather=0.3)), scene)
    h, w = m.shape
    assert m[h // 2, w // 2] > 0.99 and m[0, 0] < 1e-6
    inv = rasterize(MaskSpec(components=[MaskComponent(shape=RadialGradientMask())],
                             invert=True), scene)
    assert inv[h // 2, w // 2] < 1e-6


def test_luminance_range(scene):
    m = rasterize(MaskSpec.of(LuminanceRangeMask(lo=0.0, hi=0.3, feather=0.05)), scene)
    from lumora.core.color import luminance

    y = linear_to_srgb(luminance(scene))
    assert m[y < 0.25].min() > 0.99 and m[y > 0.4].max() < 1e-6


def test_color_range_selects_sky(scene):
    from lumora.core.color import work_to_srgb

    sky_rgb = tuple(float(v) for v in linear_to_srgb(work_to_srgb(scene[10:11, 10:11]))[0, 0])
    m = rasterize(MaskSpec.of(ColorRangeMask(samples=[sky_rgb], tolerance=10)), scene)
    assert m[:30].mean() > 0.8 and m[60:].mean() < 0.2


def test_brush_and_erase(scene):
    paint = BrushStroke(points=[(0.1, 0.5), (0.9, 0.5)], size=0.05, feather=0.2)
    erase = BrushStroke(points=[(0.5, 0.5)], size=0.08, feather=0.0, erase=True)
    m = rasterize(MaskSpec.of(BrushMask(strokes=[paint, erase])), scene)
    h, w = m.shape
    assert m[h // 2, int(0.2 * w)] > 0.9
    assert m[h // 2, w // 2] < 0.05
    assert m[5, 5] < 1e-6


def test_subtract_and_intersect(scene):
    grad = LinearGradientMask(y0=0, y1=1)
    blob = RadialGradientMask(cx=0.5, cy=0.1, rx=0.1, ry=0.1, feather=0.0)
    sub = rasterize(MaskSpec(components=[MaskComponent(shape=grad),
                                         MaskComponent(shape=blob, op="subtract")]), scene)
    h, w = sub.shape
    assert sub[int(0.1 * h), w // 2] < 0.05 and sub[2, 2] > 0.9
    inter = rasterize(MaskSpec(components=[MaskComponent(shape=grad),
                                           MaskComponent(shape=blob, op="intersect")]), scene)
    assert inter[2, 2] < 1e-6 and inter[int(0.1 * h), w // 2] > 0.8


def test_named_in_spec_is_resized(scene):
    small = np.ones((10, 10), np.float32)
    m = rasterize(MaskSpec.of(NamedMask(name="sky")), scene, {"sky": small})
    assert m.shape == scene.shape[:2] and m.min() > 0.99


def test_local_adjustment_with_parametric_mask(scene):
    p = EditParams(local=[LocalAdjustment(
        mask=MaskSpec.of(LinearGradientMask(y0=0.0, y1=0.3)),
        tone=ToneParams(exposure_ev=-1))])
    out = render(scene, p)
    assert out[:3].mean() < 0.6 * scene[:3].mean()
    assert np.allclose(out[40:], scene[40:], atol=1e-4)


def test_missing_named_mask_is_skipped_with_warning(scene):
    import pytest

    p = EditParams(local=[LocalAdjustment(mask="sky", tone=ToneParams(exposure_ev=1))])
    with pytest.warns(UserWarning):
        out = render(scene, p)
    assert np.allclose(out, scene, atol=1e-4)
