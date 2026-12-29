import numpy as np

from lumora.core.image import linear_to_srgb
from lumora.core.params import BackdropParams, EditParams, LocalAdjustment, ToneParams
from lumora.masks.render import grow_px, rasterize
from lumora.masks.spec import (
    BrushMask,
    BrushStroke,
    ChannelMask,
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


def _noisy_wall() -> np.ndarray:
    """A dim, slightly warm wall beside a neutral one, with the noise of a high-ISO file."""
    rng = np.random.default_rng(3)
    img = np.full((240, 360, 3), 0.05, np.float32)
    img[:, :180] = (0.058, 0.05, 0.047)
    return np.clip(img * (1 + rng.normal(0, 0.10, img.shape)), 0, 1).astype(np.float32)


def _warm(smooth: float) -> MaskSpec:
    return MaskSpec.of(ChannelMask(channel="red", minus="blue", lo=0.015, feather=0.01),
                       smooth=smooth)


def test_smooth_keeps_noise_from_speckling_a_colour_mask():
    """2026-12-25: a wall near the limit of a red-minus-blue mask came out as yellow specks,
    each pixel's noise deciding for itself."""
    img = _noisy_wall()
    wall, other = np.s_[20:220, 20:160], np.s_[20:220, 200:340]
    assert rasterize(_warm(0), img)[wall].std() > 0.3
    m = rasterize(_warm(0.012), img)
    assert m[wall].std() < 0.05 and m[wall].mean() > 0.9
    assert m[other].mean() < 0.1
    pick = MaskSpec.of(ColorRangeMask(samples=[(0.27, 0.25, 0.24)], tolerance=2, feather=1),
                       smooth=0.012)
    assert rasterize(pick, img)[wall].std() < 0.1


def test_smooth_leaves_drawn_shapes_alone_and_tells_the_tiled_render_its_reach():
    img = _noisy_wall()
    shape = RadialGradientMask(cx=0.5, cy=0.5, rx=0.2, ry=0.2, feather=0.1)
    np.testing.assert_array_equal(rasterize(MaskSpec.of(shape, smooth=0.01), img),
                                  rasterize(MaskSpec.of(shape), img))
    assert grow_px(_warm(0.002), 10000) >= 60
    assert grow_px(_warm(0), 10000) == 0


def test_a_smoothed_mask_is_the_same_in_tiles():
    img = np.tile(_noisy_wall(), (3, 3, 1))
    p = EditParams(local=[LocalAdjustment(mask=_warm(0.004), tone=ToneParams(exposure_ev=1))])
    np.testing.assert_allclose(render(img, p, tile=256), render(img, p, tile=0), atol=2e-4)


def test_a_smoothed_backdrop_mask_is_the_same_in_tiles():
    img = np.tile(_noisy_wall(), (3, 3, 1))
    img[::37] *= 6  # bright lines that a cut-off blur would miss
    p = EditParams(backdrop=BackdropParams(amount=1, mask=_warm(0.02), detail_radius=0.001))
    np.testing.assert_allclose(render(img, p, tile=256), render(img, p, tile=0), atol=2e-4)
