import numpy as np

from lumora.core.params import ColorParams, EditParams, LocalAdjustment, ToneParams
from lumora.single.render import render


def test_identity(scene):
    out = render(scene, EditParams())
    assert np.allclose(out, scene, atol=1e-4)


def test_exposure_one_stop_doubles(scene):
    out = render(scene, EditParams(tone=ToneParams(exposure_ev=1.0)))
    assert np.allclose(out, scene * 2, rtol=1e-3, atol=1e-4)


def test_local_mask_only_touches_mask(scene):
    mask = np.zeros(scene.shape[:2], np.float32)
    mask[:10] = 1
    p = EditParams(local=[LocalAdjustment(mask="sky", tone=ToneParams(exposure_ev=1))])
    out = render(scene, p, {"sky": mask})
    assert np.allclose(out[20:], scene[20:], atol=1e-4)
    assert out[:10].mean() > scene[:10].mean() * 1.5


def test_warmer_raises_red(scene):
    out = render(scene, EditParams(color=ColorParams(temperature_shift=0.5)))
    assert out[..., 0].mean() > scene[..., 0].mean()


def test_lerp_midpoint():
    a = EditParams(tone=ToneParams(exposure_ev=0))
    b = EditParams(tone=ToneParams(exposure_ev=2))
    assert a.lerp(b, 0.5).tone.exposure_ev == 1.0


def test_local_curve_and_hsl_only_touch_the_mask(scene):
    from lumora.core.params import HSLBand, HSLParams, ToneCurve

    mask = np.zeros(scene.shape[:2], np.float32)
    mask[:10] = 1
    p = EditParams(local=[LocalAdjustment(
        mask="sky", curve=ToneCurve(master=[(0, 0), (0.5, 0.7), (1, 1)]),
        hsl=HSLParams(**{b: HSLBand(saturation=-1) for b in
                         ("red", "orange", "yellow", "green", "aqua", "blue", "purple",
                          "magenta")}))])
    out = render(scene, p, {"sky": mask})
    assert np.allclose(out[20:], scene[20:], atol=1e-4)
    top, src = out[:10], scene[:10]
    assert top.mean() > src.mean() * 1.05  # the curve lifts midtones
    spread = lambda x: (x.max(axis=-1) - x.min(axis=-1)).mean()  # noqa: E731
    assert spread(top) < 0.5 * spread(src)  # desaturated


def test_identity_local_curve_and_hsl_change_nothing(scene):
    mask = np.ones(scene.shape[:2], np.float32)
    out = render(scene, EditParams(local=[LocalAdjustment(mask="sky")]), {"sky": mask})
    assert np.allclose(out, scene, atol=1e-4)
