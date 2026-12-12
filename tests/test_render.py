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
