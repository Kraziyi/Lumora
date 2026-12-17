"""Issue #159: cleanup outside the skin: backdrop evening and sclera redness."""

import cv2
import numpy as np
import pytest

from lumora.core.color import luminance, rgb_to_lab
from lumora.core.params import BackdropParams, EditParams
from lumora.masks.spec import ColorRangeMask, MaskSpec
from lumora.single.filters import gaussian
from lumora.single.render import render


def _backdrop_scene(h=200, w=240, seed=0):
    """A seamless backdrop: smooth light falloff, plus wrinkles/scuffs (mid-frequency
    bumps), plus fine grain, and a dark 'person' disc in front."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xx / w, yy / h
    ideal = 0.35 * (1.0 - 0.35 * (x - 0.4) ** 2 - 0.25 * y)
    wrinkles = 0.06 * np.sin(x * 2 * np.pi * 6 + 2 * y) * np.exp(-((y - 0.6) / 0.25) ** 2)
    grain = rng.normal(0, 0.004, (h, w))
    tint = np.array([1.0, 0.98, 0.95], np.float32)
    back = (ideal + wrinkles + grain)[..., None] * tint
    person = (xx - 0.5 * w) ** 2 + (yy - 0.55 * h) ** 2 < (0.22 * h) ** 2
    img = np.where(person[..., None], np.array([0.09, 0.03, 0.02], np.float32), back)
    return img.astype(np.float32), ideal[..., None] * tint, person


def _mask() -> MaskSpec:
    """The backdrop by colour (chroma only), as an AI would pick it."""
    from lumora.core.color import work_to_srgb
    from lumora.core.image import linear_to_srgb

    s = linear_to_srgb(work_to_srgb(np.array([[[0.3, 0.294, 0.285]]], np.float32)))[0, 0]
    return MaskSpec.of(ColorRangeMask(samples=[tuple(float(v) for v in s)], tolerance=6,
                                      feather=3, ignore_lightness=True))


def test_defaults_identity():
    img, _, _ = _backdrop_scene()
    np.testing.assert_array_equal(render(img, EditParams(backdrop=BackdropParams())),
                                  render(img, EditParams()))


def test_backdrop_evening_removes_wrinkles_keeps_grain_and_person():
    img, ideal, person = _backdrop_scene()
    out = render(img, EditParams(backdrop={"mask": _mask(), "amount": 1.0}))
    inner = cv2.erode((~person).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    inner[:10], inner[-10:], inner[:, :10], inner[:, -10:] = False, False, False, False

    def low(x):
        return gaussian(luminance(x), 3.0)

    r0 = np.abs(low(img) - low(ideal))[inner].mean()
    r1 = np.abs(low(out) - low(ideal))[inner].mean()
    assert r1 <= 0.3 * r0
    hp0 = (luminance(img) - gaussian(luminance(img), 1.0))[inner].std()
    hp1 = (luminance(out) - gaussian(luminance(out), 1.0))[inner].std()
    assert hp1 == pytest.approx(hp0, rel=0.2)  # grain kept
    core = cv2.erode(person.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    np.testing.assert_allclose(out[core], img[core], atol=1e-5)


def test_backdrop_needs_a_mask():
    with pytest.raises(ValueError):
        BackdropParams(amount=0.5)


def test_sclera_redness_drops_iris_and_catchlight_stay():
    from lumora.core.color import srgb_to_work
    from lumora.core.image import srgb_to_linear

    def col(r, g, b):
        return srgb_to_work(srgb_to_linear(np.array([[[r, g, b]]], np.float32)))[0, 0]

    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    eye = ((xx - 32) / 22.0) ** 2 + ((yy - 32) / 11.0) ** 2 <= 1
    iris = (xx - 32) ** 2 + (yy - 32) ** 2 <= 49
    catch = (xx - 30) ** 2 + (yy - 30) ** 2 <= 2
    img = np.empty((h, w, 3), np.float32)
    img[:] = col(0.85, 0.65, 0.55)
    img[eye] = col(0.9, 0.78, 0.76)  # reddish sclera
    img[iris] = col(0.3, 0.2, 0.12)
    img[catch] = col(1.0, 1.0, 1.0)
    masks = {"eyes": eye.astype(np.float32)}
    out = render(img, EditParams(retouch={"sclera_whitening": 1.0}), masks=masks)
    sclera = eye & ~iris
    a0, a1 = rgb_to_lab(img)[..., 1], rgb_to_lab(out)[..., 1]
    assert a1[sclera].mean() < 0.4 * a0[sclera].mean()
    np.testing.assert_allclose(out[iris & ~catch], img[iris & ~catch], atol=2e-3)
    np.testing.assert_allclose(out[catch], img[catch], atol=2e-3)
    np.testing.assert_allclose(out[~eye], img[~eye], atol=1e-6)
    np.testing.assert_allclose(luminance(out)[sclera], luminance(img)[sclera], rtol=1e-3)


def test_tiled_matches_whole():
    img, _, _ = _backdrop_scene(h=220, w=260)
    p = EditParams(backdrop={"mask": _mask(), "amount": 0.8})
    np.testing.assert_allclose(render(img, p, tile=64), render(img, p, tile=0), atol=1e-4)


def test_plan_sets_backdrop_and_sclera():
    from lumora.ai.plan import EditPlan, apply_plan

    plan = EditPlan.model_validate({"intent": "clean backdrop", "adjustments": {
        "backdrop": {"amount": 0.7, "mask": {"components": [{"shape": {
            "type": "color", "samples": [[0.6, 0.6, 0.6]]}}]}},
        "retouch": {"sclera_whitening": 0.5}}})
    params, _ = apply_plan(EditParams(), plan, set())
    assert params.backdrop.amount == 0.7 and params.retouch.sclera_whitening == 0.5
