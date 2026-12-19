"""A selected GPU must preserve the CPU image, masks and gain estimates."""

import os

import numpy as np
import pytest

pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


@pytest.mark.parametrize("name", ["gradient", "background", "emission"])
def test_sky_stage(name):
    from lumora.single.background import remove_background
    from lumora.single.emission import enhance_emission
    from lumora.single.gradient import remove_sky_gradient
    from tests.synthetic import emission_scene

    img, parts = emission_scene()
    mask = np.ones(img.shape[:2], np.float32)
    mask[-30:] = 0
    mask[-31] = 0.4

    def run(device):
        if name == "gradient":
            return remove_sky_gradient(img, mask, device=device)
        if name == "background":
            result = remove_background(img, mask, device=device)
            return result["result"], result["background"]
        return enhance_emission(img, 4, parts["guide"], mask, device=device)[:2]

    for a, b in zip(run("cpu"), run(DEVICE), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=0)


def test_soft_glow():
    from lumora.single.glow import soft_star_glow
    from tests.test_star_separation import coloured_field

    img = coloured_field()[0]
    mask = np.ones(img.shape[:2], np.float32)
    mask[-35:] = 0
    np.testing.assert_array_equal(soft_star_glow(img), img)
    kw = dict(mask=mask, glow_strength=.5, small_star_fade=.35, bright_fraction=.1)
    expected = soft_star_glow(img, **kw, device="cpu")
    actual = soft_star_glow(img, **kw, device=DEVICE)
    np.testing.assert_array_equal(actual[-35:], img[-35:])
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
    assert np.max(actual - img) > .0001
    assert np.min(actual - img) < -.001
