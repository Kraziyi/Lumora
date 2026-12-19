"""Diffusion preserves star colour, sky flux and the foreground."""

import numpy as np
import pytest

from lumora.single.glow import soft_star_glow


@pytest.mark.parametrize("scale", [1, 2])
def test_ranked_diffusion(scale):
    img = np.full((160 * scale, 240 * scale, 3), .05, np.float32)
    colour = np.array([.8, .6, .3], np.float32)
    for i in range(4):
        y, x = 80 * scale, (30 + i * 60) * scale
        img[y:y + scale, x:x + scale] += colour / (1 + i)**2
    params = dict(bright_fraction=.24, taper=.001, fwhm=3 * scale)
    glow = soft_star_glow(img, glow_strength=.8, **params) - img
    halo = glow[80 * scale, 35 * scale]
    assert halo.min() > 0
    np.testing.assert_allclose(halo / halo.max(), colour / colour.max(), atol=.001)
    assert not glow[:, 120 * scale:].any()
    faded = soft_star_glow(img, small_star_fade=.5, **params)
    assert faded.min() >= .05
    assert faded[80 * scale, 90 * scale, 0] < img[80 * scale, 90 * scale, 0]
    assert (faded - .05).sum() == pytest.approx((img - .05).sum(), rel=.035)
