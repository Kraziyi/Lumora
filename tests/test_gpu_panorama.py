"""A selected GPU must preserve the CPU image, masks and gain estimates."""

import os

import numpy as np
import pytest

pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


@pytest.mark.parametrize("projection", ["spherical", "cylindrical", "plane"])
@pytest.mark.parametrize("seams", [True, False])
def test_pano_stage(projection, seams):
    from lumora.multi.panorama import render_panorama
    from tests.test_panorama import GAINS, YAWS, pano_frames, pano_world, true_model

    frames, f = pano_frames(pano_world(), YAWS, gains=GAINS)
    model = true_model(frames, f)
    expected = render_panorama(frames, model, projection, seams=seams)
    actual = render_panorama(frames, model, projection, seams=seams, device=DEVICE)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-4, rtol=0)
