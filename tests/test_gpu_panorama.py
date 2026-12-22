"""A selected GPU must preserve the CPU image, masks and gain estimates."""

import os

import numpy as np
import pytest

pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


@pytest.mark.parametrize("projection", ["spherical", "cylindrical", "plane"])
@pytest.mark.parametrize("seams", [True, False])
@pytest.mark.parametrize("split", [False, True])
def test_pano_stage(projection, seams, split):
    from lumora.multi.panorama import render_panorama
    from tests.test_panorama import GAINS, YAWS, pano_frames, pano_world, true_model

    frames, f = pano_frames(pano_world(), YAWS, gains=GAINS)
    model = true_model(frames, f)
    skies = None
    if split:  # the light on the land and in the sky changed apart
        h, w = frames[0].shape[:2]
        sky = np.clip((h * 0.5 - np.mgrid[:h, :w][0]) / 4, 0, 1).astype(np.float32)
        skies = [sky] * len(frames)
        frames = [f * (1 + 0.12 * i * (1 - sky[..., None])).astype(np.float32)
                  for i, f in enumerate(frames)]
    expected = render_panorama(frames, model, projection, seams=seams, skies=skies)
    actual = render_panorama(frames, model, projection, seams=seams, skies=skies, device=DEVICE)
    assert (expected["ground_gains"] is not None) == split
    assert (actual["ground_gains"] is None) == (expected["ground_gains"] is None)
    for key in expected:
        if expected[key] is None:
            continue
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-4, rtol=0)
