"""The wide-angle sky stack on a torch device matches the CPU path."""

import os

import numpy as np
import pytest

from lumora.multi.astro_stack import register_frames, stack_sky_and_ground
from lumora.multi.skymap import Lens
from tests.synthetic import render_sky, rotation_ypr, sky_catalog

pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


def test_wide_stack_parity():
    lens = Lens.from_focal_mm(14, 720, 480)
    pole, cam = rotation_ypr(0, 40), rotation_ypr(25, 35, 4)
    frames = [render_sky(lens, cam @ pole.T @ rotation_ypr(0, 0, 4.0 * i) @ pole, sky_catalog(),
                         noise=0.001, seed=i).astype(np.float16) for i in range(4)]

    def stack(device, **kw):
        warps = register_frames(frames, 0, None, "wide", lens, device)
        return stack_sky_and_ground(frames, None, 0, "median", device=device, warps=warps,
                                    **kw)["sky"]

    diff = np.abs(stack(DEVICE, strip_mb=0.5) - stack("cpu"))
    assert diff.max() < 0.03 and diff.mean() < 5e-4
