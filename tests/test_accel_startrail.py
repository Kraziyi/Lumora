"""Streaming star trails must preserve the OpenCV reference, including gap interpolation."""

import os
import weakref

import cv2
import numpy as np
import pytest

from lumora.multi.startrail import star_trails
from tests.synthetic import night_sequence

torch = pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


@pytest.mark.parametrize("ground", ["median", "lighten", 3])
@pytest.mark.parametrize("gap", [0, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_rotating_stars(ground, gap, dtype):
    frames, mask = night_sequence(n=40, h=64, w=96, rot_deg=0.5)
    frames = [f.astype(dtype) for f in frames]
    warp = cv2.getRotationMatrix2D((48, 32), 0.5, 1).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (7, 7), 2)
    kwargs = dict(ground=ground, fade=0.6, gap_steps=gap, ground_samples=4)
    args = (frames, [warp] * 39, mask)
    expected = star_trails(*args, **kwargs, device="cpu")
    seen = []
    got = star_trails(*args, **kwargs, device=DEVICE, on_frame=lambda i, f: seen.append(f))
    assert len(seen) == 40
    np.testing.assert_array_equal(seen[-1], got["composite"])
    for k in expected:
        np.testing.assert_allclose(got[k], expected[k], atol=1e-4 if gap else 1e-5, rtol=0)


def test_live_frames_bounded():
    live = weakref.WeakValueDictionary()

    class Frames:
        def __len__(self):
            return 120

        def __getitem__(self, i):
            f = np.full((16, 24, 3), i, np.float32)
            live[id(f)] = f
            assert len(live) <= 10
            return f

    out = star_trails(Frames(), None, None, level=False, device=DEVICE)
    np.testing.assert_array_equal(out["composite"], 119)


def test_large_coordinates_and_highlights():
    width = 6000
    frames = np.zeros((2, 132, width, 3), np.float32)
    frames[0, 120:132:4, 5100::7] = 5
    warp = cv2.getRotationMatrix2D((width / 2, 60), 0.05, 1).astype(np.float32)
    args = (frames, [warp], None)
    cpu = star_trails(*args, gap_steps=1, level=False, device="cpu")
    gpu = star_trails(*args, gap_steps=1, level=False, device=DEVICE)
    np.testing.assert_allclose(gpu["sky"], cpu["sky"], atol=1e-4, rtol=0)


def test_trails_benchmark(monkeypatch):
    from benchmarks import gpu_stack, speed

    monkeypatch.setitem(speed.SIZES, "tiny", (80, 48))
    result = gpu_stack.run("tiny", 4, DEVICE, repeats=1, trails_only=True)
    assert [r["op"] for r in result["results"]] == ["startrail_lighten", "startrail_gap"]
    assert all(r["max_abs_diff"] <= 1e-4 for r in result["results"])
