"""Optional acceleration preserves linear RGB within 1e-4 and leaves CPU defaults intact."""

import os

import numpy as np
import pytest

from lumora.multi.focus import stack_pyramid
from tests.synthetic import detail_scene, focus_bracket

pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


@pytest.mark.parametrize("crop", [0, 1])
def test_focus_parity(crop):
    frames = [f[crop:, crop:] for f in focus_bracket(detail_scene())]
    expected = stack_pyramid(frames, align=False)
    actual = stack_pyramid(frames, align=False, device=DEVICE)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)


def test_auto_and_oom(monkeypatch):
    import torch

    from lumora.accel import device, focus

    calls = []

    def oom(*args):
        calls.append(args[-1])
        raise torch.OutOfMemoryError

    monkeypatch.setattr(focus, "stack", oom)
    monkeypatch.setattr(device, "torch_device", lambda: "cuda")
    expected = stack_pyramid(focus_bracket(detail_scene()), align=False)
    assert not calls
    monkeypatch.setenv("LUMORA_DEVICE", "auto")
    actual = stack_pyramid(focus_bracket(detail_scene()), align=False)
    assert calls == ["cuda"]
    np.testing.assert_array_equal(actual, expected)
    monkeypatch.setattr(device, "torch_device", lambda: "mps")
    stack_pyramid(focus_bracket(detail_scene()), align=False)
    assert calls == ["cuda"]


def test_warp_stage():
    from lumora.multi.align import align_affine

    frames = focus_bracket(detail_scene(), scales=[1., 1.02, 1.03])
    expected = align_affine(frames)[0]
    actual = align_affine(frames, device=DEVICE)[0]
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
