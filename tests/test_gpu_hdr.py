"""Optional acceleration preserves linear RGB within 1e-4 and leaves CPU defaults intact."""

import os

import numpy as np
import pytest

from lumora.multi.hdr import merge_radiance
from tests.synthetic import bracket, hdr_scene

pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


@pytest.mark.parametrize("ghost", [False, True])
def test_hdr_parity(ghost):
    exposures = [0.25, 1., 4.]
    frames = bracket(hdr_scene(), exposures, movers=[(35, 10), (35, 50), (35, 90)])
    for i, frame in enumerate(frames):
        frame[:2] = 1 + i
    expected = merge_radiance(frames, exposures, align=False, deghost=ghost)
    actual = merge_radiance(frames, exposures, align=False, deghost=ghost, device=DEVICE)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)


def test_auto_and_oom(monkeypatch):
    import torch

    from lumora.accel import device, hdr

    calls = []

    def oom(*args):
        calls.append(args[-1])
        raise torch.OutOfMemoryError

    monkeypatch.setattr(hdr, "merge", oom)
    monkeypatch.setattr(device, "torch_device", lambda: "cuda")
    expected = merge_radiance(bracket(hdr_scene(), [1., 2.]), [1., 2.], align=False)
    assert not calls
    monkeypatch.setenv("LUMORA_DEVICE", "auto")
    actual = merge_radiance(bracket(hdr_scene(), [1., 2.]), [1., 2.], align=False)
    assert calls == ["cuda"]
    np.testing.assert_array_equal(actual, expected)
    monkeypatch.setattr(device, "torch_device", lambda: "mps")
    merge_radiance(bracket(hdr_scene(), [1., 2.]), [1., 2.], align=False)
    assert calls == ["cuda"]


def test_deghost_strip_boundaries(monkeypatch):
    from lumora.accel import hdr

    monkeypatch.setattr(hdr, "STRIP_PIXELS", 1024)
    frames = list(np.random.default_rng(1).random((3, 129, 201, 3), dtype=np.float32))
    times = [0.02, 0.1, 0.4]
    expected = merge_radiance(frames, times, align=False, deghost=True)
    actual = merge_radiance(frames, times, align=False, deghost=True, device=DEVICE)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
