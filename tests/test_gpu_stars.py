"""Optional acceleration preserves linear RGB within 1e-4 and leaves CPU defaults intact."""

import os

import numpy as np
import pytest

from lumora.single.stars import reduce_stars, separate_stars
from tests.test_star_separation import coloured_field

pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


@pytest.mark.parametrize("fwhm", [2., 3., 4.])
def test_star_parity(fwhm):
    img = coloured_field(fwhm=fwhm)[0]
    expected = separate_stars(img, fwhm)
    actual = separate_stars(img, fwhm, device=DEVICE)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
    a, b = (layers[1].max(axis=2) > 1e-5 for layers in [actual, expected])
    assert (a & b).sum() / (a | b).sum() >= 0.99
    np.testing.assert_allclose(reduce_stars(img, 0.6, fwhm, device=DEVICE),
                               reduce_stars(img, 0.6, fwhm), atol=1e-4, rtol=0)


def test_auto_and_oom(monkeypatch):
    import torch

    from lumora.accel import device, stars

    calls = []

    def oom(*args):
        calls.append(args[-1])
        raise torch.OutOfMemoryError

    monkeypatch.setattr(stars, "extract", oom)
    monkeypatch.setattr(device, "torch_device", lambda: "cuda")
    expected = separate_stars(coloured_field()[0])
    assert not calls
    monkeypatch.setenv("LUMORA_DEVICE", "auto")
    actual = separate_stars(coloured_field()[0])
    assert calls == ["cuda"]
    np.testing.assert_array_equal(actual, expected)
    monkeypatch.setattr(device, "torch_device", lambda: "mps")
    separate_stars(coloured_field()[0])
    assert calls == ["cuda"]
