"""PyTorch stacking backend: matches the NumPy path within tolerance.

Runs the torch kernels on the CPU device, so it needs only the optional `torch`; the same
code runs on CUDA / MPS. `benchmarks/gpu_stack.py` times and compares both paths on a real GPU.
"""

import numpy as np
import pytest

from lumora.accel.stack import resolve_device
from lumora.multi.astro_stack import combine

torch = pytest.importorskip("torch")
from lumora.accel.stack import combine_block  # noqa: E402


def _stack(n, seed=0, h=40, w=50):
    rng = np.random.default_rng(seed)
    s = (0.1 + rng.normal(0, 0.01, (n, h, w, 3))).astype(np.float32)
    s[n // 2, 5:8, 10:40] = 3.0  # plane
    s[0, 20:22] = 1.2
    return s


def _cpu(stack, method):
    return combine(stack, method)


@pytest.mark.parametrize("n", [5, 8, 31])
def test_median_matches_numpy_for_odd_and_even_counts(n):
    s = _stack(n)
    np.testing.assert_allclose(combine_block(s, "median", 2.5, "cpu"), _cpu(s, "median"),
                               rtol=0, atol=1e-7)


def test_mean_matches_numpy():
    s = _stack(17)
    np.testing.assert_allclose(combine_block(s, "mean", 2.5, "cpu"), _cpu(s, "mean"),
                               rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("n", [6, 20])
def test_sigma_clip_matches_numpy_and_rejects_outliers(n):
    s = _stack(n)
    got = combine_block(s, "sigma_clip", 2.5, "cpu")
    exp = _cpu(s, "sigma_clip")
    diff = np.abs(got - exp)
    assert diff.mean() < 1e-6 and diff.max() < 1e-3
    if n >= 10:  # with few frames one outlier inflates sigma too much to be rejected
        assert abs(float(got[6, 20, 0]) - 0.1) < 0.02


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        combine_block(_stack(3), "max", 2.5, "cpu")


def test_resolve_device():
    assert resolve_device(None) == "cpu"
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("auto") in {"cpu", "cuda", "mps"}


def test_auto_device_matches_cpu_path():
    s = _stack(9)
    got = combine(list(s), "sigma_clip", device="auto", strip_mb=0.05)
    diff = np.abs(got - combine(s, "sigma_clip"))
    assert diff.max() < 1e-3


def test_gpu_benchmark_reports_every_op(monkeypatch):
    from benchmarks import gpu_stack, speed

    monkeypatch.setitem(speed.SIZES, "tiny", (40, 30))
    rep = gpu_stack.run("tiny", 4, "cpu", repeats=1)
    assert [r["op"] for r in rep["results"]] == [*gpu_stack.METHODS, "sky_ground"]
    assert all(r["cpu_s"] >= 0 and r["max_abs_diff"] == 0 for r in rep["results"])


def test_mean_stays_on_the_cpu_path_for_any_device():
    s = _stack(5)
    np.testing.assert_array_equal(combine(s, "mean", device="no-such-device"), _cpu(s, "mean"))


@pytest.mark.parametrize("method", ["sigma_clip", "median"])
def test_float16_blocks_are_widened_on_the_device(method):
    s = _stack(12).astype(np.float16)
    got = combine_block(s, method, 2.5, "cpu")
    exp = _cpu(s.astype(np.float32), method)
    assert got.dtype == np.float32
    assert np.abs(got - exp).max() < 1e-3
