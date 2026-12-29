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
    assert resolve_device(None) == "cpu"  # tests pin LUMORA_DEVICE=cpu
    assert resolve_device("torch-cpu") == "torch-cpu"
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
    assert [r["op"] for r in rep["results"]] == [*gpu_stack.METHODS, "sky_ground", "meteors"]
    assert all(r["cpu_s"] >= 0 and r["max_abs_diff"] == 0 for r in rep["results"])


def test_mean_stays_on_the_cpu_path_for_any_device():
    s = _stack(5)
    np.testing.assert_array_equal(combine(s, "mean", device="torch-cpu"), _cpu(s, "mean"))


@pytest.mark.parametrize("method", ["sigma_clip", "median"])
def test_float16_blocks_are_widened_on_the_device(method):
    s = _stack(12).astype(np.float16)
    got = combine_block(s, method, 2.5, "cpu")
    exp = _cpu(s.astype(np.float32), method)
    assert got.dtype == np.float32
    assert np.abs(got - exp).max() < 1e-3


# ---- alignment on the device ---------------------------------------------------------------

def _smooth(h=60, w=80, seed=1):
    import cv2

    rng = np.random.default_rng(seed)
    small = rng.random((h // 4, w // 4, 3)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("warp", [
    [[1, 0, 1.3], [0, 1, -0.6]],                       # shift
    [[0.9998, -0.0175, 2.0], [0.0175, 0.9998, -1.0]],  # 1 degree, reaches the borders
    [[1, 0, -4.7], [0, 1, 6.2]],                       # far past the borders: reflection
])
def test_warp_rows_matches_opencv(dtype, warp):
    import cv2

    from lumora.accel.stack import warp_rows

    src = _smooth().astype(dtype)
    m = np.array(warp, np.float64)
    exp = cv2.warpAffine(src.astype(np.float32), m, (80, 60), flags=cv2.INTER_LINEAR
                         | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    got = warp_rows(src, m, 60, 80, "torch-cpu").numpy()
    diff = np.abs(got - exp)
    assert got.shape == exp.shape and got.dtype == np.float32
    assert diff.max() < 0.02 and diff.mean() < 2e-3


def test_warp_rows_of_a_band_matches_the_whole_frame():
    import cv2

    from lumora.accel.stack import warp_rows

    src = _smooth()
    m = np.array([[0.9998, -0.0175, 2.0], [0.0175, 0.9998, 20.0]])
    exp = cv2.warpAffine(src, m, (80, 60), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REFLECT)[10:30]
    sm = m.copy()
    sm[:, 2] += sm[:, 1] * 10  # output rows from 10
    sm[1, 2] -= 25             # source band from row 25
    got = warp_rows(src[25:], sm, 20, 80, "torch-cpu").numpy()
    assert np.abs(got - exp).max() < 0.02


def test_downscale_area_matches_opencv_for_integer_factors():
    import cv2

    from lumora.accel.stack import downscale_area

    src = _smooth(60, 90)
    exp = cv2.resize(src, (30, 20), interpolation=cv2.INTER_AREA)
    got = downscale_area(src.astype(np.float16), (30, 20), "torch-cpu")
    np.testing.assert_allclose(got, exp, atol=2e-3)


@pytest.mark.parametrize("half", [False, True])
def test_sky_and_ground_with_alignment_on_the_device_matches_cpu(half):
    from lumora.multi.astro_stack import stack_sky_and_ground
    from tests.synthetic import night_sequence

    frames, mask = night_sequence(n=6, noise=0.004)
    if half:
        frames = [f.astype(np.float16) for f in frames]
    exp = stack_sky_and_ground(frames, mask, 2)
    got = stack_sky_and_ground(frames, mask, 2, device="torch-cpu", strip_mb=0.05)
    for k in ("sky", "ground", "composite"):
        diff = np.abs(got[k] - exp[k])
        assert diff.mean() < 2e-4 and diff.max() < 0.05, (k, diff.mean(), diff.max())


def test_register_sky_with_a_device_downscale_matches_opencv():
    from lumora.accel.stack import downscale_area
    from lumora.multi.astro_stack import register_sky
    from tests.synthetic import night_sequence

    frames, mask = night_sequence(n=4, h=300, w=400, horizon=False, noise=0.002)
    exp = register_sky(frames[0], frames[3], mask, max_side=200)
    got = register_sky(frames[0].astype(np.float16), frames[3].astype(np.float16), mask,
                       max_side=200,
                       downscale=lambda im, size: downscale_area(im, size, "torch-cpu"))
    assert np.abs(got - exp).max() < 0.05


@pytest.mark.parametrize("n", [1, 2, 1001, 1000])
def test_median_and_mad_on_the_device_are_exact(n):
    from lumora.accel.stack import mad_sigma, median_exact
    from lumora.multi.meteors import _noise

    a = np.random.default_rng(n).normal(0, 1, n).astype(np.float32)
    assert median_exact(a, "torch-cpu") == float(np.median(a))
    r = a.reshape(1, -1)
    assert max(mad_sigma(r, "torch-cpu"), 1e-7) == _noise(r)
    assert _noise(r, "torch-cpu") == _noise(r)


def test_meteor_detection_on_the_device_is_identical():
    from lumora.multi.meteors import detect_streaks
    from tests.synthetic import add_streak, night_sequence

    frames, mask = night_sequence(n=5, noise=0.003)
    frames[2] = add_streak(frames[2], (30, 20), (90, 55), peak=0.3)
    rep_cpu, rep_dev = {}, {}
    cpu = detect_streaks(frames, mask, report=rep_cpu, device="cpu")
    dev = detect_streaks(frames, mask, report=rep_dev, device="torch-cpu")
    assert [s.to_dict() for s in dev] == [s.to_dict() for s in cpu] and cpu
    assert rep_dev["noise"] == rep_cpu["noise"] and rep_dev["device"] == "torch-cpu"


@pytest.mark.parametrize("values", [[1, 3, 2], [1, 3, 2, 4], [4, 4, 4, 4]])
def test_sorted_median(values):
    import torch

    from lumora.accel.stack import _sorted_median

    x = torch.tensor(values, dtype=torch.float32)
    assert float(_sorted_median(x)) == np.median(values)


def test_apple_gpu_leaves_the_computer_its_memory(monkeypatch):
    """An Apple GPU works in the computer's own memory: small strips, and what torch keeps for
    later goes back after each registered frame and each stack. Other GPUs keep big strips."""
    import lumora.accel.stack as accel
    import lumora.multi.astro_stack as ms

    freed, strips = [], []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: freed.append(1))
    monkeypatch.setattr(accel, "resolve_device", lambda device: device)
    monkeypatch.setattr(accel, "torch_name", lambda device: "cpu")
    rows = ms._strip_rows
    monkeypatch.setattr(ms, "_strip_rows",
                        lambda n, row, mb: strips.append(mb) or rows(n, row, mb))
    frames = [np.full((40, 30, 3), v, np.float16) for v in (0.1, 0.2, 0.3)]
    want = combine(frames, "median", device="cpu")

    for device, mb, times in (("mps", 64, 1), ("cuda", 256, 0)):
        freed.clear()
        strips.clear()
        np.testing.assert_allclose(combine(frames, "median", device=device), want, atol=1e-6)
        assert strips == [mb] and len(freed) == times

    freed.clear()
    monkeypatch.setattr(ms, "register_sky", lambda ref, f, seen, downscale: np.eye(2, 3))
    ms.register_frames(frames, 0, device="mps")
    assert len(freed) == len(frames)
