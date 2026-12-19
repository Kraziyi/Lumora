"""Faster meteor residuals with identical results.

Contract: detection output does not change. The neighbour median of up to four frames is
computed with a min/max network instead of a sort, and the noise estimate avoids copies;
both are bit-identical to np.median.
"""

import numpy as np
import pytest

from lumora.multi.meteors import _median_of, _noise, fast_median


def _arrays(n, seed=0, shape=(37, 53)):
    rng = np.random.default_rng(seed)
    out = [rng.normal(0, 1, shape).astype(np.float32) for _ in range(n)]
    out[0][:5] = out[-1][:5]  # ties
    return out


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_median_of_equals_numpy(n, seed):
    arrs = _arrays(n, seed)
    exp = np.median(np.stack(arrs), axis=0)
    got = _median_of(arrs)
    assert got.dtype == exp.dtype
    np.testing.assert_array_equal(got, exp)


def _previous_noise(r):
    return max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 1e-7)


@pytest.mark.parametrize("seed", [0, 1])
def test_noise_matches_previous(seed):
    r = _arrays(1, seed, (101, 77))[0]
    keep = r.copy()
    assert _noise(r) == _previous_noise(r)
    np.testing.assert_array_equal(r, keep)  # the input is not modified


def test_detection_reports_its_device():
    from lumora.multi.meteors import detect_streaks
    from tests.synthetic import night_sequence

    frames, mask = night_sequence(n=4)
    rep = {}
    detect_streaks(frames, mask, report=rep)
    assert rep["device"] == "cpu"  # tests pin LUMORA_DEVICE=cpu


class _Counting:
    """A frame sequence that counts reads, like `StreamFrames` (a RAW decode per read)."""

    def __init__(self, frames):
        self.frames, self.reads = frames, [0] * len(frames)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        self.reads[i] += 1
        return self.frames[i]


def _busy_sequence(n=10, streaks_per_frame=4):
    from tests.synthetic import add_streak, night_sequence

    frames, mask = night_sequence(n=n, noise=0.003)
    for i in range(n):
        for k in range(streaks_per_frame):
            x = 10 + 35 * k
            frames[i] = add_streak(frames[i], (x, 8 + 3 * i), (x + 30, 30 + 3 * i), peak=0.5)
    # an aircraft on one line through frames 2..5, so some streaks span frames
    for i in range(2, 6):
        frames[i] = add_streak(frames[i], (5 + 25 * (i - 2), 60), (30 + 25 * (i - 2), 64),
                               peak=0.4)
    return frames, mask


def test_each_frame_is_read_a_bounded_number_of_times():
    # Contract: checking candidates against neighbouring frames streams the sequence in
    # order instead of re-reading frames per candidate, so a frame is read at most three
    # times (detection, forward check, backward check), however many candidates there are.
    # Before, every candidate re-read up to seven whole frames (a full RAW decode each in
    # the detect_meteors tool), which made a 16 x 24 MP night take minutes.
    from lumora.multi.meteors import detect_streaks

    frames, mask = _busy_sequence()
    seq = _Counting(frames)
    streaks = detect_streaks(seq, mask)
    assert len(streaks) >= 2 * len(frames)
    assert max(seq.reads) <= 3, seq.reads


def test_streamed_checks_give_the_same_result():
    from lumora.multi.meteors import detect_streaks

    frames, mask = _busy_sequence()
    got = detect_streaks(_Counting(frames), mask)
    exp = detect_streaks(frames, mask)
    assert [s.to_dict() for s in got] == [s.to_dict() for s in exp]
    assert any(s.frames_present > 1 for s in got)


def _median_cases():
    rng = np.random.default_rng(3)
    yield rng.standard_normal(1_000_001).astype(np.float32)  # odd size
    yield rng.standard_normal(1_000_000).astype(np.float32)  # even size
    yield rng.laplace(0, 1, 777_777).astype(np.float32) ** 3  # heavy tails
    yield np.full(500_000, 0.25, np.float32)  # all equal
    yield np.repeat(rng.standard_normal(10).astype(np.float32), 50_001)  # many ties
    yield rng.standard_normal(7).astype(np.float32)  # tiny
    yield rng.standard_normal(300_000).astype(np.float16)
    a = rng.standard_normal(400_000).astype(np.float32)
    a[::1000] = np.inf
    a[1::1000] = -np.inf
    yield a
    b = rng.standard_normal(400_000).astype(np.float32)
    b[12345] = np.nan
    yield b
    yield np.sort(rng.standard_normal(600_000).astype(np.float32))  # ordered input
    yield rng.standard_normal((700, 900)).astype(np.float32)  # 2-D


@pytest.mark.parametrize("sample", [1000, None])
@pytest.mark.parametrize("k", range(11))
def test_fast_median_equals_numpy(k, sample):
    # Contract: the bracketing median (count below a sampled bracket, select inside it) is
    # np.median bit for bit, NaN included, and does not modify its input.
    a = list(_median_cases())[k]
    keep = a.copy()
    exp = np.median(a)
    got = fast_median(a) if sample is None else fast_median(a, sample=sample)
    assert np.asarray(got).dtype == np.asarray(exp).dtype
    np.testing.assert_array_equal(got, exp)
    np.testing.assert_array_equal(a, keep)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_frame_luminance_equals_luminance(dtype):
    from lumora.core.color import luminance
    from lumora.multi.meteors import frame_luminance

    img = np.random.default_rng(4).uniform(0, 1, (601, 37, 3)).astype(dtype)
    got = frame_luminance(img, band=64)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, luminance(img.astype(np.float32)))


def test_torch_cpu_parity_backend_is_explicit_only(monkeypatch):
    from lumora.multi.meteors import detect_streaks
    from tests.synthetic import night_sequence

    monkeypatch.setenv("LUMORA_DEVICE", "torch-cpu")
    frames, mask = night_sequence(n=4)
    rep = {}
    detect_streaks(frames, mask, report=rep)
    assert rep["device"] == "cpu"
    with pytest.raises(ValueError, match="unknown device"):
        detect_streaks(frames, mask, device="no-such-device")


def test_meteor_auto_uses_benchmarked_cuda(monkeypatch):
    from lumora.accel import device
    from lumora.multi.meteors import meteor_device

    monkeypatch.delenv("LUMORA_DEVICE", raising=False)
    monkeypatch.setattr(device, "torch_device", lambda: "cuda")
    assert meteor_device(None) == "cuda"
    monkeypatch.setenv("LUMORA_DEVICE", "cpu")
    assert meteor_device(None) == "cpu"
    assert meteor_device("auto") == "cuda"
    monkeypatch.setattr(device, "torch_device", lambda: "mps")
    assert meteor_device("auto") == "cpu"
