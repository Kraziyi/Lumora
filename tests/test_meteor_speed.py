"""Faster meteor residuals with identical results.

Contract: detection output does not change. The neighbour median of up to four frames is
computed with a min/max network instead of a sort, and the noise estimate avoids copies;
both are bit-identical to np.median.
"""

import numpy as np
import pytest

from lumora.multi.meteors import _median_of, _noise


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
