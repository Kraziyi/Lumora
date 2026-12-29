"""Strip-wise stacking: same result as stacking the whole array at once, bounded memory.

Contract (users see no change in output, only in time and memory):
- `combine` accepts an N x H x W x C array or a sequence of N frames and returns exactly
  what the whole-array kernels return, for every method.
- Peak memory of `combine` and `stack_sky_and_ground` stays near the size of the outputs,
  independent of the number of frames (the old code held several copies of all frames).
- `stack_sky_and_ground` warps each frame strip by strip; the result matches warping whole
  frames up to OpenCV's sub-pixel fixed-point rounding.
"""

import tracemalloc

import cv2
import numpy as np
import pytest

from lumora.multi.astro_stack import (
    combine,
    register_sky,
    sigma_clip_mean,
    stack_sky_and_ground,
)
from lumora.multi.skywarp import SkyWarp
from tests.synthetic import night_sequence


def _frames(n=24, h=90, w=70, seed=0):
    rng = np.random.default_rng(seed)
    frames = [(0.1 + rng.normal(0, 0.01, (h, w, 3))).astype(np.float32) for _ in range(n)]
    frames[n // 2][10:14, 20:60] = 3.0  # a plane trail
    frames[-1][40:44, :] = 1.5
    return frames


def _whole(stack, method, kappa=2.5):
    if method == "sigma_clip":
        return sigma_clip_mean(stack, kappa)
    if method == "median":
        return np.median(stack, axis=0).astype(np.float32)
    return stack.mean(axis=0).astype(np.float32)


@pytest.mark.parametrize("method", ["sigma_clip", "median", "mean"])
@pytest.mark.parametrize("strip_mb", [0.01, 0.2, 64])
def test_combine_in_strips_equals_whole_array(method, strip_mb):
    frames = _frames()
    expected = _whole(np.stack(frames), method)
    got = combine(frames, method, strip_mb=strip_mb)
    assert got.dtype == np.float32 and got.shape == frames[0].shape
    np.testing.assert_array_equal(got, expected)


def test_combine_accepts_an_array_and_2d_frames():
    frames = _frames(n=7)
    stack = np.stack(frames)
    np.testing.assert_array_equal(combine(stack, "median", strip_mb=0.01),
                                  _whole(stack, "median"))
    lum = [f[..., 1] for f in frames]
    np.testing.assert_array_equal(combine(lum, "sigma_clip", strip_mb=0.01),
                                  _whole(np.stack(lum), "sigma_clip"))


def test_combine_is_the_same_with_any_number_of_workers():
    frames = _frames()
    one = combine(frames, "sigma_clip", strip_mb=0.01, workers=1)
    many = combine(frames, "sigma_clip", strip_mb=0.01, workers=4)
    np.testing.assert_array_equal(one, many)


def test_combine_rejects_unknown_method():
    with pytest.raises(ValueError):
        combine(_frames(n=3), "max")


def _peak_bytes(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_combine_memory_does_not_grow_with_frame_count():
    n = 100
    frames = _frames(n=n, h=200, w=150)
    sequence = n * frames[0].nbytes
    peak = _peak_bytes(lambda: combine(frames, "sigma_clip", strip_mb=0.05, workers=2))
    # the output plus a few small strips per worker; the whole-array kernel held more than
    # five copies of all 100 frames
    assert peak < 0.1 * sequence


def _reference_stack(frames, mask, ref_index, method):
    """Warp whole frames, then combine whole arrays; and where every frame shows sky (what
    stands in elsewhere is tested in test_sky_gaps)."""
    h, w = frames[0].shape[:2]
    reg, shown = [], cv2.erode(mask, np.ones((21, 21)))
    for i, f in enumerate(frames):
        if i == ref_index:
            reg.append(f)
            continue
        warp = SkyWarp.rigid(register_sky(frames[ref_index], f, mask), h, w)
        maps = warp.maps()
        reg.append(cv2.remap(f, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
        moved = cv2.remap(cv2.erode(mask, np.ones((21, 21))), *maps, cv2.INTER_LINEAR)
        shown = np.minimum(shown, moved * warp.covered(maps))
    sky = _whole(np.stack(reg), method)
    ground = _whole(np.stack(frames), method)
    mm = mask[..., None]
    return sky, ground, sky * mm + ground * (1 - mm), shown > 0.99


@pytest.mark.parametrize("method", ["sigma_clip", "median"])
def test_stack_sky_and_ground_matches_whole_frame_warping(method):
    frames, mask = night_sequence(n=6, noise=0.004)
    sky, ground, comp, shown = _reference_stack(frames, mask, 2, method)
    out = stack_sky_and_ground(frames, mask, ref_index=2, method=method, strip_mb=0.02)
    np.testing.assert_array_equal(out["ground"], ground)
    for got, exp in ((out["sky"], sky), (out["composite"], comp)):
        assert shown.mean() > 0.35
        diff = np.abs(got - exp)[shown]
        assert diff.max() < 2e-3 and diff.mean() < 1e-5


def test_stack_sky_and_ground_memory_does_not_grow_with_frame_count():
    frames, mask = night_sequence(n=30, h=160, w=200)
    sequence = len(frames) * frames[0].nbytes
    peak = _peak_bytes(lambda: stack_sky_and_ground(frames, mask, 0, strip_mb=0.05, workers=2))
    # sky, ground and composite plus registration scratch; the old path held the
    # registered copies and several stacked copies of all 30 frames
    assert peak < 0.35 * sequence


def _previous_sigma_clip(stack, kappa=2.5, iters=3):
    data = stack.astype(np.float32)
    mask = np.ones(data.shape, dtype=bool)
    for _ in range(iters):
        cnt = np.maximum(mask.sum(axis=0), 1)
        mean = np.where(mask, data, 0).sum(axis=0) / cnt
        var = np.where(mask, (data - mean) ** 2, 0).sum(axis=0) / cnt
        new = np.abs(data - mean) <= kappa * np.sqrt(var) + 1e-12
        if (new == mask).all():
            break
        mask = new
    cnt = np.maximum(mask.sum(axis=0), 1)
    return (np.where(mask, data, 0).sum(axis=0) / cnt).astype(np.float32)


@pytest.mark.parametrize("kappa", [1.5, 2.5, 3.0])
def test_sigma_clip_kernel_matches_the_previous_kernel(kappa):
    stack = np.stack(_frames(n=15))
    np.testing.assert_array_equal(sigma_clip_mean(stack, kappa), _previous_sigma_clip(stack, kappa))
