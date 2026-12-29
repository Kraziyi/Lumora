"""A moved frame's own land and edge must not show in the sky stack (found on a real burst of 5
frames: shadows of the mountain and the trees above the ridge). Synthetic data only."""

import cv2
import numpy as np
import pytest

from lumora.ai.astro import AstroPlan, execute_astro
from lumora.core.color import luminance
from lumora.multi.astro_stack import stack_sky_and_ground
from tests.synthetic import night_sequence

H, W = 400, 600


def _peak_night(n=4, step=(9.0, 5.0), levels=None):
    """An untracked night whose stars move far between frames, behind a peak with trees."""
    sky, _ = night_sequence(n, H, W, 900, rot_deg=0.0, shift=step, noise=0.002, horizon=False)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ridge = H * (0.72 - 0.3 * np.clip(1 - np.abs(xx - 300) / 170, 0, 1))
    trees = np.clip(1 - np.abs((xx % 60) - 30) / 8, 0, 1) * 26 * (np.abs(xx - 300) > 180)
    is_sky = yy < ridge - trees
    levels = levels or [1.0] * n
    return [np.where(is_sky[..., None], f * k, 0.004).astype(np.float32)
            for f, k in zip(sky, levels, strict=True)], is_sky


def _background(img):
    return cv2.medianBlur(luminance(img).astype(np.float32), 5)


@pytest.mark.parametrize("registration", ["rigid", "wide"])
@pytest.mark.parametrize("method", ["sigma_clip", "median"])
def test_no_shadow_of_the_ridge_in_the_sky(registration, method):
    frames, is_sky = _peak_night()
    layers = execute_astro(frames, AstroPlan(reference=0, method=method,
                                             registration=registration), device="cpu")
    clear = cv2.erode(is_sky.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    usual = float(np.median(_background(frames[0])[clear]))
    assert _background(layers["composite"])[clear].min() > 0.75 * usual
    # and the land itself stays as shot
    land = cv2.erode((~is_sky).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    np.testing.assert_allclose(layers["composite"][land], 0.004, atol=1e-6)


def test_no_step_where_a_frame_ends():
    """Frames of a brightening sky: the strip only the reference shows has the stack's level."""
    frames, _ = _peak_night(n=3, step=(-40.0, 0.0), levels=[0.8, 1.0, 1.2])
    frames = [f[:200] for f in frames]  # sky only
    warps = [np.float64([[1, 0, d], [0, 1, 0]]) for d in (0, -40, -80)]
    stack = stack_sky_and_ground(frames, None, 0, "mean", warps=[None, *warps[1:]])["sky"]
    y = _background(stack)[60:160]
    strip, rest = np.median(y[:, 5:35]), np.median(y[:, 90:200])
    assert strip == pytest.approx(rest, rel=0.03)


def test_stars_next_to_the_edge_are_not_mirrored():
    frames, _ = _peak_night(n=2, step=(-40.0, 0.0))
    frames = [f[:200] for f in frames]
    frames[1][60:63, 10:13] = 5.0  # reflected at the border this would show again left of it
    stack = stack_sky_and_ground(frames, None, 0, "mean", warps=[
        None, np.float64([[1, 0, -40], [0, 1, 0]])])["sky"]
    assert stack[61, 51, 1] > 2 and stack[55:68, :38, 1].max() < 1


def test_a_gap_keeps_the_grain_of_the_frames_that_are_left():
    """Three frames, one of them ends at x = 60: there the median of the other two counts, not
    the reference twice."""
    rng = np.random.default_rng(0)
    frames = [rng.normal(0.1, 0.01, (160, 400, 3)).astype(np.float32) for _ in range(3)]
    still, moved = np.float64([[1, 0, 0], [0, 1, 0]]), np.float64([[1, 0, -60], [0, 1, 0]])
    for method in ("median", "sigma_clip"):
        sky = stack_sky_and_ground(frames, None, 0, method, warps=[None, still, moved])["sky"]
        assert sky[:, 2:58].std() < 0.0075  # two frames: 0.0071; the reference alone: 0.01


def test_strips_do_not_matter():
    frames, is_sky = _peak_night()
    mask = is_sky.astype(np.float32)
    a = stack_sky_and_ground(frames, mask, 1)
    b = stack_sky_and_ground(frames, mask, 1, strip_mb=0.05)
    np.testing.assert_allclose(a["sky"], b["sky"], atol=1e-6)


def test_the_device_path_fills_the_same_gaps():
    pytest.importorskip("torch")
    frames, is_sky = _peak_night()
    mask = is_sky.astype(np.float32)
    a = stack_sky_and_ground(frames, mask, 1, "median", device="cpu")["composite"]
    b = stack_sky_and_ground(frames, mask, 1, "median", device="torch-cpu")["composite"]
    assert np.percentile(np.abs(a - b), 99.5) < 2e-3
