"""Alignment on an area that does not move, for night frames whose sky, light and subject
differ (tests.synthetic.night_focus_pair)."""

import numpy as np
import pytest

from lumora.multi.align import ecc_affine
from lumora.multi.patch_align import align_patches
from tests.synthetic import night_focus_pair


@pytest.fixture(scope="module")
def pair():
    return night_focus_pair()


def _error_px(warp, truth, where):
    """Largest distance between two warps over the pixels of `where`."""
    y, x = np.nonzero(where > 0.5)
    p = np.stack([x, y, np.ones_like(x)]).astype(np.float64)
    return float(np.hypot(*((warp - truth) @ p)).max())


def test_ground_alignment_ignores_moving_stars_light_and_the_person(pair):
    (a, b), t = pair
    al = align_patches(a, b, t["ground"])
    assert al.ok, al.reason
    assert _error_px(al.warp, t["warp"], t["ground"]) < 0.5
    assert al.scale == pytest.approx(1.002, abs=3e-4)
    assert al.residual_px < 0.5 and al.agree_pct > 85
    whole, _ = ecc_affine(a, b)
    assert _error_px(whole, t["warp"], t["ground"]) > 1.0  # what a whole-frame fit does


@pytest.mark.parametrize("scale, shift", [(1.0, (0.0, 0.0)), (0.99, (-12.0, 7.0)),
                                          (1.02, (15.0, 15.0))])
def test_ground_alignment_over_a_range_of_moves(scale, shift):
    (a, b), t = night_focus_pair(scale=scale, shift=shift, seed=3)
    al = align_patches(a, b, t["ground"])
    assert al.ok and _error_px(al.warp, t["warp"], t["ground"]) < 1.0


def test_alignment_residual_tells_a_bad_fit_from_a_good_one():
    (a, b), t = night_focus_pair(parallax=4.0)  # no single warp fits both halves
    al = align_patches(a, b, t["ground"])
    assert not al.ok and "patches" in al.reason


def test_unrelated_frames_do_not_align(pair):
    (a, _), t = pair
    (_, other), _ = night_focus_pair(seed=11)
    assert not align_patches(a, other, t["ground"]).ok


def test_an_area_without_detail_does_not_align(pair):
    (_, _), t = pair
    flat = np.full((480, 720, 3), 0.02, np.float32)
    al = align_patches(flat, flat, t["ground"])
    assert not al.ok and al.patches == 0
