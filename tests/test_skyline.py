"""Sky/ground blending along the real skyline (#66). Synthetic data only."""

import numpy as np
import pytest

from lumora.core.color import luminance
from tests.synthetic import night_sequence


def _windy_tree_night(n=8, h=240, w=320, seed=4):
    """Untracked night with a dark tree standing above the horizon: the trunk is solid, the
    canopy semi-transparent and swaying a pixel per frame. Returns frames, the horizon mask
    (the tree counts as sky, as a mask that misses it would) and the tree's footprint."""
    frames, mask = night_sequence(n=n, h=h, w=w, seed=seed, rot_deg=0.4, shift=(2.0, 0.8))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    top = int(np.argmax(mask[:, 160] < 0.5))  # horizon row under the tree
    rng = np.random.default_rng(seed)
    footprint = np.zeros((h, w), bool)
    out = []
    for f in frames:
        dx = rng.choice([-1.0, 0.0, 1.0])
        cx = 160 + dx
        canopy = np.clip(1 - np.hypot((xx - cx) / 14, (yy - (top - 28)) / 12), 0, 1) ** 0.5
        trunk = (np.abs(xx - 160) < 2.5) & (yy > top - 20) & (yy <= top)
        cover = np.maximum(canopy * 0.9, trunk.astype(np.float32))[..., None]
        out.append((f * (1 - cover) + 0.006 * cover).astype(np.float32))
        footprint |= (canopy > 0.5) | trunk
    return out, mask, footprint & (mask > 0.5)


def _stacks(frames, mask):
    from lumora.multi.astro_stack import stack_sky_and_ground

    return stack_sky_and_ground(frames, mask, len(frames) // 2, "median")


def test_tree_comes_from_the_as_shot_stack_without_smears():
    import cv2

    from lumora.multi.skyline import blend_sky_and_ground

    frames, mask, tree = _windy_tree_night()
    layers = _stacks(frames, mask)
    # without knowing the land: the trees are smeared along the stars
    smeared = _stacks(frames, None)["sky"]
    old = smeared * mask[..., None] + layers["ground"] * (1 - mask[..., None])
    new, report = blend_sky_and_ground(layers["sky"], layers["ground"], mask)
    shot = luminance(layers["ground"])
    # the tree is where it stood, as dark as in the as-shot stack
    assert np.abs(luminance(new)[tree] - shot[tree]).max() < 1e-6
    assert luminance(old)[tree].mean() > shot[tree].mean() * 1.15  # the old seam lightened it
    # no dark smear next to the tree: around it the sky keeps the sky's background level
    near = cv2.dilate(tree.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    ring = near & ~cv2.dilate(tree.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) \
        & (mask > 0.5)
    sky_bg = np.median(cv2.medianBlur(luminance(layers["sky"]), 5)[mask > 0.5])
    dark_new = (cv2.medianBlur(luminance(new), 5)[ring] < 0.7 * sky_bg).mean()
    dark_old = (cv2.medianBlur(luminance(old), 5)[ring] < 0.7 * sky_bg).mean()
    assert dark_new < 0.02 and dark_old > dark_new
    assert report["occluder_pct"] > 0 and report["seam_contrast_pct"] < 3.0


def test_ground_is_the_as_shot_stack_and_far_sky_the_registered_one():
    from lumora.multi.skyline import blend_sky_and_ground, blend_weight

    frames, mask = night_sequence(n=6, h=200, w=280, seed=1, rot_deg=0.3)
    layers = _stacks(frames, mask)
    new, _ = blend_sky_and_ground(layers["sky"], layers["ground"], mask)
    ground = mask <= 0.5
    np.testing.assert_array_equal(new[ground], layers["ground"][ground])
    far = blend_weight(mask, 15.0) >= 1.0  # well above the skyline and anything on it
    np.testing.assert_array_equal(new[far], layers["sky"][far])
    assert far.mean() > 0.3


def test_horizon_step_measures_the_largest_skyline_jump():
    from lumora.multi.skyline import horizon_step_px

    m = np.ones((50, 40), np.float32)
    m[30:, :20] = 0
    m[22:, 20:] = 0
    assert horizon_step_px(m) == 8
    assert horizon_step_px(np.ones((10, 10), np.float32)) == 0


def test_execute_astro_reports_the_skyline_and_keeps_the_plan_horizon():
    from lumora.ai.astro import AstroPlan, execute_astro

    frames, _, _ = _windy_tree_night()
    plan = AstroPlan(reference=4, method="median", horizon=[[0, 0.6], [1, 0.6]])
    out = execute_astro(frames, plan)
    assert out["skyline"]["horizon_step_px"] == 0  # the plan's straight horizon was used
    rows = slice(int(0.6 * 240) + 2, None)
    np.testing.assert_array_equal(out["composite"][rows], out["ground"][rows])
    flat = execute_astro(frames, plan.model_copy(update={"separate_ground": False}))
    assert "skyline" not in flat


@pytest.mark.parametrize("band", [3.0, 6.0])
def test_blend_weight_ramps_above_the_band(band):
    from lumora.multi.skyline import blend_weight

    m = np.ones((60, 10), np.float32)
    m[40:] = 0
    wgt = blend_weight(m, band)
    col = wgt[:, 5]
    assert (col[40:] == 0).all() and col[40 - int(band) + 1] == 0
    assert col[40 - int(2 * band) - 2] == pytest.approx(1.0, abs=1e-3)
    assert np.all(np.diff(col[:40]) <= 1e-6)  # falls monotonically towards the ground


def test_the_matte_says_where_the_sky_stack_was_used():
    from lumora.multi.skyline import blend_sky_and_ground

    sky = np.full((80, 120, 3), 0.2, np.float32)
    ground = np.full((80, 120, 3), 0.1, np.float32)
    mask = np.zeros((80, 120), np.float32)
    mask[:50] = 1
    out, report = blend_sky_and_ground(sky, ground, mask)
    m = report["matte"]
    assert m.shape == mask.shape and m[0].min() == 1 and m[50:].max() == 0
    np.testing.assert_allclose(out, ground + (sky - ground) * m[..., None], atol=1e-6)
