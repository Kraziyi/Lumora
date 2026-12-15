"""Light-pollution removal corrects the sky only, never the foreground (issue #77).

Synthetic night landscapes from tests.synthetic.night_landscape: stars over dark neutral
ground, a warm light-pollution dome in the lower-left corner, optionally a lit cloud band
just above the horizon or a stepped tree line.
"""

import cv2
import numpy as np
import pytest

from lumora.ai.milky_way import MilkyWayPlan, execute_milky_way
from tests.synthetic import night_landscape


def _starless(img, size=7):
    k = np.ones((size, size), np.uint8)
    return np.dstack([cv2.medianBlur(cv2.morphologyEx(img[..., c], cv2.MORPH_OPEN, k), 5)
                      for c in range(3)])


def _sky_cells(img, sky, n=8):
    """Medians of starless luminance in n x n cells that lie fully in the sky."""
    h, w = sky.shape
    y = _starless(img).mean(axis=2)
    out = []
    for i in range(n):
        for j in range(n):
            sl = (slice(i * h // n, (i + 1) * h // n), slice(j * w // n, (j + 1) * w // n))
            if sky[sl].all():
                out.append(np.median(y[sl]))
    return np.array(out)


# ---- the automatic sky mask -----------------------------------------------------------------

def test_auto_sky_mask_finds_the_horizon():
    from lumora.multi.astro_stack import sky_mask_from_image

    img, sky, _ = night_landscape()
    mask, source = sky_mask_from_image(img)
    assert source == "auto"
    h = sky.shape[0]
    far = np.abs(np.arange(h)[:, None] - 0.7 * h) > 0.04 * h  # away from the horizon
    agree = ((mask > 0.5) == sky)[far & np.ones_like(sky)].mean()
    assert agree > 0.98


def test_all_sky_frame_is_recognised():
    from lumora.multi.astro_stack import sky_mask_from_image
    from tests.synthetic import milky_way_scene

    mask, source = sky_mask_from_image(milky_way_scene(h=240, w=320)[0])
    assert source == "all_sky" and (mask == 1).all()


def test_no_sky_evidence_gives_no_mask():
    from lumora.multi.astro_stack import sky_mask_from_image

    rng = np.random.default_rng(0)
    flat = np.full((240, 320, 3), 0.02, np.float32) + rng.normal(0, 0.001, (240, 320, 3))
    mask, source = sky_mask_from_image(flat.astype(np.float32))
    assert mask is None and source == "none"


# ---- acceptance tests from the issue --------------------------------------------------------

def test_ground_is_bit_exact_and_sky_gradient_drops_without_a_horizon():
    img, sky, _ = night_landscape()
    plan = MilkyWayPlan(remove_gradient=True, glow_strength=0.7, star_reduction=0.3)
    assert plan.horizon is None
    res = execute_milky_way(img, plan)
    out, rep = res["result"], res["report"]
    assert rep["sky"]["source"] == "auto"
    # everything below the feathered mask is untouched, bit for bit
    untouched = res["mask"] == 0
    assert untouched[~sky].mean() > 0.9
    np.testing.assert_array_equal(out[untouched], img[untouched])
    # the dome is mostly gone from the sky
    before, after = _sky_cells(img, sky), _sky_cells(out, sky)
    assert np.ptp(after) < 0.5 * np.ptp(before)


def test_foreground_mean_and_hue_unchanged():
    img, sky, _ = night_landscape()
    res = execute_milky_way(img, MilkyWayPlan(remove_gradient=True, glow_strength=0.7))
    out = res["result"]
    ground = ~sky
    mb, ma = img[ground].mean(axis=0), res["result"][ground].mean(axis=0)
    assert np.abs(ma - mb).max() < 0.01 * mb.mean()
    # no blue shift on the neutral ground
    assert abs(ma[2] / ma.sum() - mb[2] / mb.sum()) < 0.002
    fg = res["report"]["foreground"]
    assert fg["mean_change_pct"] < 1.0 and fg["chroma_shift"] < 0.002
    assert out.dtype == np.float32


def test_no_usable_mask_warns_and_leaves_the_image_alone():
    rng = np.random.default_rng(1)
    yy = np.linspace(0, 1, 240, dtype=np.float32)[:, None, None]
    img = (0.02 + 0.03 * yy + rng.normal(0, 0.001, (240, 320, 3))).astype(np.float32)
    res = execute_milky_way(img, MilkyWayPlan(remove_gradient=True, glow_strength=0.7,
                                              star_reduction=0.5))
    np.testing.assert_array_equal(res["result"], img)
    assert res["report"]["sky"]["source"] == "none"
    assert any("no sky" in w for w in res["report"]["warnings"])


def test_plan_horizon_overrides_the_auto_mask():
    img, sky, _ = night_landscape()
    res = execute_milky_way(img, MilkyWayPlan(horizon=[[0, 0.5], [1, 0.5]]))
    assert res["report"]["sky"]["source"] == "plan"
    rows = slice(int(0.55 * 240), None)  # below the plan's horizon: never touched
    np.testing.assert_array_equal(res["result"][rows], img[rows])


# ---- pitfalls from the Geminids 2026-12-13 set (issue comments) -----------------------------

def _row_chroma(img, sky, rows):
    s = _starless(img)
    t = s.sum(axis=2) + 1e-9
    c = (s[..., 2] - s[..., 0]) / t
    return np.array([np.median(c[r][sky[r]]) for r in rows])


def test_lit_cloud_band_leaves_no_band_edge():
    from lumora.single.gradient import remove_horizon_glow

    img, sky, _ = night_landscape(band=0.04)
    out, removed = remove_horizon_glow(img, sky.astype(np.float32), strength=0.7)
    h = sky.shape[0]
    rows = range(int(0.45 * h), int(0.68 * h))  # across the band, above the horizon
    jump_in = np.abs(np.diff(_row_chroma(img, sky, rows))).max()
    jump_out = np.abs(np.diff(_row_chroma(out, sky, rows))).max()
    assert jump_out <= jump_in + 0.01
    # the subtraction itself is smooth: no row-to-row step in its colour
    rc = _row_chroma(removed + 1e-6, sky, rows)
    assert np.abs(np.diff(rc)).max() < 0.03


def test_stepped_tree_line_leaves_no_block_edge():
    from lumora.single.gradient import remove_horizon_glow

    img, sky, _ = night_landscape(step=0.08)
    _, removed = remove_horizon_glow(img, sky.astype(np.float32), strength=0.7)
    h, w = sky.shape
    y = _starless(removed).mean(axis=2)
    row = y[int(0.55 * h)]  # above both halves of the tree line
    prof = np.convolve(row, np.ones(5) / 5, mode="valid")
    steps = np.abs(np.diff(prof))
    mid = w // 2 - 2
    assert steps[mid - 6:mid + 6].max() < 3 * np.median(steps) + 0.05 * prof.max()


def test_glow_removal_leaves_the_high_sky_alone():
    from lumora.single.gradient import remove_horizon_glow

    img, sky, _ = night_landscape()
    out, _ = remove_horizon_glow(img, sky.astype(np.float32), strength=0.7)
    top = slice(0, int(0.05 * sky.shape[0]))
    np.testing.assert_allclose(out[top], img[top], atol=1e-6)


def test_glow_strength_zero_is_identity_and_glow_is_measured():
    from lumora.single.gradient import horizon_glow_pct, remove_horizon_glow

    img, sky, _ = night_landscape()
    out, _ = remove_horizon_glow(img, sky.astype(np.float32), strength=0.0)
    np.testing.assert_array_equal(out, img)
    flat, sky0, _ = night_landscape(dome=0.0)
    assert horizon_glow_pct(img, sky.astype(np.float32)) > \
        3 * horizon_glow_pct(flat, sky0.astype(np.float32)) + 10


# ---- the decision and the tool ----------------------------------------------------------------

def test_request_measures_sky_and_glow_and_rule_uses_them():
    from lumora.ai.milky_way import MILKY_WAY_TASK, build_milky_way_request

    img, sky, _ = night_landscape()
    req = build_milky_way_request(img)
    assert req.sky_source == "auto" and 60 < req.sky_pct < 80
    assert req.glow_pct > 20
    plan = MILKY_WAY_TASK.fallback(req)
    assert plan.glow_strength == pytest.approx(0.7)
    rng = np.random.default_rng(1)
    flat = (0.02 + rng.normal(0, 0.001, (240, 320, 3))).astype(np.float32)
    none = MILKY_WAY_TASK.fallback(build_milky_way_request(flat))
    assert not none.remove_gradient and none.glow_strength == 0 and none.star_reduction == 0


def test_process_milky_way_reports_sky_and_foreground(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image, write_linear_tiff

    img, sky, _ = night_landscape()
    src = write_linear_tiff(img, tmp_path / "night.tif")
    out = tmp_path / "night_out.tif"
    res = run_tool("process_milky_way", {"input_path": str(src), "output_path": str(out),
                                         "preview": None})
    assert res["sky"]["source"] == "auto" and 60 < res["sky"]["sky_pct"] < 80
    assert 0 < res["sky"]["corrected_pct"] < 85
    assert res["foreground"]["mean_change_pct"] < 1.0
    assert res["warnings"] == []
    got = read_image(out).data
    ground = got[int(0.8 * 240):]
    np.testing.assert_allclose(ground, img[int(0.8 * 240):], atol=1e-6)
