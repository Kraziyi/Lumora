"""A star-registered sky joined to a foreground shot on its own."""

import json

import cv2
import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.multi.sky_join import join, locate, refine_skyline, shift_warp
from tests.synthetic import sky_and_foreground


def _background(img, sky):
    """Star-free brightness of the sky up to the ridge."""
    from lumora.multi.panorama import _fill_holes

    x = _fill_holes(img.astype(np.float32), sky)
    return luminance(cv2.GaussianBlur(cv2.medianBlur(x, 5), (0, 0), 1.5))


def _errors(out, t, near=(1, 25)):
    """Relative error of the sky background in a strip above the ridge (H x W values)."""
    sky = t["mask"] > 0.5
    d = cv2.distanceTransform(sky.astype(np.uint8), cv2.DIST_L2, 5)
    e = _background(out, sky) / _background(t["truth"], sky) - 1
    return e[(d > near[0]) & (d <= near[1])]


@pytest.fixture(scope="module")
def plain():
    t = sky_and_foreground()
    return t, join(t["sky"], t["ground"], t["rough"])


def test_no_ghost_of_the_smeared_land_above_the_ridge(plain):
    t, r = plain
    pasted = np.where(t["mask"][..., None] > 0.5, 3 * t["sky"], t["ground"])
    assert np.percentile(np.abs(_errors(pasted, t)), 90) > 0.1  # what a plain paste leaves
    assert abs(np.median(_errors(r["image"], t))) < 0.03
    assert np.percentile(np.abs(_errors(r["image"], t)), 90) < 0.05
    assert 5 < r["report"]["reach_px"] < 40


def test_the_land_is_untouched_and_the_far_sky_only_scaled(plain):
    t, r = plain
    d = cv2.distanceTransform((t["mask"] < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    assert np.array_equal(r["image"][d > 4], t["ground"][d > 4])
    ratio = r["image"][:60] / np.maximum(t["sky"][:60], 1e-6)
    assert np.ptp(ratio) < 1e-3
    assert r["report"]["match_ev"] == pytest.approx(np.log2(3), abs=0.06)


def test_stars_near_the_ridge_are_round_and_as_bright_as_further_up(plain):
    t, r = plain
    d = cv2.distanceTransform((t["mask"] > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    strip = (d > 4) & (d < 14)

    def detail(img):
        y = luminance(img)
        return (y - cv2.medianBlur(y.astype(np.float32), 5))[strip]

    a, b = detail(r["image"]), detail(t["truth"])
    star = b > 0.02
    assert star.sum() > 30
    assert np.corrcoef(a[star], b[star])[0, 1] > 0.9
    assert np.median(a[star] / b[star]) == pytest.approx(1, abs=0.2)


def test_no_rim_along_the_edge(plain):
    t, r = plain
    edge = cv2.dilate(t["mask"], np.ones((3, 3))) != cv2.erode(t["mask"], np.ones((3, 3)))
    low = np.minimum(luminance(t["truth"]), cv2.erode(luminance(t["truth"]), np.ones((5, 5))))
    high = cv2.dilate(luminance(t["truth"]), np.ones((5, 5)))
    y = luminance(r["image"])
    assert (y[edge] > 1.15 * high[edge] + 0.004).mean() < 0.015
    assert (y[edge] < 0.85 * low[edge] - 0.004).mean() < 0.015


def test_the_skyline_is_exact_and_keeps_thin_trees(plain):
    t, _ = plain
    line = refine_skyline(t["ground"], t["rough"])
    wrong = line.sky != (t["mask"] > 0.5)
    assert wrong.mean() < 0.002
    assert ((t["rough"] > 0.5) != (t["mask"] > 0.5)).mean() > 0.005


@pytest.mark.parametrize("move", [(0, 0), (30, -12), (-50, 5), (0, 25)])
def test_a_camera_that_was_pointed_elsewhere_is_found(move):
    t = sky_and_foreground(move=move)
    warp, info = locate(t["sky"], t["ground"], t["mask"])
    assert info["ok"]
    mid = np.float32([300, 200, 1])
    np.testing.assert_allclose(warp @ mid - mid[:2], move, atol=2.5)
    r = join(t["sky"], t["ground"], t["rough"])
    if move != (0, 0):
        x0, y0, x1, y1 = r["report"]["crop"]
        assert r["image"].shape[:2] == (y1 - y0, x1 - x0)
        assert (x1 - x0) * (y1 - y0) > 0.8 * 400 * 600
        full = join(t["sky"], t["ground"], t["rough"], crop=False)
        assert full["image"].shape == t["ground"].shape and "crop" not in full["report"]
        assert np.percentile(np.abs(_errors(full["image"], t)), 80) < 0.1


@pytest.mark.parametrize("kw", [
    {"land": 0.11, "ground_gain": 1.0, "texture": 0.2},  # lit land, brighter than the sky
    {"twilight": 0.25, "ground_gain": 1.0},  # foreground from the blue hour
    {"ground_gain": 12.0}, {"smear_px": 20.0}], ids=["lit", "dusk", "long", "wide-smear"])
def test_other_light_on_the_land(kw):
    """Only the ghost counts here: the strip may not differ from the sky above it."""
    t = sky_and_foreground(**kw)
    r = join(t["sky"], t["ground"], t["rough"], crop=False)
    out, truth = r["image"], t["truth"]
    sky = t["mask"] > 0.5
    d = cv2.distanceTransform(sky.astype(np.uint8), cv2.DIST_L2, 5)
    e = _background(out, sky) / _background(truth, sky)
    level = np.median(e[(d > 60) & (d < 100)])
    near = e[(d > 2) & (d < 25)] / level - 1
    assert abs(np.median(near)) < 0.05
    assert np.percentile(np.abs(near), 90) < 0.15


def test_sky_without_any_land_stays_where_it_was():
    t = sky_and_foreground()
    only = sky_and_foreground(h=230, seed=3)["sky"][:140]
    only = cv2.resize(only, (600, 400))
    r = join(only, t["ground"], t["rough"])
    assert r["report"]["ok"] == 0 and r["report"]["moved_px"] == 0


def test_sky_level_colour_and_position_can_be_chosen(plain):
    t, base = plain
    r = join(t["sky"], t["ground"], t["rough"], warp=shift_warp(10, -20), sky_ev=-1, crop=False)
    moved, was = r["image"][:40, 20:-20], 0.5 * base["image"][20:60, 10:-30]
    assert np.percentile(np.abs(moved / was - 1), 99) < 0.08
    assert r["report"]["uncovered_pct"] == 0 or r["matte"][:, 0].max() == 0
    red = t["sky"] * np.float32([1.5, 1, 1])
    kept = join(red, t["ground"], t["rough"])["image"][:60]
    even = join(red, t["ground"], t["rough"], match_colour=True)["image"][:60]
    assert np.median(kept[..., 0] / kept[..., 1]) > 1.3 * np.median(even[..., 0] / even[..., 1])


# ---- the decision and the tools ------------------------------------------------------------

def _files(tmp_path, t):
    from lumora.core.io import write_linear_tiff

    return {"sky_path": str(write_linear_tiff(t["sky"], tmp_path / "sky.tif")),
            "ground_path": str(write_linear_tiff(t["ground"], tmp_path / "ground.tif"))}


def test_request_shows_both_and_a_first_join(plain):
    from lumora.ai.sky_join import SKY_JOIN_TASK, build_sky_join_request

    t, _ = plain
    req = build_sky_join_request(t["sky"], t["ground"], "calm")
    assert len(req.thumbnails) == 3 and req.sky_source != "none"
    assert req.match_ev == pytest.approx(np.log2(3), abs=0.1)
    plan = SKY_JOIN_TASK.fallback(req)
    SKY_JOIN_TASK.check(req, plan)
    assert plan.shift is None and plan.sky_ev == 0 and plan.crop
    for bad in ({"sky_ev": 9}, {"shift": [0.1]}, {"shift": [0.9, 0]}, {"horizon": [[0, 0.5]]}):
        with pytest.raises(Exception, match="."):
            SKY_JOIN_TASK.parse(req, json.dumps(bad))


def test_rule_darkens_a_night_sky_over_twilight_land():
    from lumora.ai.sky_join import SKY_JOIN_TASK, build_sky_join_request

    t = sky_and_foreground(twilight=1.0, ground_gain=4.0)
    req = build_sky_join_request(t["sky"], t["ground"])
    assert req.match_ev > 3
    plan = SKY_JOIN_TASK.fallback(req)
    assert plan.sky_ev < -0.5
    assert SKY_JOIN_TASK.confidence(req, plan) < 0.6


def test_tools_prepare_join_and_refuse(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image, write_linear_tiff

    t = sky_and_foreground()
    files = _files(tmp_path, t)
    req = run_tool("prepare_sky_join", files)
    assert req["task"] == "sky_join"
    out = tmp_path / "joined.tif"
    r = run_tool("join_sky", {"request": req["request"], "output_path": str(out),
                              "plan": {"sky_ev": -0.5}})
    assert r["decided_by"] == "external-agent" and r["join"]["reach_px"] > 0
    assert read_image(out).data.shape == t["ground"].shape
    assert cv2.imread(r["matte_path"], 0).shape == t["ground"].shape[:2]
    small = write_linear_tiff(t["sky"][::2, ::2], tmp_path / "small.tif")
    bad = run_tool("join_sky", {**files, "sky_path": str(small),
                                "output_path": str(tmp_path / "no.tif")})
    assert bad["rejected"] and "size" in bad["reason"]
    dark = write_linear_tiff(np.full_like(t["ground"], 0.01), tmp_path / "flat.tif")
    bad = run_tool("join_sky", {**files, "ground_path": str(dark),
                                "output_path": str(tmp_path / "no.tif")})
    assert bad["rejected"] and "horizon" in bad["reason"]
    assert not (tmp_path / "no.tif").exists()
    bad = run_tool("join_sky", {**files, "output_path": files["ground_path"]})
    assert bad["rejected"] and "overwrite" in bad["reason"]


def test_no_pale_line_follows_the_ridge_in_a_large_picture():
    """The smear's edge is sharper than the copy it is measured on. What was missed of it used
    to be brightened with the stars: a rim up to 13 % brighter than the sky, seen at once."""
    t = sky_and_foreground(h=1200, w=1800, smear_px=40.0, move=(30, -12))
    out = join(t["sky"], t["ground"], t["rough"], crop=False)["image"]
    sky = t["mask"] > 0.5
    off = luminance(out) / np.maximum(luminance(t["truth"]), 1e-6) - 1
    away = cv2.distanceTransform(sky.astype(np.uint8), cv2.DIST_L2, 5)
    for x in range(0, 1800 - 29, 30):
        o, d = off[:, x:x + 30], away[:, x:x + 30]
        above = np.median(o[(d > 60) & (d < 100)])
        rim = max(np.median(o[(d > k - 1) & (d <= k + 1)]) for k in range(3, 40)) - above
        assert rim < 0.05, f"a rim of {100 * rim:.1f} % at x = {x}"
