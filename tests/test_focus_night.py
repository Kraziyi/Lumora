"""Focus stacking at night: alignment on an area, exposure matching and areas taken whole
from one frame, for frames whose sky, light and subject differ."""

import json

import cv2
import numpy as np
import pytest

from lumora.multi.align import align_affine, ecc_affine, warp_to
from lumora.multi.focus import (
    GAMMA,
    FocusAreaError,
    FocusAreas,
    blend_pyramid,
    focus_energy,
    focus_map,
    match_gain,
    relative_focus_energy,
    stack_areas,
    stack_pyramid,
)
from lumora.multi.patch_align import align_patches
from tests.synthetic import detail_scene, focus_bracket, night_focus_pair


@pytest.fixture(scope="module")
def pair():
    return night_focus_pair()


def _error_px(warp, truth, where):
    """Largest distance between two warps over the pixels of `where`."""
    y, x = np.nonzero(where > 0.5)
    p = np.stack([x, y, np.ones_like(x)]).astype(np.float64)
    return float(np.hypot(*((warp - truth) @ p)).max())


def _areas(t, **kw):
    sky = 1 - t["ground"]
    return FocusAreas(**{"align": t["ground"], "exposure": t["shared"],
                         "take": [(0, sky), (1, t["subject"])], **kw})


# ---- alignment on an area -------------------------------------------------------------------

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


# ---- exposure -------------------------------------------------------------------------------

def test_gain_is_measured_where_both_frames_share_the_light(pair):
    (a, b), t = pair
    moved = warp_to(a.shape[:2], b, t["warp"])
    gain, spread = match_gain(a, moved, t["shared"])
    np.testing.assert_allclose(gain, 1 / t["gain"], rtol=0.03)
    assert spread < 0.15
    _, lit = match_gain(a, moved, t["ground"])  # half of it lit by the lamp
    assert lit > 2 * spread


def test_focus_measure_follows_focus_not_light(pair):
    """Light on a soft frame must not make it look sharp, and a dim sharp frame must win."""
    (a, b), t = pair
    moved = warp_to(a.shape[:2], b, t["warp"]) / t["gain"]
    dim = a * np.where(t["far"], 0.02, 1.0)[..., None].astype(np.float32)
    person = cv2.dilate(t["subject"], np.ones((25, 25), np.uint8)) > 0
    inner = cv2.erode(t["far"].astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    far = inner & ~person
    plain = np.argmax(focus_energy([dim, moved]), axis=0)
    rel = np.argmax(relative_focus_energy([dim, moved]), axis=0)
    assert (rel[far] == 0).mean() > 0.95
    assert (plain[far] == 0).mean() < (rel[far] == 0).mean()
    near = cv2.erode(t["near"].astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    assert (rel[near & ~person] == 1).mean() > 0.95


# ---- areas taken whole -----------------------------------------------------------------------

def test_subject_is_copied_whole_and_unmixed(pair):
    frames, t = pair
    out, report = stack_areas(frames, _areas(t))
    al = align_patches(frames[0], frames[1], t["ground"])
    moved = warp_to(frames[0].shape[:2], frames[1], al.warp)
    mask = warp_to(frames[0].shape[:2], t["subject"], al.warp) >= 0.5
    expected = moved * np.asarray(report["frames"][1]["gain"], np.float32)
    np.testing.assert_array_equal(out[mask], expected[mask])
    # the same pixels without the area: mixed with the other frame's background
    plain = stack_pyramid(frames)
    assert np.abs(plain[mask] - moved[mask]).mean() > 0.002


def test_no_halo_around_the_subject(pair):
    """The ring around the person keeps the ground's own brightness."""
    frames, t = pair
    out, _ = stack_areas(frames, _areas(t))
    al = align_patches(frames[0], frames[1], t["ground"])
    h, w = out.shape[:2]
    s = (warp_to((h, w), t["subject"], al.warp) >= 0.5).astype(np.uint8)
    moved = warp_to((h, w), frames[1], al.warp) / t["gain"]
    ring = cv2.dilate(s, np.ones((25, 25), np.uint8)) - cv2.dilate(s, np.ones((9, 9), np.uint8))
    for zone, source in (("far", frames[0]), ("near", moved)):
        edge = cv2.erode(t[zone].astype(np.uint8), np.ones((31, 31), np.uint8))
        r = (ring * edge) > 0
        assert out[r].mean() == pytest.approx(source[r].mean(), rel=0.08), zone


def test_sky_taken_from_one_frame_has_single_stars(pair):
    frames, t = pair
    out, _ = stack_areas(frames, _areas(t))
    sky = (t["ground"] < 0.5)
    al = align_patches(frames[0], frames[1], t["ground"])
    sky &= warp_to(sky.shape, t["subject"], al.warp) < 0.5
    np.testing.assert_array_equal(out[sky], frames[0][sky])


def test_stack_is_sharp_in_both_zones(pair):
    frames, t = pair
    clean, _ = night_focus_pair(noise=0.0)
    out, report = stack_areas(frames, _areas(t))
    assert out.dtype == np.float32 and np.isfinite(out).all() and out.min() >= 0
    person = cv2.dilate(t["subject"], np.ones((31, 31), np.uint8)) > 0
    truth = {"far": clean[0], "near": warp_to(out.shape[:2], clean[1], t["warp"]) / t["gain"]}
    for zone, ref in truth.items():
        m = (cv2.erode(t[zone].astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~person
        assert np.abs(out[m] - ref[m]).mean() < 0.1 * ref[m].mean(), zone
    assert report["warnings"] == []


def test_later_area_wins_where_two_overlap(pair):
    frames, t = pair
    both = np.ones_like(t["ground"])
    out, _ = stack_areas(frames, FocusAreas(take=[(1, both), (0, both)]), align=False)
    np.testing.assert_array_equal(out, frames[0])


def test_poor_alignment_is_refused_unless_alignment_is_off():
    frames, t = night_focus_pair(parallax=4.0)
    with pytest.raises(FocusAreaError, match="frame 1 .*align"):
        stack_areas(frames, _areas(t))
    out, _ = stack_areas(frames, _areas(t), align=False)
    assert out.shape == frames[0].shape


def test_differently_lit_exposure_area_warns(pair):
    frames, t = pair
    _, report = stack_areas(frames, _areas(t, exposure=t["ground"]))
    assert any("exposure" in w for w in report["warnings"])


def test_whole_frame_alignment_with_areas_warns_when_it_failed(pair):
    frames, t = pair
    _, report = stack_areas(frames, FocusAreas(take=[(1, t["subject"])]))
    assert any("align" in w for w in report["warnings"])


def test_without_areas_the_stack_is_bit_exact():
    """The path used before areas existed, written out: it must not change."""
    frames = focus_bracket(detail_scene(), n=3, scales=[1.0, 1.01, 1.02])
    aligned, _ = align_affine(frames, 0)
    idx = focus_map(aligned)
    weights = np.stack([cv2.GaussianBlur((idx == i).astype(np.float32), (0, 0), 1.5)
                        for i in range(3)])
    weights /= np.maximum(weights.sum(axis=0, keepdims=True), 1e-6)
    enc = [np.power(np.clip(f, 0, None), 1 / GAMMA).astype(np.float32) for f in aligned]
    old = np.power(np.clip(blend_pyramid(enc, weights), 0, None), GAMMA).astype(np.float32)
    np.testing.assert_array_equal(stack_pyramid(frames), old)
    out, report = stack_areas(frames, FocusAreas())
    np.testing.assert_array_equal(out, old)
    assert report["warnings"] == []


# ---- the decision and the tools -------------------------------------------------------------

def test_request_measures_alignment_on_the_area_and_protects_taken_frames(pair):
    from lumora.ai.focus import FOCUS_TASK, build_focus_request
    from lumora.ai.task import TaskError

    frames, t = pair
    three = [*frames, cv2.GaussianBlur(frames[0], (0, 0), 6)]
    req = build_focus_request(three, areas=_areas(t))
    assert req.required == [0, 1] and req.frames[1].alignment_ok
    assert req.frames[1].residual_px < 1
    text, _ = FOCUS_TASK.message(req)
    assert "[0, 1]" in text and "residual_px" in text
    with pytest.raises(TaskError, match="frame 1"):
        FOCUS_TASK.parse(req, json.dumps({"reference": 0, "exclude": [1]}))
    assert not {0, 1} & set(FOCUS_TASK.fallback(req).exclude)


def test_request_without_areas_reads_as_before():
    from lumora.ai.focus import FOCUS_TASK, build_focus_request

    text, _ = FOCUS_TASK.message(build_focus_request(focus_bracket(detail_scene(), n=3)))
    rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    assert all(set(r) == {"index", "coverage_pct", "sharpness_rel", "magnification",
                          "alignment"} for r in rows)


@pytest.fixture
def night_files(pair, tmp_path):
    from lumora.ai.frames import save_mask
    from lumora.core.io import write_linear_tiff

    frames, t = pair
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    m = {k: str(save_mask(v, tmp_path / f"{k}.png"))
         for k, v in (("sky", 1 - t["ground"]), ("shared", t["shared"]),
                      ("subject", t["subject"]))}
    return files, {"align": {"path": m["sky"], "invert": True}, "exposure": {"path": m["shared"]},
                   "take": [{"frame": 0, "path": m["sky"]}, {"frame": 1, "path": m["subject"]}]}


def test_prepare_then_stack_keeps_the_areas(night_files, pair, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image

    files, areas = night_files
    info = run_tool("prepare_focus", {"files": files, "areas": areas})
    res = run_tool("stack_focus", {"request": info["request"], "plan": {"reference": 0},
                                   "output_path": str(tmp_path / "s.tif")})
    assert res["warnings"] == []
    got = res["alignment"][1]
    assert got["residual_px"] < 0.5 and got["agree_pct"] > 85
    assert got["gain"] == pytest.approx([1 / 0.6] * 3, rel=0.03)
    assert res["state"]["params"]["areas"]["take"][1]["frame"] == 1
    direct, _ = stack_areas(pair[0], _areas(pair[1]))
    np.testing.assert_allclose(read_image(tmp_path / "s.tif").data, direct, atol=1e-6)


def test_tool_refuses_poor_alignment(night_files, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff

    files, areas = night_files
    bad = write_linear_tiff(night_focus_pair(parallax=4.0)[0][1], tmp_path / "bad.tif")
    args = {"files": [files[0], str(bad)], "areas": areas, "output_path": str(tmp_path / "s.tif")}
    res = run_tool("stack_focus", args)
    assert res["rejected"] and "align" in res["reason"] and not (tmp_path / "s.tif").exists()
    assert "rejected" not in run_tool("stack_focus", {**args, "align": False})


@pytest.mark.parametrize("change, msg", [
    ({"take": [{"frame": 5, "path": "subject"}]}, "frame 5"),
    ({"align": {"path": "empty"}}, "empty"),
    ({"align": {"path": "tall"}}, "shape"),
    ({"align": {"path": "text"}}, "not an image"),
])
def test_unusable_areas_are_one_line_errors(night_files, tmp_path, change, msg):
    from lumora.agent.tools import run_tool
    from lumora.ai.frames import save_mask

    files, areas = night_files
    paths = {"subject": areas["take"][1]["path"],
             "empty": str(save_mask(np.zeros((480, 720), np.float32), tmp_path / "e.png")),
             "tall": str(save_mask(np.ones((720, 480), np.float32), tmp_path / "t.png")),
             "text": str(tmp_path / "x.png")}
    (tmp_path / "x.png").write_bytes(b"not an image")
    for v in change.values():
        for item in v if isinstance(v, list) else [v]:
            item["path"] = paths.get(item["path"], item["path"])
    res = run_tool("stack_focus", {"files": files, "areas": {**areas, **change},
                                   "output_path": str(tmp_path / "s.tif")})
    assert res["rejected"] and msg in res["reason"] and "\n" not in res["reason"]
