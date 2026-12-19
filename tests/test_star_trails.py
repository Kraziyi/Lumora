"""Star trails: sky motion between frames, gap filling, levelling, fade, ground source, the
star_trails_plan decision and the tools."""

import json

import cv2
import numpy as np
import pytest

from lumora.multi.startrail import (
    comet_trails,
    interpolate_warp,
    lighten,
    motion_px,
    sky_steps,
    star_trails,
)
from tests.synthetic import night_sequence

SHIFT = (4.0, 2.0)


@pytest.fixture
def seq():
    return night_sequence(n=6, h=120, w=160, n_stars=60, rot_deg=0.0, shift=SHIFT,
                          noise=0.002, fwhm=2.0)


def test_lighten_and_comet_trails_keep_their_shapes(seq):
    frames, _ = seq
    assert lighten(frames).shape == frames[0].shape
    assert len(comet_trails(frames)) == len(frames)


def test_interpolate_warp_is_identity_at_0_and_the_warp_at_1():
    a = np.deg2rad(2.0)
    w = np.array([[np.cos(a), -np.sin(a), 5.0], [np.sin(a), np.cos(a), -3.0]], np.float32)
    assert np.allclose(interpolate_warp(w, 0.0), [[1, 0, 0], [0, 1, 0]], atol=1e-6)
    assert np.allclose(interpolate_warp(w, 1.0), w, atol=1e-5)
    half = interpolate_warp(w, 0.5)
    # applying half twice gives the full rigid motion
    h3 = np.vstack([half, [0, 0, 1]])
    assert np.allclose((h3 @ h3)[:2], w, atol=1e-4)


def test_sky_steps_measure_the_star_motion(seq):
    frames, mask = seq
    warps = sky_steps(frames, mask)
    assert len(warps) == len(frames) - 1
    h, w = frames[0].shape[:2]
    for wp in warps:
        assert abs(wp[0, 2] - SHIFT[0]) < 0.5 and abs(wp[1, 2] - SHIFT[1]) < 0.5
        assert motion_px(wp, h, w) == pytest.approx(np.hypot(*SHIFT), abs=0.6)


def _gap_brightness(img, frames, mask):
    """Mean luminance halfway between consecutive positions of the brightest stars."""
    y0 = frames[0].mean(axis=2) * mask
    pts = []
    for _ in range(6):
        yy, xx = np.unravel_index(np.argmax(y0), y0.shape)
        pts.append((xx, yy))
        cv2.circle(y0, (int(xx), int(yy)), 5, 0, -1)
    vals = []
    out = img.mean(axis=2)
    for x, y in pts:
        for i in range(len(frames) - 1):
            mx, my = x + SHIFT[0] * (i + 0.5), y + SHIFT[1] * (i + 0.5)
            if 0 <= mx < out.shape[1] - 1 and 0 <= my < out.shape[0] - 1 and mask[int(my), int(mx)]:
                vals.append(out[int(round(my)), int(round(mx))])
    return float(np.mean(vals))


def test_gap_filling_joins_dotted_trails(seq):
    frames, mask = seq
    warps = sky_steps(frames, mask)
    plain = star_trails(frames, warps, mask, gap_steps=0)["composite"]
    filled = star_trails(frames, warps, mask, gap_steps=3)["composite"]
    sky = float(np.median(frames[0][mask > 0.5]))
    g0 = _gap_brightness(plain, frames, mask) - sky
    g3 = _gap_brightness(filled, frames, mask) - sky
    assert g3 > 3 * max(g0, 1e-4)


def test_levelling_removes_a_brightened_frame(seq):
    frames, mask = seq
    frames = [f.copy() for f in frames]
    frames[2] = frames[2] + 0.03
    warps = sky_steps(frames, mask)
    sky = mask > 0.5
    ref = float(np.median(night_sequence(n=6, h=120, w=160, n_stars=60, rot_deg=0.0,
                                         shift=SHIFT, noise=0.002, fwhm=2.0)[0][0][sky]))
    raw = star_trails(frames, warps, mask, level=False)["composite"]
    lev = star_trails(frames, warps, mask, level=True)["composite"]
    assert float(np.median(raw[sky])) > ref + 0.025
    assert abs(float(np.median(lev[sky])) - ref) < 0.01


def test_fade_makes_early_trail_segments_fainter(seq):
    frames, mask = seq
    warps = sky_steps(frames, mask)
    full = star_trails(frames, warps, mask, fade=0.0)["composite"]
    faded = star_trails(frames, warps, mask, fade=0.8)["composite"]
    first = frames[0].mean(axis=2) * (mask > 0.5)
    last = frames[-1].mean(axis=2) * (mask > 0.5)
    early = (first > first.max() * 0.5) & (last < 0.05)
    late = last > last.max() * 0.5
    sky = float(np.median(frames[0][mask > 0.5]))
    ratio_early = (faded.mean(axis=2)[early].mean() - sky) / (full.mean(axis=2)[early].mean() - sky)
    ratio_late = (faded.mean(axis=2)[late].mean() - sky) / (full.mean(axis=2)[late].mean() - sky)
    assert ratio_early < 0.5 and ratio_late > 0.9


def test_ground_median_ignores_car_lights(seq):
    frames, mask = seq
    frames = [f.copy() for f in frames]
    frames[3][100:110, 20:60] += 0.5  # headlights on the foreground in one frame
    warps = sky_steps(frames, mask)
    med = star_trails(frames, warps, mask, ground="median")["composite"]
    lit = star_trails(frames, warps, mask, ground="lighten")["composite"]
    one = star_trails(frames, warps, mask, ground=3)["composite"]
    assert med[100:110, 20:60].mean() < 0.05
    assert lit[100:110, 20:60].mean() > 0.4 and one[100:110, 20:60].mean() > 0.4


def test_cumulative_frames_for_a_timelapse(seq):
    frames, mask = seq
    warps = sky_steps(frames, mask)
    got = []
    star_trails(frames, warps, mask, on_frame=lambda i, img: got.append((i, img.mean())))
    assert [i for i, _ in got] == list(range(len(frames)))
    assert all(b[1] >= a[1] - 1e-6 for a, b in zip(got, got[1:], strict=False))


# ---- the decision ---------------------------------------------------------------------------

def test_request_measures_gaps_and_the_rule_fills_them_and_drops_a_lit_frame(seq):
    from lumora.ai.star_trails import STAR_TRAILS_TASK, build_star_trails_request

    frames, _ = seq
    frames = [f.copy() for f in frames]
    frames[4] = frames[4] + 0.08  # a cloud lit by a town / a passing car's beam
    req = build_star_trails_request(frames)
    assert len(req.frames) == len(frames) and len(req.thumbnails) == 2
    assert req.motion_px == pytest.approx(np.hypot(*SHIFT), abs=1.0)
    plan = STAR_TRAILS_TASK.fallback(req)
    assert plan.exclude == [4]
    assert plan.gap_steps >= 1 and plan.ground == "median"


def test_check_rejects_bad_plans(seq):
    from lumora.ai.star_trails import STAR_TRAILS_TASK, build_star_trails_request
    from lumora.ai.task import TaskError

    req = build_star_trails_request(seq[0])
    with pytest.raises(TaskError):
        STAR_TRAILS_TASK.parse(req, json.dumps({"exclude": [0, 1, 2, 3, 4, 5]}))
    with pytest.raises(TaskError):
        STAR_TRAILS_TASK.parse(req, json.dumps({"ground": 9}))
    ok = STAR_TRAILS_TASK.parse(req, json.dumps({"exclude": [1], "ground": 2, "fade": 0.5}))
    assert ok.ground == 2


# ---- tools ---------------------------------------------------------------------------------

@pytest.fixture
def seq_files(seq, tmp_path):
    from lumora.core.io import write_linear_tiff

    paths = []
    for i, f in enumerate(seq[0]):
        p = tmp_path / f"st_{i}.tif"
        write_linear_tiff(f, p)
        paths.append(str(p))
    return paths


def test_stack_star_trails_rule_path_with_preview_and_sequence(seq_files, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image

    out = tmp_path / "trails.tif"
    res = run_tool("stack_star_trails", {"files": seq_files, "output_path": str(out),
                                         "sequence_dir": str(tmp_path / "seq"),
                                         "sequence_format": "jpg"})
    assert res["device"] == "cpu"
    assert res["decided_by"] == "rule" and res["plan"]["gap_steps"] >= 1
    assert read_image(out).data.shape == read_image(seq_files[0]).data.shape
    assert res["images"] == [res["preview_path"]]
    assert res["state"]["tool"] == "stack_star_trails"
    assert len(list((tmp_path / "seq").glob("*.jpg"))) == len(seq_files)


def test_prepare_then_stack_star_trails_with_an_ai_plan(seq_files, tmp_path):
    from lumora.agent.tools import run_tool

    info = run_tool("prepare_star_trails", {"files": seq_files})
    assert info["task"] == "star_trails_plan" and len(info["images"]) == 2
    bad = run_tool("stack_star_trails", {"request": info["request"], "plan": {"ground": 99},
                                         "output_path": str(tmp_path / "x.tif")})
    assert bad["rejected"]
    res = run_tool("stack_star_trails", {
        "request": info["request"], "decided_by": "claude",
        "plan": {"exclude": [0], "gap_steps": 2, "fade": 0.6, "ground": "median"},
        "output_path": str(tmp_path / "o.tif")})
    assert res["decided_by"] == "claude" and res["plan"]["fade"] == 0.6


def test_steps_measured_on_the_fly_match_given_warps(seq):
    frames, mask = seq
    given = star_trails(frames, sky_steps(frames, mask), mask, gap_steps=2)["composite"]
    fly = star_trails(frames, None, mask, gap_steps=2)["composite"]
    assert np.allclose(given, fly, atol=1e-5)


def test_arc_length_and_gap_steps():
    from lumora.ai.star_trails import arc_length, gap_steps_for

    assert arc_length(3.0, 1.1) == 3.0  # round star: its own size
    # a 20 px trail blurred by sigma 1: elongation from the second moments
    sigma, L = 1.0, 20.0
    e = np.sqrt((sigma**2 + L**2 / 12) / sigma**2)
    fwhm = 2.355 * np.sqrt((sigma**2 + sigma**2 + L**2 / 12) / 2)
    assert arc_length(fwhm, e) == pytest.approx(L + 2.355 * sigma, rel=1e-3)
    assert gap_steps_for(20.0, 22.0) == 0
    assert gap_steps_for(4.5, 3.0) == 1
    assert gap_steps_for(100.0, 2.0) == 8
