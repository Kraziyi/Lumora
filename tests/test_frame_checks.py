"""Frame-selection self-checks and per-frame masks (#83). Synthetic data only."""

import numpy as np
import pytest

from tests.synthetic import night_sequence


def _bad_night():
    """8 frames; 2 is +1 EV, 4 has the tripod bumped 3 px, 6 has a car light on the ground."""
    frames, mask = night_sequence(n=8, h=240, w=320, seed=3)
    frames = [f.copy() for f in frames]
    frames[2] = frames[2] * 2.0
    frames[4] = np.roll(frames[4], (3, 2), axis=(0, 1))
    yy, xx = np.mgrid[0:240, 0:320]
    blob = 0.3 * np.exp(-((yy - 215) ** 2 + (xx - 90) ** 2) / (2 * 14.0**2))
    frames[6] = frames[6] + (blob * (1 - mask))[..., None].astype(np.float32)
    return frames, mask


def test_frame_checks_measure_exposure_shift_and_glare():
    from lumora.multi.frame_checks import frame_checks

    frames, mask = _bad_night()
    c = frame_checks(frames, mask)
    assert abs(c[2]["exposure_ev"] - 1.0) < 0.1
    assert all(abs(c[i]["exposure_ev"]) < 0.1 for i in (0, 1, 3, 4, 5, 6, 7))
    assert 2.5 < c[4]["ground_shift_px"] < 4.5
    assert all(c[i]["ground_shift_px"] < 0.5 for i in (0, 1, 2, 3, 5, 6, 7))
    assert c[6]["glare_pct"] > 2
    assert all(c[i]["glare_pct"] < 0.5 for i in (0, 1, 2, 3, 5, 7))
    assert c[2]["ground_ev"] == pytest.approx(0, abs=0.1)  # exposure is normalised away


def test_frame_checks_without_foreground_skip_ground():
    from lumora.multi.frame_checks import frame_checks

    frames, _ = night_sequence(n=3, horizon=False)
    c = frame_checks(frames, None)
    assert [x["ground_shift_px"] for x in c] == [None] * 3 and len(c) == 3


def test_rule_plan_rejects_bad_frames_with_reasons():
    from lumora.ai.astro import ASTRO_TASK, build_astro_request

    frames, _ = _bad_night()
    req = build_astro_request(frames)
    plan = ASTRO_TASK.fallback(req)
    assert plan.exclude == [2, 4, 6]
    assert plan.exclude_reasons[2].startswith("exposure outlier")
    assert plan.exclude_reasons[4].startswith("tripod moved")
    assert plan.exclude_reasons[6].startswith("light on the foreground")
    ASTRO_TASK.check(req, plan)


def test_clean_sequence_keeps_every_frame():
    from lumora.ai.astro import ASTRO_TASK, build_astro_request

    frames, _ = night_sequence(n=6, h=240, w=320, seed=3)
    plan = ASTRO_TASK.fallback(build_astro_request(frames))
    assert plan.exclude == [] and plan.exclude_reasons == {}


def test_masked_frame_is_never_the_reference():
    from lumora.ai.astro import ASTRO_TASK, AstroPlan, build_astro_request
    from lumora.ai.task import TaskError

    frames, _ = night_sequence(n=5, h=240, w=320, seed=3)
    req = build_astro_request(frames, masked=[0, 1, 2, 3])
    assert ASTRO_TASK.fallback(req).reference == 4
    with pytest.raises(TaskError, match="user mask"):
        ASTRO_TASK.check(req, AstroPlan(reference=2))


def test_frame_mask_leaves_the_region_out_of_that_frame_only():
    from lumora.ai.astro import AstroPlan, execute_astro

    frames, _ = _bad_night()
    plan = AstroPlan(reference=3, exclude=[2, 4], method="mean", separate_ground=True,
                     horizon=[[0, 0.6], [1, 0.6]])
    region = np.zeros((240, 320), bool)
    region[190:240, 60:120] = True
    full = execute_astro(frames, plan)
    masked = execute_astro(frames, plan, {6: region})
    without = execute_astro(frames, plan.model_copy(update={"exclude": [2, 4, 6]}))
    for name in ("composite", "sky", "ground"):
        np.testing.assert_array_equal(masked[name][region], without[name][region])
        np.testing.assert_array_equal(masked[name][~region], full[name][~region])
    assert masked["composite"][region].mean() < full["composite"][region].mean()


def test_overlapping_masks_drop_both_frames_where_they_overlap():
    from lumora.ai.astro import AstroPlan, execute_astro

    frames, _ = night_sequence(n=6, h=120, w=160, seed=1)
    plan = AstroPlan(reference=0, method="mean", separate_ground=False)
    a = np.zeros((120, 160), bool)
    a[:, :80] = True
    b = np.zeros((120, 160), bool)
    b[:60] = True
    out = execute_astro(frames, plan, {1: a, 2: b})["composite"]
    both = execute_astro([frames[i] for i in (0, 3, 4, 5)], plan)["composite"]
    only_a = execute_astro([frames[i] for i in (0, 2, 3, 4, 5)], plan)["composite"]
    np.testing.assert_array_equal(out[a & b], both[a & b])
    np.testing.assert_array_equal(out[a & ~b], only_a[a & ~b])


def test_mask_on_the_reference_is_refused():
    from lumora.ai.astro import AstroPlan, execute_astro

    frames, _ = night_sequence(n=3)
    m = np.zeros(frames[0].shape[:2], bool)
    m[:5, :5] = True
    with pytest.raises(ValueError, match="reference"):
        execute_astro(frames, AstroPlan(reference=0, separate_ground=False), {0: m})


def test_frame_mask_spec_from_polygons_and_file(tmp_path):
    from lumora.core.frames import save_mask
    from lumora.multi.frame_checks import FrameMask, frame_masks

    m = np.zeros((40, 80), np.float32)
    m[30:, 60:] = 1
    save_mask(m, tmp_path / "m.png")
    specs = [FrameMask(frame=1, polygons=[[[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]]]),
             FrameMask(frame=1, mask_path=str(tmp_path / "m.png"))]
    out = frame_masks(specs, 3, (40, 80))
    assert list(out) == [1]
    assert out[1][5, 5] and out[1][35, 70] and not out[1][35, 10]
    with pytest.raises(ValueError, match="3 frames"):
        frame_masks([FrameMask(frame=5, polygons=specs[0].polygons)], 3, (40, 80))
    with pytest.raises(ValueError, match="polygons or mask_path"):
        FrameMask(frame=0)


def test_stack_astro_tool_reports_reasons_and_takes_frame_masks(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image, write_linear_tiff

    frames, _ = _bad_night()
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    poly = [[[0.15, 0.8], [0.45, 0.8], [0.45, 1.0], [0.15, 1.0]]]
    prep = run_tool("prepare_astro_stack", {"files": files,
                                            "frame_masks": [{"frame": 6, "polygons": poly}]})
    assert "Masked frames (user masks): [6]" in prep["message"]
    assert "glare_pct" in prep["message"]
    res = run_tool("stack_astro", {"request": prep["request"],
                                   "output_path": str(tmp_path / "stack.tif"),
                                   "preview": None})
    assert res["decided_by"] == "rule"
    assert sorted(res["plan"]["exclude_reasons"]) == [2, 4, 6]
    assert read_image(tmp_path / "stack.tif").data.shape == frames[0].shape
    with pytest.raises(Exception, match="polygon"):
        run_tool("stack_astro", {"files": files, "output_path": str(tmp_path / "x.tif"),
                                 "frame_masks": [{"frame": 1, "polygons": [[[0, 0]]]}]})


def test_detect_meteors_skips_streaks_under_a_frame_mask(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import shower_sequence

    frames, segs, _ = shower_sequence((-200.0, -150.0), n_members=3, n_sporadic=0)
    files = [str(write_linear_tiff(f, tmp_path / f"m{i}.tif")) for i, f in enumerate(frames)]
    full = run_tool("detect_meteors", {"files": files})
    assert {c["frame"] for c in full["candidates"]} >= {1, 2, 3}
    x0, y0, x1, y1 = segs[0]
    cx, cy = (x0 + x1) / 2 / 320, (y0 + y1) / 2 / 240
    box = [[cx - 0.1, cy - 0.1], [cx + 0.1, cy - 0.1], [cx + 0.1, cy + 0.1],
           [cx - 0.1, cy + 0.1]]
    box = [[min(1, max(0, v)) for v in pt] for pt in box]
    masked = run_tool("detect_meteors", {"files": files,
                                         "frame_masks": [{"frame": 1, "polygons": [box]}]})
    assert masked["masked_out"] and 1 not in {c["frame"] for c in masked["candidates"]}
    assert {c["frame"] for c in masked["candidates"]} >= {2, 3}
