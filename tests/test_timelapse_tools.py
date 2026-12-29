"""Timelapse tool layer: exposure smoothing (deflicker + holy grail), stabilisation, the
timelapse_plan AI decision, keyframe grading hand-off and rendering."""

import json

import numpy as np
import pytest

from lumora.timelapse.deflicker import frame_brightness
from lumora.timelapse.holygrail import exposure_gains
from lumora.timelapse.stabilise import estimate_shifts, stabilise
from tests.synthetic import timelapse_sequence


def test_exposure_gains_without_exif_is_a_deflicker():
    frames, _, _ = timelapse_sequence(scene_drop_ev=0, jitter_px=0, flicker_ev=0.2)
    b = frame_brightness(frames)
    out = b + exposure_gains(b, None, window=9)
    assert np.std(np.diff(out)) < 0.4 * np.std(np.diff(b))


@pytest.mark.parametrize("keep", [0.0, 0.5, 1.0])
def test_holy_grail_removes_steps_and_keeps_part_of_the_dusk(keep):
    frames, ev, scene = timelapse_sequence(jitter_px=0, flicker_ev=0.03)
    b = frame_brightness(frames)
    out = b + exposure_gains(b, ev, window=9, keep=keep)
    from lumora.timelapse.deflicker import smooth_curve

    # no jumps left: the brightness curve has no kinks (camera steps were 1/3 EV)
    assert np.abs(np.diff(out, 2)).max() < 0.1
    # the overall brightness change is `keep` of the scene's (smoothed) change
    real = smooth_curve(scene, 9)
    assert out[-1] - out[0] == pytest.approx(keep * (real[-1] - real[0]), abs=0.25)


def test_stabilise_removes_jitter_but_keeps_the_scene():
    frames, _, _ = timelapse_sequence(scene_drop_ev=0, flicker_ev=0, jitter_px=1.5, n=20)
    before = estimate_shifts(frames)
    fixed = stabilise(frames, window=21)
    after = estimate_shifts(fixed)
    assert np.std(np.diff(after, axis=0)) < 0.35 * np.std(np.diff(before, axis=0))
    assert fixed[0].shape == frames[0].shape


# ---- the AI decision ------------------------------------------------------------------------

def _req(**kw):
    from lumora.ai.timelapse import build_timelapse_request

    frames, ev, _ = timelapse_sequence(**kw)
    return build_timelapse_request(frames, list(ev))


def test_timelapse_request_measures_the_sequence():
    req = _req()
    assert req.n_frames == 40 and req.ev_known and req.exposure_steps > 3
    assert len(req.thumbnails) == 2  # contact sheet + brightness/EV chart
    assert req.jitter_px > 0.5


def test_timelapse_fallback_rules():
    from lumora.ai.timelapse import TIMELAPSE_TASK

    plan = TIMELAPSE_TASK.fallback(_req())
    assert plan.keep_brightness_change == 0.5 and plan.stabilise
    assert plan.keyframes[0] == 0 and plan.keyframes[-1] == 39 and len(plan.keyframes) >= 3
    still = TIMELAPSE_TASK.fallback(_req(scene_drop_ev=0, jitter_px=0))
    assert still.keep_brightness_change == 1.0 and not still.stabilise


def test_the_request_says_what_the_camera_kept():
    """Asked to keep the look of the frames, a plan needs to know how much of the dusk the
    camera itself showed: it lengthened the exposure while the light fell."""
    from lumora.ai.timelapse import TIMELAPSE_TASK, camera_keep
    from lumora.timelapse.holygrail import exposure_gains

    light = np.linspace(0, -3.5, 110)
    ev = np.round(0.4 * 3.5 * np.linspace(0, 1, 110) * 3) / 3  # thirds of a stop
    shot = light + ev
    keep = camera_keep(shot, light)
    assert keep == pytest.approx(0.6, abs=0.03)
    out = shot + exposure_gains(shot, -ev, window=15, keep=keep)
    assert np.abs(out - (light * 0.6 - np.mean(light * 0.6) + np.mean(shot))).max() < 0.2
    assert camera_keep(np.zeros(20), np.zeros(20)) == 1.0  # steady light: a pure deflicker
    req = _req(scene_drop_ev=1.5, jitter_px=0)
    assert req.ev_range < 2 and req.camera_keep < 0.6
    assert TIMELAPSE_TASK.fallback(req).keep_brightness_change == req.camera_keep


@pytest.mark.parametrize("bad, msg", [
    ({"keyframes": [0, 99]}, "keyframes"),
    ({"keyframes": []}, "keyframes"),
    ({"keyframes": [0, 39], "segments": [{"start": 30, "end": 10, "prompt": "x"}]}, "segment"),
    ({"keyframes": [0, 39], "segments": [{"start": 2, "end": 5, "prompt": "bluer"}]},
     "keyframe"),
])
def test_timelapse_check_rejects(bad, msg):
    from lumora.ai.task import TaskError
    from lumora.ai.timelapse import TIMELAPSE_TASK

    with pytest.raises(TaskError, match=msg):
        TIMELAPSE_TASK.parse(_req(), json.dumps(bad))


def test_segments_become_keyframe_prompts():
    from lumora.ai.timelapse import TimelapsePlan, keyframe_prompts

    plan = TimelapsePlan(keyframes=[0, 13, 26, 39], segments=[
        {"start": 26, "end": 39, "prompt": "make the last third bluer"}])
    assert keyframe_prompts(plan) == {0: None, 13: None, 26: "make the last third bluer",
                                      39: "make the last third bluer"}


# ---- tools ----------------------------------------------------------------------------------

@pytest.fixture
def seq_files(tmp_path):
    from lumora.core.io import write_linear_tiff

    frames, ev, _ = timelapse_sequence(n=12)
    files = [str(write_linear_tiff(f, tmp_path / f"t{i:03d}.tif")) for i, f in enumerate(frames)]
    return files, [float(e) for e in ev]


def test_prepare_plan_grade_and_render(seq_files, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.ai.edit import EditHistory, EditStep
    from lumora.core.io import read_image
    from lumora.core.params import EditParams, ToneParams

    files, ev = seq_files
    info = run_tool("prepare_timelapse", {"files": files, "exposures_ev": ev})
    assert info["task"] == "timelapse_plan" and len(info["images"]) == 2
    planned = run_tool("plan_timelapse", {"request": info["request"], "plan": {
        "keyframes": [0, 11], "keep_brightness_change": 0.0, "stabilise": False,
        "segments": [{"start": 11, "end": 11, "prompt": "brighter"}]}})
    kf = {k["index"]: k for k in planned["keyframes"]}
    assert kf[11]["prompt"] == "brighter" and kf[0]["file"] == files[0]
    # the AI grades keyframe 11 with prepare_edit/submit_edit; emulate the recorded result
    h = EditHistory.open(files[11])
    h.steps.append(EditStep(at="2026-12-12T00:00:00", mode="prompt", decided_by="test",
                            params=EditParams(tone=ToneParams(exposure_ev=1.0))))
    h.save()
    out_dir = tmp_path / "render"
    res = run_tool("render_timelapse", {"request": info["request"], "output_dir": str(out_dir),
                                        "format": "jpg"})
    assert res["frames"] == 12 and res["decided_by"] == "external-agent"
    b = np.array([float(read_image(p).data.mean()) for p in sorted(out_dir.glob("*.jpg"))])
    # constant brightness (keep 0) except keyframe 11's +1 EV, which ramps in
    assert b[-1] > 1.3 * b[0]
    assert np.all(np.diff(b[:6]) > -0.05 * b[0])


def test_render_timelapse_rule_path(seq_files, tmp_path):
    from lumora.agent.tools import run_tool

    files, _ = seq_files
    res = run_tool("render_timelapse", {"files": files, "output_dir": str(tmp_path / "r"),
                                        "format": "tif"})
    assert res["device"] == "cpu"
    assert res["decided_by"] == "rule" and res["frames"] == 12
    assert len(list((tmp_path / "r").glob("*.tif"))) == 12
