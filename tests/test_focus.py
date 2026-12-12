"""Focus stacking: affine alignment (focus breathing), focus map, pyramid blending,
the AI frame-selection decision and the tools."""

import json

import cv2
import numpy as np
import pytest

from lumora.multi.align import align_affine
from lumora.multi.focus import focus_map, stack_pyramid
from tests.synthetic import detail_scene, focus_bracket


def _sharpness(img):
    y = img.mean(axis=2)
    return float(np.mean(cv2.Laplacian(y, cv2.CV_32F) ** 2))


def _inner(img, m=12):
    return img[m:-m, m:-m]


def test_align_affine_undoes_focus_breathing():
    scene = detail_scene()
    h, w = scene.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.03)
    m[:, 2] += (2.0, -1.5)
    moved = cv2.warpAffine(scene, m, (w, h), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)
    aligned, info = align_affine([scene, moved], ref_index=0)
    assert np.abs(_inner(aligned[1], 16) - _inner(scene, 16)).mean() < 0.01
    assert info[1]["scale"] == pytest.approx(1.03, abs=0.005)  # moved is magnified
    assert info[1]["correlation"] > 0.95 and info[0]["correlation"] == 1.0


def test_focus_map_finds_the_sharp_frame_per_band():
    frames = focus_bracket(detail_scene(), n=3)
    idx = focus_map(frames)
    w = idx.shape[1]
    for i in range(3):
        band = idx[:, int(w * (i + 0.2) / 3):int(w * (i + 0.8) / 3)]
        assert (band == i).mean() > 0.9


def test_pyramid_stack_is_sharp_everywhere():
    scene = detail_scene()
    frames = focus_bracket(scene, n=3)
    out = stack_pyramid(frames, align=False)
    err = np.abs(_inner(out) - _inner(scene)).mean()
    assert err < 0.05 * min(np.abs(_inner(f) - _inner(scene)).mean() for f in frames)
    assert _sharpness(out) > 0.8 * _sharpness(scene)


def test_pyramid_stack_aligns_breathing_frames():
    scene = detail_scene()
    frames = focus_bracket(scene, n=3, scales=[1.0, 1.01, 1.02])
    aligned = stack_pyramid(frames, align=True, ref_index=0)
    unaligned = stack_pyramid(frames, align=False)
    e_al = np.abs(_inner(aligned, 20) - _inner(scene, 20)).mean()
    e_un = np.abs(_inner(unaligned, 20) - _inner(scene, 20)).mean()
    assert e_al < 0.7 * e_un


def test_pyramid_stack_keeps_values_and_dtype():
    frames = focus_bracket(detail_scene(), n=2)
    out = stack_pyramid(frames, align=False)
    assert out.dtype == np.float32 and out.shape == frames[0].shape
    assert out.min() >= 0 and np.isfinite(out).all()


# ---- the AI decision: which frames, which reference ------------------------------------------

def _shaken(frames):
    bad = cv2.GaussianBlur(frames[1], (0, 0), 6)  # a frame ruined by a bump or wind
    return [frames[0], bad, frames[1], frames[2]]


def test_focus_request_measures_coverage_and_alignment():
    from lumora.ai.focus import build_focus_request

    req = build_focus_request(focus_bracket(detail_scene(), n=3))
    assert len(req.frames) == 3 and len(req.thumbnails) == 4  # frames + focus map
    assert all(f.coverage_pct > 20 for f in req.frames)
    assert sum(f.coverage_pct for f in req.frames) == pytest.approx(100, abs=0.5)


def test_focus_fallback_drops_frames_that_are_soft_everywhere():
    from lumora.ai.focus import FOCUS_TASK, build_focus_request

    req = build_focus_request(_shaken(focus_bracket(detail_scene(), n=3)))
    plan = FOCUS_TASK.fallback(req)
    assert plan.exclude == [1] and plan.align


@pytest.mark.parametrize("bad, msg", [
    ({"reference": 7}, "reference"),
    ({"reference": 0, "exclude": [0]}, "reference"),
    ({"reference": 0, "exclude": [1, 2]}, "at least 2"),
])
def test_focus_check_rejects_unusable_plans(bad, msg):
    from lumora.ai.focus import FOCUS_TASK, build_focus_request
    from lumora.ai.task import TaskError

    req = build_focus_request(focus_bracket(detail_scene(), n=3))
    with pytest.raises(TaskError, match=msg):
        FOCUS_TASK.parse(req, json.dumps(bad))


def test_focus_task_round_trips_through_a_request_folder(tmp_path):
    from lumora.ai import external
    from lumora.ai.focus import FOCUS_TASK, build_focus_request

    d = external.prepare(FOCUS_TASK, build_focus_request(focus_bracket(detail_scene())),
                         tmp_path)
    assert external.describe(d)["task"] == "focus_stack"
    _, _, out, _ = external.submit(d, {"reference": 2, "exclude": [], "align": False})
    assert out.reference == 2 and not out.align


# ---- tools ---------------------------------------------------------------------------------

@pytest.fixture
def focus_files(tmp_path):
    from lumora.core.io import write_linear_tiff

    frames = _shaken(focus_bracket(detail_scene(), n=3))
    return [str(write_linear_tiff(f, tmp_path / f"f{i}.tif")) for i, f in enumerate(frames)]


def test_stack_focus_tool_with_rule_plan(focus_files, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image

    res = run_tool("stack_focus", {"files": focus_files, "output_path": str(tmp_path / "s.tif"),
                                   "align": False})
    assert res["decided_by"] == "rule" and res["plan"]["exclude"] == [1]
    out = read_image(tmp_path / "s.tif").data
    assert _sharpness(out) > 0.8 * _sharpness(detail_scene())


def test_prepare_then_stack_focus_with_an_ai_plan(focus_files, tmp_path):
    from lumora.agent.tools import run_tool

    info = run_tool("prepare_focus", {"files": focus_files})
    assert info["task"] == "focus_stack" and len(info["images"]) == 5
    res = run_tool("stack_focus", {"request": info["request"], "decided_by": "claude-chat",
                                   "plan": {"reference": 0, "exclude": [1], "align": False},
                                   "output_path": str(tmp_path / "s.jpg")})
    assert res["decided_by"] == "claude-chat" and (tmp_path / "s.jpg").exists()


def test_cli_focus_uses_the_rule_plan(focus_files, tmp_path):
    from typer.testing import CliRunner

    from lumora.cli import app

    res = CliRunner().invoke(app, ["focus", *focus_files, "--out", str(tmp_path / "f.jpg")])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["plan"]["exclude"] == [1]
