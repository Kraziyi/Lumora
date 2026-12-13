"""HDR bracket merging: exposure estimation, ghost removal, AI plan task, tools."""

import json

import numpy as np
import pytest

from lumora.multi.hdr import estimate_exposures, fuse, ghost_masks, merge_radiance
from tests.synthetic import bracket, hdr_scene

T = [0.25, 1.0, 4.0]
MOVERS = [(35, 10), (35, 50), (35, 90)]  # a dark object crossing the sky
SIZE = 10


def _box(img, yx):
    y, x = yx
    return img[y:y + SIZE, x:x + SIZE]


def test_estimate_exposures_recovers_ratios():
    frames = bracket(hdr_scene(), T)
    est = estimate_exposures(frames, ref_index=1)
    np.testing.assert_allclose(est, T, rtol=0.03)


def test_estimate_exposures_handles_unsorted_input():
    order = [2, 0, 1]
    frames = bracket(hdr_scene(), [T[i] for i in order])
    est = estimate_exposures(frames, ref_index=2)
    np.testing.assert_allclose(est, [T[i] for i in order], rtol=0.03)


def test_radiance_without_exif_uses_estimates():
    scene = hdr_scene()
    out = merge_radiance(bracket(scene, T), None, align=False, ref_index=1)
    rel = np.abs(out - scene) / np.maximum(scene, 0.02)
    assert np.median(rel) < 0.03
    assert out.max() > 2.5  # sun recovered from the short exposure, not clipped at 1


def test_ghost_masks_find_the_moving_object_only():
    frames = bracket(hdr_scene(), T, movers=MOVERS, mover_size=SIZE)
    masks = ghost_masks(frames, T, ref_index=1)
    assert masks[1].max() == 0  # the reference never ghosts
    for i in (0, 2):
        # both the object's position in frame i and the reference position disagree
        assert _box(masks[i], MOVERS[i]).mean() > 0.9
        assert _box(masks[i], MOVERS[1]).mean() > 0.9
    static = np.ones(masks[0].shape, bool)
    for yx in MOVERS:
        y, x = yx
        static[max(0, y - 8):y + SIZE + 8, max(0, x - 8):x + SIZE + 8] = False
    assert masks[0][static].mean() < 0.01 and masks[2][static].mean() < 0.01


def test_radiance_deghost_keeps_only_the_reference_copy():
    scene = hdr_scene()
    frames = bracket(scene, T, movers=MOVERS, mover_size=SIZE)
    ghosty = merge_radiance(frames, T, align=False, ref_index=1, deghost=False)
    clean = merge_radiance(frames, T, align=False, ref_index=1, deghost=True)
    for i in (0, 2):  # where the object was only in other frames: background
        bg = _box(scene, MOVERS[i])
        assert np.abs(_box(clean, MOVERS[i]) - bg).mean() < 0.1 * bg.mean()
    # the long exposure dominates the merge, so its copy is a visible ghost without deghosting
    bg = _box(scene, MOVERS[2])
    assert np.abs(_box(ghosty, MOVERS[2]) - bg).mean() > 0.3 * bg.mean()
    # the reference copy stays (dark object, 0.01 x channel tint)
    assert np.abs(_box(clean, MOVERS[1]).mean() - 0.0102) < 0.003


def test_fuse_deghost_removes_copies():
    scene = hdr_scene()
    frames = bracket(scene, T, movers=MOVERS, mover_size=SIZE)
    ref_bg = fuse(bracket(scene, T), align=False)
    ghosty = fuse(frames, align=False)
    clean = fuse(frames, align=False, deghost=True, ref_index=1, exposures=T)
    for i in (0, 2):
        bg = _box(ref_bg, MOVERS[i])
        assert np.abs(_box(clean, MOVERS[i]) - bg).mean() < 0.5 * np.abs(
            _box(ghosty, MOVERS[i]) - bg).mean()


def test_fuse_default_is_unchanged_without_deghost(scene):
    frames = [scene * 0.25, scene, np.clip(scene * 4, 0, 1)]
    a = fuse(frames, align=False)
    b = fuse(frames, align=False, deghost=False)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)


# ---- the AI decision: how to merge -------------------------------------------------------

def _req(exposures=T, movers=MOVERS):
    from lumora.ai.hdr import build_hdr_request

    frames = bracket(hdr_scene(), list(T), movers=movers, mover_size=SIZE)
    return build_hdr_request(frames, exposures)


def test_hdr_request_measures_frames_and_motion():
    req = _req()
    assert len(req.frames) == 3 and len(req.thumbnails) == 4  # 3 frames + motion map
    assert req.frames[0].clipped_pct < req.frames[2].clipped_pct
    assert req.frames[0].ghost_pct > 0 and req.frames[1].ghost_pct == 0
    assert req.exposures_known


def test_hdr_fallback_rules():
    from lumora.ai.hdr import HDR_TASK

    plan = HDR_TASK.fallback(_req())
    assert plan.mode == "radiance" and plan.reference == 1 and plan.deghost
    still = HDR_TASK.fallback(_req(movers=None))
    assert not still.deghost
    no_exif = HDR_TASK.fallback(_req(exposures=None))
    assert no_exif.mode == "fusion"


@pytest.mark.parametrize("bad, msg", [
    ({"mode": "radiance", "reference": 5}, "reference"),
    ({"mode": "radiance", "reference": 1, "exclude": [1]}, "reference"),
    ({"mode": "radiance", "reference": 0, "exclude": [1, 2]}, "at least 2"),
])
def test_hdr_check_rejects_unusable_plans(bad, msg):
    from lumora.ai.hdr import HDR_TASK
    from lumora.ai.task import TaskError

    with pytest.raises(TaskError, match=msg):
        HDR_TASK.parse(_req(), json.dumps(bad))


def test_hdr_task_round_trips_through_a_request_folder(tmp_path):
    from lumora.ai import external
    from lumora.ai.hdr import HDR_TASK

    d = external.prepare(HDR_TASK, _req(), tmp_path)
    info = external.describe(d)
    assert info["task"] == "hdr_merge" and len(info["images"]) == 4
    _, _, out, _ = external.submit(d, {"mode": "fusion", "reference": 0, "deghost": True})
    assert out.mode == "fusion" and out.reference == 0


# ---- tools ---------------------------------------------------------------------------------

@pytest.fixture
def bracket_files(tmp_path):
    from lumora.core.io import write_linear_tiff

    frames = bracket(hdr_scene(), T, movers=MOVERS, mover_size=SIZE)
    return [str(write_linear_tiff(f, tmp_path / f"b{i}.tif")) for i, f in enumerate(frames)]


def test_merge_hdr_tool_with_rule_plan(bracket_files, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image

    out = tmp_path / "hdr.tif"
    res = run_tool("merge_hdr", {"files": bracket_files, "output_path": str(out),
                                 "exposures": T, "align": False})
    assert res["decided_by"] == "rule" and res["plan"]["mode"] == "radiance"
    assert read_image(out).data.max() > 2.5


def test_prepare_then_merge_hdr_with_an_ai_plan(bracket_files, tmp_path):
    from lumora.agent.tools import run_tool

    info = run_tool("prepare_hdr", {"files": bracket_files, "exposures": T})
    assert info["task"] == "hdr_merge" and len(info["images"]) == 4
    bad = run_tool("merge_hdr", {"request": info["request"], "plan": {"reference": 9},
                                 "output_path": str(tmp_path / "x.tif")})
    assert bad["rejected"] and "reference" in bad["reason"]
    res = run_tool("merge_hdr", {"request": info["request"], "decided_by": "claude-chat",
                                 "plan": {"mode": "fusion", "reference": 1, "deghost": True,
                                          "reason": "soft look"},
                                 "output_path": str(tmp_path / "f.jpg"), "align": False})
    assert res["decided_by"] == "claude-chat" and res["plan"]["mode"] == "fusion"
    assert (tmp_path / "f.jpg").exists()


def test_fuse_keeps_the_scene_brightness(scene):
    # regression: OpenCV's MergeMertens divides its input by 255, so 0..1 floats came out
    # almost black
    frames = [scene * 0.25, scene, np.clip(scene * 4, 0, 1)]
    out = fuse(frames, align=False)
    assert 0.5 * scene.mean() < out.mean() < 2.0 * scene.mean()


def test_cli_hdr_uses_the_rule_plan(bracket_files, tmp_path):
    from typer.testing import CliRunner

    from lumora.cli import app

    res = CliRunner().invoke(app, ["hdr", *bracket_files, "--out", str(tmp_path / "h.jpg")])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["decided_by"] == "rule"


def test_merge_hdr_returns_preview_and_state(bracket_files, tmp_path):
    from lumora.agent.tools import run_tool

    out = tmp_path / "hdr.tif"
    res = run_tool("merge_hdr", {"files": bracket_files, "output_path": str(out),
                                 "exposures": T, "align": False,
                                 "preview": {"max_side": 64}})
    assert res["images"] == [res["preview_path"]] == [str(tmp_path / "hdr_preview.jpg")]
    st = res["state"]
    assert st["tool"] == "merge_hdr" and st["decided_by"] == "rule"
    assert st["plan"] == res["plan"] and st["outputs"]["output_path"] == str(out)
    assert len(st["inputs"]["files"]) == len(bracket_files)
    none = run_tool("merge_hdr", {"files": bracket_files, "output_path": str(out),
                                  "exposures": T, "align": False, "preview": None})
    assert "preview_path" not in none and none["state"]["tool"] == "merge_hdr"


def test_executing_tools_record_a_merge_node_in_the_output_session(bracket_files, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.ai.session import EditSession

    out = tmp_path / "hdr.tif"
    res = run_tool("merge_hdr", {"files": bracket_files, "output_path": str(out),
                                 "exposures": T, "align": False})
    s = EditSession.open(out)
    node = s.node(res["session_node"])
    assert node.kind == "merge" and node.label == "merge_hdr" and node.by == "rule"
    assert s.state.head == node.id
    again = run_tool("merge_hdr", {"files": bracket_files, "output_path": str(out),
                                   "exposures": T, "align": False})
    assert EditSession.open(out).state.head == again["session_node"]
