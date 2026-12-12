"""The framing decision: straighten and crop, with user-set geometry locked."""

import json

import pytest

from lumora.ai.framing import (
    FRAMING_TASK,
    FramingPlan,
    apply_framing,
    build_framing_request,
)
from lumora.ai.task import TaskError
from lumora.core.params import EditParams, GeometryParams
from tests.test_level import seascape, tilt


@pytest.fixture
def tilted():
    return tilt(seascape(), 3.0)


def test_request_carries_the_measurement_and_two_views(tilted):
    req = build_framing_request(tilted)
    assert req.level["rotate_deg"] == pytest.approx(3.0, abs=0.2)
    assert len(req.thumbnails) == 2 and req.locked == []


def test_rule_levels_a_confident_horizon_only(tilted):
    plan = FRAMING_TASK.fallback(build_framing_request(tilted))
    assert plan.rotate_deg == pytest.approx(3.0, abs=0.2) and plan.crop is None
    import numpy as np

    flat = np.full((200, 300, 3), 0.2, np.float32)
    assert FRAMING_TASK.fallback(build_framing_request(flat)).rotate_deg is None
    locked = build_framing_request(tilted, locked=["rotate_deg"])
    assert FRAMING_TASK.fallback(locked).rotate_deg is None


def test_check_validates_crop_aspect_and_locks(tilted):
    req = build_framing_request(tilted)  # 600 x 400
    ok = FRAMING_TASK.parse(req, json.dumps(
        {"rotate_deg": 2.9, "crop": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8, "aspect": "3:2"}}))
    assert ok.crop.aspect == "3:2"
    bad = [
        {"crop": {"x": 0.5, "y": 0.0, "w": 0.8, "h": 0.5}},  # outside the frame
        {"crop": {"x": 0.0, "y": 0.0, "w": 0.2, "h": 0.9}},  # too small
        {"crop": {"x": 0.0, "y": 0.0, "w": 0.8, "h": 0.8, "aspect": "1:1"}},  # 3:2 in px
        {"crop": {"x": 0.0, "y": 0.0, "w": 0.8, "h": 0.8, "aspect": "7:5"}},
        {"rotate_deg": 30},
    ]
    for b in bad:
        with pytest.raises(TaskError):
            FRAMING_TASK.parse(req, json.dumps(b))
    lk = build_framing_request(tilted, locked=["rotate_deg", "crop"])
    with pytest.raises(TaskError):
        FRAMING_TASK.parse(lk, json.dumps({"rotate_deg": 1.0}))
    with pytest.raises(TaskError):
        FRAMING_TASK.parse(lk, json.dumps({"crop": "none"}))
    assert FRAMING_TASK.parse(lk, json.dumps({"rotate_deg": None})).rotate_deg is None


def test_apply_framing_keeps_locked_and_null_fields():
    p = EditParams(geometry=GeometryParams(rotate_deg=1.0, crop=(0, 0, 0.5, 0.5)))
    plan = FramingPlan.model_validate({"rotate_deg": 2.0,
                                       "crop": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8}})
    assert apply_framing(p, plan).geometry.rotate_deg == 2.0
    assert apply_framing(p, plan, ["rotate_deg"]).geometry.rotate_deg == 1.0
    assert apply_framing(p, plan, ["crop"]).geometry.crop == (0, 0, 0.5, 0.5)
    assert apply_framing(p, FramingPlan(crop="none")).geometry.crop is None
    assert apply_framing(p, FramingPlan()).geometry == p.geometry


# ---- tools and the edit history ----------------------------------------------------------

@pytest.fixture
def photo(tilted, tmp_path):
    from lumora.core.io import write_linear_tiff

    p = tmp_path / "sea.tif"
    write_linear_tiff(tilted, p)
    return str(p)


def test_prepare_then_submit_framing(photo, tmp_path):
    from lumora.agent.tools import run_tool

    info = run_tool("prepare_framing", {"input_path": photo})
    assert info["task"] == "framing" and len(info["images"]) == 2
    bad = run_tool("submit_framing", {"request": info["request"],
                                      "plan": {"crop": {"x": 0.9, "y": 0, "w": 0.5, "h": 1}}})
    assert bad["rejected"]
    res = run_tool("submit_framing", {
        "request": info["request"], "decided_by": "claude",
        "plan": {"rotate_deg": 3.0, "crop": {"x": 0.0, "y": 0.2, "w": 1.0, "h": 0.6}},
        "output_path": str(tmp_path / "framed.jpg")})
    assert res["decided_by"] == "claude" and res["geometry"]["rotate_deg"] == 3.0
    assert (tmp_path / "framed.jpg").exists()
    again = run_tool("submit_framing", {"request": info["request"], "plan": {}})
    assert again["branched"]  # the edit moved on: the answer becomes a branch, not an error
    from lumora.ai.session import EditSession

    s = EditSession.open(photo)
    assert s.node(again["node"]).parent == s.node(res["node"]).parent
    assert s.node(res["node"]).extra["task"] == "framing"


def test_user_geometry_is_locked_for_the_ai(photo):
    from lumora.agent.tools import run_tool

    run_tool("set_geometry", {"input_path": photo, "rotate_deg": -1.0})
    res = run_tool("auto_framing", {"input_path": photo})  # rule would level by +3
    assert res["decided_by"] == "rule" and res["geometry"]["rotate_deg"] == -1.0
    info = run_tool("prepare_framing", {"input_path": photo})
    req = json.loads((__import__("pathlib").Path(info["request"]) / "request.json")
                     .read_text(encoding="utf-8"))
    assert "rotate_deg" in json.dumps(req)
    rej = run_tool("submit_framing", {"request": info["request"], "plan": {"rotate_deg": 3.0}})
    assert rej["rejected"] and "locked" in rej["reason"]
    un = run_tool("set_geometry", {"input_path": photo, "unlock": ["rotate_deg"]})
    assert un["locked"] == []
    again = run_tool("auto_framing", {"input_path": photo})
    assert again["geometry"]["rotate_deg"] == pytest.approx(3.0, abs=0.2)


def test_measure_level_tool(photo):
    from lumora.agent.tools import run_tool

    res = run_tool("measure_level", {"input_path": photo})
    assert res["source"] == "horizon" and res["rotate_deg"] == pytest.approx(3.0, abs=0.2)
