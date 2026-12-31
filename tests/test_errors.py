"""An error tells the AI what to do next: the right name, or the tool that lists the names.

The wrong names below are the ones an AI made up when it used the public tools (Dec 2026)."""

import json

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.core.names import closest_name


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), np.full((60, 90, 3), 120, np.uint8))
    return str(p)


def reason(tool, args):
    try:
        res = run_tool(tool, args)
    except Exception as e:  # noqa: BLE001 - the message is what is tested, raised or returned
        return str(e)
    assert res["rejected"] is True
    return res["reason"]


@pytest.mark.parametrize("wrong,right", [
    ("tone.exposure", "tone.exposure_ev"), ("exposure_ev", "tone.exposure_ev"),
    ("tone.exposre_ev", "tone.exposure_ev"), ("retouch.pore_refin", "retouch.pore_refine"),
])
def test_an_unknown_parameter_names_the_right_one(photo, wrong, right):
    msg = reason("edit_tweak", {"input_path": photo, "changes": {wrong: 0.1}})
    assert f"unknown parameter '{wrong}'" in msg and f"did you mean '{right}'" in msg
    assert '"' not in msg  # no quotes round the whole sentence


def test_a_plan_field_that_was_ignored_names_the_right_one(photo):
    req = run_tool("prepare_edit", {"input_path": photo})["request"]
    res = run_tool("submit_edit", {"request": req, "plan": {
        "summary": "x", "adjustments": {"tone": {"exposure": 0.3}}}})
    assert "did you mean 'exposure_ev'" in json.dumps(res["warnings"])


def test_an_unknown_state_lists_the_states_and_the_tool(photo):
    run_tool("edit_tweak", {"input_path": photo, "changes": {"tone.contrast": 0.1}})
    msg = reason("edit_checkout", {"input_path": photo, "node": "zz"})
    assert "no state 'zz'" in msg and "n1" in msg and "edit_log" in msg


@pytest.mark.parametrize("wrong,right", [("edit_undo", "undo_edit"), ("cull", "cull_"),
                                         ("detect_meteor", "detect_meteors")])
def test_an_unknown_tool_names_the_closest(wrong, right):
    msg = reason(wrong, {})
    assert f"unknown tool '{wrong}'" in msg and right in msg and "list_tools" in msg


def test_unknown_guide_and_task_ids_name_the_closest():
    assert "did you mean 'portrait/close-up'" in reason("guide", {"ids": ["portrait/closeup"]})
    msg = reason("get_task_spec", {"task": "gradin"})
    assert "unknown AI task 'gradin'" in msg and "'grading'" in msg and "list_ai_tasks" in msg


def test_a_missing_request_says_how_to_get_one(tmp_path):
    msg = reason("submit_edit", {"request": str(tmp_path / "nope"), "plan": {}})
    assert "no request" in msg and "prepare_" in msg and "Errno" not in msg


def test_an_unknown_argument_is_named_once(photo):
    msg = reason("edit_render", {"image": photo, "output_path": "o.jpg"})
    assert msg.count("'image'") == 1


def test_closest_name():
    names = ["undo_edit", "edit_undone", "tone.contrast", "stars.contrast"]
    assert closest_name("edit_undo", names) == "undo_edit"  # the same words come first
    assert closest_name("contrast", names) is None  # two sections have it: do not guess
    assert closest_name("zzz", names) is None
