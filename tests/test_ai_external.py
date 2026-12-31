"""External AI workflow: prepare -> the AI decides -> submit, with per-image history."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from lumora.ai import external
from lumora.ai.edit import edit_with_providers, prepare_edit, submit_edit, undo_edit
from lumora.ai.session import EditSession
from lumora.ai.task import TaskError
from lumora.core.io import write_preview
from tests.synthetic import gradient_sky_scene

PLAN = {"scene": {"genre": "landscape", "horizon_y": 0.5}, "intent": "cool and clear",
        "adjustments": {"color": {"temperature_shift": -0.3}, "presence": {"dehaze": 0.2}},
        "local": [{"target": "sky", "adjustments": {"tone": {"exposure_ev": -0.4}}}]}


@pytest.fixture
def photo(tmp_path):
    img = cv2.resize(gradient_sky_scene() * 0.4, (300, 200), interpolation=cv2.INTER_LINEAR)
    (tmp_path / "shoot").mkdir()
    return write_preview(img, tmp_path / "shoot" / "a.png")


def test_prepare_writes_everything_an_ai_needs(photo):
    req = prepare_edit(photo)
    d = external.describe(req)
    assert d["task"] == "edit"
    assert "lumora.edit_plan/1" in d["instructions"]
    assert "lumora.answer/2" in d["instructions"]
    assert "base grade" in d["message"]
    assert d["schema"]["title"] == "Answer"
    preview = cv2.imread(d["images"][0])
    assert preview is not None and preview.shape[:2] == (200, 300)
    assert req.parent == photo.parent / ".lumora" / "sessions" / "a.png" / "requests"


def test_submit_validates_records_and_renders(photo, tmp_path):
    req = prepare_edit(photo)
    res = submit_edit(req, PLAN, decided_by="claude-chat", out=tmp_path / "out.jpg")
    assert res["decided_by"] == "claude-chat" and res["step"] == 1
    assert (tmp_path / "out.jpg").exists()
    s = EditSession.open(photo)
    p = s.current()
    assert p.color.temperature_shift == -0.3 and len(p.local) == 1
    assert p.tone.exposure_ev == 0  # a finished picture keeps the exposure it was given
    assert s.node().plan.intent == "cool and clear"


def test_prompt_round_builds_on_history(photo):
    submit_edit(prepare_edit(photo), PLAN)
    req = prepare_edit(photo, prompt="warmer sunset look")
    task, r, ctx = external.load(req)
    assert r.mode == "prompt" and r.prompt == "warmer sunset look"
    assert r.current.color.temperature_shift == -0.3
    assert r.history[0].intent == "cool and clear"
    assert "warmer sunset look" in external.describe(req)["message"]
    submit_edit(req, {"intent": "warm", "adjustments": {"color": {"temperature_shift": 0.4}}})
    p = EditSession.open(photo).current()
    assert p.color.temperature_shift == 0.4 and p.presence.dehaze == 0.2
    assert undo_edit(photo).color.temperature_shift == -0.3


def test_rejected_answers_explain_and_change_nothing(photo):
    req = prepare_edit(photo)
    with pytest.raises(TaskError):
        submit_edit(req, "I think it should be warmer")
    with pytest.raises(TaskError):
        submit_edit(req, {"adjustments": {"curve": {"master": 3}}})
    assert len(EditSession.open(photo).state.nodes) == 1  # only the starting state
    submit_edit(req, PLAN)  # a corrected answer to the same request still works


def test_stale_request_becomes_a_branch(photo):
    a, b = prepare_edit(photo), prepare_edit(photo)
    submit_edit(a, PLAN)
    res = submit_edit(b, {"intent": "warm", "adjustments": {"color": {"temperature_shift": 0.2}}})
    assert res["branched"]
    s = EditSession.open(photo)
    assert len(s.children(s.root.id)) == 2  # both answers are children of the start


def test_built_in_providers_fall_back_to_rules_and_record(photo, monkeypatch):
    monkeypatch.delenv("LUMORA_GRADER", raising=False)
    res = edit_with_providers(photo, providers="openai-compat:x@http://localhost:9/v1",
                              allow_remote=True)
    assert res["decided_by"] == "rule"
    assert [a["ok"] for a in res["attempts"]] == [False, True]
    assert EditSession.open(photo).node().by == "rule"


def test_any_task_roundtrips_through_a_request_folder(tmp_path):
    from lumora.ai.meteor import MeteorReviewRequest
    from lumora.multi.meteor_filters import MeteorCandidate

    req = MeteorReviewRequest(shower="geminids", candidates=[
        MeteorCandidate(id="m1", length_px=200, crop_jpeg=b"\xff\xd8one"),
        MeteorCandidate(id="m2", length_px=90, frames_present=3, crop_jpeg=b"\xff\xd8two")])
    d = external.prepare("meteor_review", req, tmp_path)
    _, back, _ = external.load(d)
    assert [c.crop_jpeg for c in back.candidates] == [b"\xff\xd8one", b"\xff\xd8two"]
    with pytest.raises(TaskError, match="m2"):
        external.submit(d, {"verdicts": [{"id": "m1", "label": "meteor"}]})
    _, _, out, _ = external.submit(d, {"verdicts": [{"id": "m1", "label": "meteor"},
                                                    {"id": "m2", "label": "plane"}]})
    assert out.keep() == ["m1"]
    assert json.loads((d / "answer.json").read_text())["verdicts"][1]["label"] == "plane"


def test_cli_prepare_submit_history(photo, tmp_path):
    from lumora.cli import app

    run = CliRunner()
    r = run.invoke(app, ["ai", "prepare", str(photo), "--prompt", "moody"])
    assert r.exit_code == 0, r.output
    info = json.loads(r.output)
    ans = tmp_path / "plan.json"
    ans.write_text(json.dumps(PLAN))
    r = run.invoke(app, ["ai", "submit", info["request"], str(ans), "--by", "claude-chat",
                         "--out", str(tmp_path / "o.jpg")])
    assert r.exit_code == 0, r.output
    r = run.invoke(app, ["ai", "history", str(photo)])
    assert json.loads(r.output)[0]["decided_by"] == "claude-chat"
    bad = tmp_path / "bad.json"
    bad.write_text("nope")
    r = run.invoke(app, ["ai", "prepare", str(photo)])
    r = run.invoke(app, ["ai", "submit", json.loads(r.output)["request"], str(bad)])
    assert r.exit_code == 1


def test_agent_tools_cover_the_external_flow(photo):
    from lumora.agent.tools import REGISTRY

    d = REGISTRY["prepare_edit"]({"input_path": str(photo)})
    assert d["images"] and d["spec_id"].startswith("edit@") and "instructions" not in d
    bad = REGISTRY["submit_edit"]({"request": d["request"], "plan": {"local": [{}]}})
    assert bad["rejected"]
    ok = REGISTRY["submit_edit"]({"request": d["request"], "plan": PLAN})
    assert ok["step"] == 1
    assert REGISTRY["edit_history"]({"input_path": str(photo)})[0]["decided_by"] == \
        "external-agent"
    assert np.isclose(REGISTRY["edit_undo"]({"input_path": str(photo)})["params"]["color"][
        "temperature_shift"], 0)


def test_spec_id_tracks_instructions_and_schema():
    from lumora.ai.external import spec_id

    a = spec_id("edit", "do x", {"type": "object"})
    assert a == spec_id("edit", "do x", {"type": "object"}) and a.startswith("edit@")
    assert a != spec_id("edit", "do y", {"type": "object"})
    assert a != spec_id("edit", "do x", {"type": "array"})
