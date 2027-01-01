"""Multi-turn edit sessions: a tree of states, intermediate previews, people in the loop."""

from __future__ import annotations

import json
import re

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from lumora.ai import external
from lumora.ai.answer import Answer, parse_answer
from lumora.ai.plan import EditPlan, apply_plan, apply_stages, drop_locked, lock_violations
from lumora.ai.providers.scripted import ScriptedProvider, ScriptedVLM
from lumora.ai.session import EditSession
from lumora.ai.task import TaskError
from lumora.core.io import write_preview
from lumora.core.params import EditParams, ToneParams
from tests.synthetic import gradient_sky_scene

STAGED = {
    "version": "lumora.answer/2", "kind": "plan",
    "message": "Cooled the light, then darkened the sky.",
    "suggestions": ["less contrast", "try a film look"],
    "plan": {"scene": {"genre": "landscape", "horizon_y": 0.5}, "intent": "cold clear evening",
             "stages": [
                 {"name": "tone", "adjustments": {"tone": {"contrast": 0.2}}},
                 {"name": "colour", "adjustments": {"color": {"temperature_shift": -0.3}}},
                 {"name": "sky", "local": [{"target": "sky",
                                            "adjustments": {"tone": {"exposure_ev": -0.5}}}]}]},
}
VARIANTS = {"kind": "variants", "message": "Three directions.", "variants": [
    {"label": "cold", "plan": {"adjustments": {"color": {"temperature_shift": -0.4}}}},
    {"label": "warm", "plan": {"adjustments": {"color": {"temperature_shift": 0.4}}}},
    {"label": "muted", "plan": {"adjustments": {"color": {"vibrance": -0.4}}}}]}


@pytest.fixture
def photo(tmp_path):
    img = cv2.resize(gradient_sky_scene() * 0.4, (300, 200), interpolation=cv2.INTER_LINEAR)
    (tmp_path / "shoot").mkdir()
    return write_preview(img, tmp_path / "shoot" / "a.png")


def _turn(s: EditSession, answer, prompt=None, previews=True, **kw):
    return s.submit(s.prepare(prompt, **kw), answer, by="claude-chat", previews=previews)


# ---- pure contract: stages, locks, envelope --------------------------------------------

def test_stages_apply_in_order_and_match_the_whole_plan():
    plan = EditPlan.model_validate(STAGED["plan"])
    states = apply_stages(EditParams(), plan)
    assert [n for n, _, _ in states] == ["tone", "colour", "sky"]
    assert states[0][1].tone.contrast == 0.2 and states[0][1].color.temperature_shift == 0
    assert states[1][1].color.temperature_shift == -0.3 and not states[1][1].local
    assert len(states[2][1].local) == 1
    assert apply_plan(EditParams(), plan)[0] == states[-1][1]


def test_lock_violations_and_drop_locked():
    before = EditParams()
    after = EditParams(tone=ToneParams(exposure_ev=0.5, contrast=0.1))
    assert lock_violations(before, after, ["tone.exposure_ev"]) == ["tone.exposure_ev"]
    assert lock_violations(before, after, ["tone"]) == ["tone.contrast", "tone.exposure_ev"]
    assert lock_violations(before, after, ["color"]) == []
    plan = EditPlan.model_validate({"adjustments": {"tone": {"exposure_ev": 1, "contrast": 0.1}},
                                    "local": [{"target": "sky"}]})
    kept = drop_locked(plan, ["tone.exposure_ev", "local"])
    assert kept.adjustments == {"tone": {"contrast": 0.1}} and kept.local == []


def test_answer_envelope_kinds_and_bare_plans():
    assert parse_answer(json.dumps({"intent": "x"})).kind == "plan"  # v1 bare plan
    a = parse_answer(json.dumps(VARIANTS))
    assert [lbl for lbl, _ in a.plans()] == ["cold", "warm", "muted"]
    c = parse_answer('{"kind": "clarify", "clarify": {"question": "Keep the orange?", '
                     '"options": ["keep", "cool it"]}}')
    assert c.plans() == []
    with pytest.raises(TaskError):
        parse_answer('{"kind": "variants", "variants": []}')
    with pytest.raises(TaskError):
        parse_answer('{"kind": "clarify", "clarify": {"question": "?", "options": ["one"]}}')
    with pytest.raises(TaskError):
        parse_answer('{"kind": "plan"}')
    long = Answer(plan=EditPlan(), suggestions=[str(i) for i in range(9)])
    assert len(long.suggestions) == 5


# ---- session tree ---------------------------------------------------------------------

def test_staged_answer_makes_visible_intermediate_states(photo):
    s = EditSession.open(photo)
    res = _turn(s, STAGED, prompt="cold and clear")
    kinds = [n["kind"] for n in res["nodes"]]
    assert kinds == ["stage", "stage", "ai"]
    assert [n["label"] for n in res["nodes"]] == ["tone", "colour", "sky"]
    assert res["message"].startswith("Cooled") and res["suggestions"][0] == "less contrast"
    assert len(res["images"]) == 3 and all(cv2.imread(p) is not None for p in res["images"])
    compare = cv2.imread(res["compare"])
    assert compare.shape[1] > 2 * 300 - 1  # before | after
    s = EditSession.open(photo)
    tone, colour, sky = (s.node(n["id"]) for n in res["nodes"])
    assert colour.parent == tone.id and sky.parent == colour.id and s.state.head == sky.id
    assert tone.params.color.temperature_shift == 0 and sky.params.color.temperature_shift == -0.3


def test_prompt_on_an_intermediate_state_branches(photo):
    s = EditSession.open(photo)
    res = _turn(s, STAGED)
    colour = res["nodes"][1]["id"]
    s.checkout(colour)
    req = s.prepare("remove the purple from the sky")
    _, r, ctx = external.load(req)
    assert ctx["node"] == colour
    assert r.current.color.temperature_shift == -0.3 and not r.current.local
    assert r.base_preview_jpeg  # the starting point is shown for reference
    out = s.submit(req, {"intent": "less purple",
                         "adjustments": {"hsl": {"purple": {"saturation": -0.5}}}})
    s = EditSession.open(photo)
    assert s.node(out["head"]).parent == colour
    assert {c.id for c in s.children(colour)} == {res["nodes"][2]["id"], out["head"]}


def test_answer_for_an_old_state_becomes_a_branch_not_an_error(photo):
    s = EditSession.open(photo)
    req = s.prepare("warmer")
    s.tweak({"tone.exposure_ev": "+0.3"})  # the person moved on meanwhile
    res = s.submit(req, {"adjustments": {"color": {"temperature_shift": 0.2}}})
    assert res["branched"]
    assert s.node(res["head"]).parent == s.root.id


def test_manual_tweak_is_relative_locked_and_described_to_the_ai(photo):
    s = EditSession.open(photo)
    n = s.tweak({"tone.exposure_ev": "+0.3", "color.vibrance": 0.2})
    start = s.node(n.parent).params.tone.exposure_ev
    assert start == 0  # a finished picture starts as it is
    assert np.isclose(n.params.tone.exposure_ev, start + 0.3)
    assert n.kind == "user" and set(n.changed) == {"tone.exposure_ev", "color.vibrance"}
    assert s.state.locks == ["tone.exposure_ev", "color.vibrance"]
    d = external.describe(s.prepare("moodier"))
    assert re.search(r"\[photographer \(by hand\)\] changed .*tone\.exposure_ev [\d.]+ -> ",
                     d["message"])
    assert "Locked fields (keep their current values): tone.exposure_ev" in d["message"]
    with pytest.raises(KeyError, match="unknown parameter"):
        s.tweak({"tone.nope": 1})


def test_answers_that_change_locked_fields_are_rejected(photo):
    s = EditSession.open(photo)
    s.lock("white_balance", "tone.exposure_ev")
    req = s.prepare("brighter")
    with pytest.raises(TaskError, match="locked fields tone.exposure_ev"):
        s.submit(req, {"adjustments": {"tone": {"exposure_ev": 2.0}}})
    with pytest.raises(TaskError, match="variant 'b'"):
        s.submit(req, {"kind": "variants", "variants": [
            {"label": "a", "plan": {}}, {"label": "b", "plan": {
                "adjustments": {"white_balance": {"temperature_k": 3000}}}}]})
    s.submit(req, {"adjustments": {"tone": {"shadows": 0.3}}})
    assert s.unlock("tone") == ["white_balance"]


def test_rule_fallback_respects_locks(photo, monkeypatch):
    monkeypatch.delenv("LUMORA_GRADER", raising=False)
    s = EditSession.open(photo)
    s.tweak({"color.temperature_shift": 0.0})
    before = s.current()
    res = s.run("much warmer", providers=[], previews=False)
    assert res["kind"] == "plan" and "Rule-based" in res["message"]
    assert s.current().color.temperature_shift == before.color.temperature_shift


def test_variants_selection_feeds_back(photo):
    s = EditSession.open(photo)
    res = _turn(s, VARIANTS, prompt="give me options", kind="variants")
    ids = [n["id"] for n in res["nodes"]]
    assert [n["kind"] for n in res["nodes"]] == ["variant"] * 3
    assert len({s.node(i).parent for i in ids}) == 1  # siblings
    sheet = cv2.imread(res["images"][0])
    assert sheet.shape[1] > 3 * 150
    s.select(ids[1])
    assert s.state.head == ids[1]
    assert s.state.feedback[-1] == 'picked "warm" over "cold", "muted"'
    d = external.describe(s.prepare("a bit more"))
    assert 'picked "warm"' in d["message"]


def test_variants_request_asks_for_n_directions(photo):
    s = EditSession.open(photo)
    d = external.describe(s.prepare("options", kind="variants", n_variants=2))
    assert '2 clearly different directions' in d["message"]


def test_clarify_makes_no_state_and_the_reply_reaches_the_next_turn(photo):
    s = EditSession.open(photo)
    res = _turn(s, {"kind": "clarify", "clarify": {
        "question": "Keep the sunset orange?", "options": ["keep", "cool it down"]}},
        prompt="make it nicer")
    assert res["clarify"]["options"] == ["keep", "cool it down"] and res["nodes"] == []
    assert len(s.state.nodes) == 1
    d = external.describe(s.prepare("keep"))
    assert 'You asked "Keep the sunset orange?"' in d["message"]
    s.submit(d["request"], {"intent": "keep orange"})
    assert s.state.pending_clarify is None


def test_undo_redo_checkout_never_lose_states(photo):
    s = EditSession.open(photo)
    a = _turn(s, {"adjustments": {"tone": {"contrast": 0.2}}})["head"]
    b = _turn(s, {"adjustments": {"tone": {"contrast": 0.4}}})["head"]
    assert s.undo().id == a and s.undo().id == s.root.id and s.undo().id == s.root.id
    assert s.redo().id == a and s.redo().id == b
    assert len(s.state.nodes) == 3
    with pytest.raises(KeyError):
        s.checkout("n99")


def test_strength_makes_a_sibling(photo):
    s = EditSession.open(photo)
    res = _turn(s, {"adjustments": {"color": {"temperature_shift": -0.4}}})
    half = s.strength(res["head"], 0.5)
    assert half.parent == s.node(res["head"]).parent and half.kind == "strength"
    assert np.isclose(half.params.color.temperature_shift, -0.2)
    staged = _turn(s, STAGED)
    mid = s.strength(staged["nodes"][1]["id"], 0.5)  # strength of a stage: stages up to it
    assert np.isclose(mid.params.color.temperature_shift, -0.1 - 0.15)
    with pytest.raises(ValueError):
        s.strength(s.root.id, 0.5)


def test_ratings_reach_the_ai(photo):
    s = EditSession.open(photo)
    head = _turn(s, {"intent": "airy", "adjustments": {"tone": {"exposure_ev": 0.5}}})["head"]
    s.rate(head, good=False, note="too bright")
    assert s.node(head).rating.good is False
    assert "disliked " + head + " (airy): too bright" in external.describe(
        s.prepare("try again"))["message"]


def test_preview_cache_and_render(photo, tmp_path):
    s = EditSession.open(photo)
    head = _turn(s, {"adjustments": {"tone": {"exposure_ev": 0.5}}}, previews=False)["head"]
    p = s.preview(head, max_side=128)
    assert cv2.imread(str(p)).shape[:2] == (85, 128)
    mtime = p.stat().st_mtime_ns
    assert s.preview(head, max_side=128).stat().st_mtime_ns == mtime  # cached
    out = s.render(tmp_path / "r.jpg", s.root.id)
    assert cv2.imread(str(out)).shape[:2] == (200, 300)


def test_v1_history_is_migrated(photo):
    from lumora.ai.edit import EditHistory, EditStep

    h = EditHistory.open(photo)
    for ev in (0.2, 0.6):
        h.steps.append(EditStep(at="2026-12-12T00:00:00", mode="prompt", decided_by="old",
                                params=EditParams(tone=ToneParams(exposure_ev=ev)),
                                plan=EditPlan(intent=f"ev {ev}")))
    h.save()
    s = EditSession.open(photo)
    assert [n.params.tone.exposure_ev for n in s.path()] == [0, 0.2, 0.6]
    assert s.node().by == "old" and s.undo().plan.intent == "ev 0.2"


def test_merge_nodes_from_tools(photo):
    s = EditSession.open(photo)
    n = s.add_node("merge", by="merge_hdr", label="3-frame HDR",
                   extra={"tool": "merge_hdr", "outputs": ["hdr.tif"]})
    assert s.root.id == n.id and n.kind == "merge"
    head = _turn(s, {"adjustments": {"tone": {"contrast": 0.1}}}, previews=False)["head"]
    assert s.node(head).parent == n.id


def test_built_in_vlm_answers_with_the_envelope(photo):
    vlm = ScriptedVLM([json.dumps(STAGED)])
    s = EditSession.open(photo)
    res = s.run("cold", providers=[vlm], previews=False)
    assert res["kind"] == "plan" and len(res["nodes"]) == 3 and res["nodes"][-1]["by"] == (
        "scripted-vlm")
    system, messages = vlm.calls[0]
    assert "lumora.answer/2" in system and len(messages[0]["images"]) == 1  # fresh: no base


def test_plan_only_providers_still_work_for_edit_turns(photo):
    p = ScriptedProvider([{"intent": "cooler", "adjustments": {
        "color": {"temperature_shift": -0.2}}}])
    s = EditSession.open(photo)
    res = s.run("cooler", providers=[p], previews=False)
    assert res["nodes"][0]["by"] == "scripted"
    assert s.current().color.temperature_shift == -0.2


# ---- CLI and agent tools --------------------------------------------------------------

def test_cli_session_commands(photo, tmp_path):
    from lumora.cli import app

    run = CliRunner()
    r = run.invoke(app, ["ai", "prepare", str(photo), "--prompt", "cold"])
    req = json.loads(r.output)["request"]
    ans = tmp_path / "a.json"
    ans.write_text(json.dumps(STAGED))
    r = run.invoke(app, ["ai", "submit", req, str(ans), "--by", "claude-chat"])
    assert r.exit_code == 0, r.output
    nodes = json.loads(r.output)["nodes"]
    r = run.invoke(app, ["ai", "tweak", str(photo), "tone.exposure_ev+=0.3", "color.vibrance=0.1"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["kind"] == "user"
    r = run.invoke(app, ["ai", "log", str(photo)])
    assert "<- HEAD" in r.output and "locked: tone.exposure_ev, color.vibrance" in r.output
    r = run.invoke(app, ["ai", "checkout", str(photo), nodes[0]["id"]])
    assert json.loads(r.output)["label"] == "tone"
    r = run.invoke(app, ["ai", "prepare", str(photo), "--from", nodes[1]["id"], "--kind",
                         "variants", "--n", "2"])
    assert r.exit_code == 0, r.output
    r = run.invoke(app, ["ai", "compare", str(photo), nodes[2]["id"]])
    assert cv2.imread(r.output.strip()) is not None
    r = run.invoke(app, ["ai", "checkout", str(photo), "n42"])
    assert r.exit_code == 1


def test_agent_tools_for_sessions(photo):
    from lumora.agent.tools import REGISTRY

    d = REGISTRY["prepare_edit"]({"input_path": str(photo), "prompt": "options",
                                  "kind": "variants", "n_variants": 3})
    res = REGISTRY["submit_edit"]({"request": d["request"], "plan": VARIANTS})
    ids = [n["id"] for n in res["nodes"]]
    picked = REGISTRY["edit_select"]({"input_path": str(photo), "node": ids[2]})
    assert picked["head"] == ids[2] and picked["images"]
    t = REGISTRY["edit_tweak"]({"input_path": str(photo), "changes": {"tone.contrast": 0.3}})
    assert t["locks"] == ["tone.contrast"]
    assert REGISTRY["edit_tweak"]({"input_path": str(photo), "changes": {"x.y": 1}})["rejected"]
    assert REGISTRY["edit_lock"]({"input_path": str(photo), "paths": ["tone"],
                                  "unlock": True})["locks"] == []
    log = REGISTRY["edit_log"]({"input_path": str(photo)})
    assert len(log["nodes"]) == 5 and "<- HEAD" in log["tree"]
    assert REGISTRY["edit_compare"]({"input_path": str(photo)})["images"]
    assert REGISTRY["edit_strength"]({"input_path": str(photo), "node": ids[0],
                                      "strength": 0.5})["kind"] == "strength"
    assert REGISTRY["edit_rate"]({"input_path": str(photo), "good": True})["rating"]["good"]
    assert REGISTRY["edit_redo"]({"input_path": str(photo)})["head"]
    hist = REGISTRY["edit_history"]({"input_path": str(photo)})
    assert [h["kind"] for h in hist] == ["strength"]


# ---- concurrency ----------------------------------------------------------------------

def test_two_sessions_on_one_photo_do_not_lose_states(photo):
    a, b = EditSession.open(photo), EditSession.open(photo)
    a.tweak({"tone.contrast": 0.1})
    b.tweak({"tone.contrast": 0.2})  # b's in-memory state is stale; it reloads first
    s = EditSession.open(photo)
    assert sorted(s.state.nodes) == ["n0", "n1", "n2"]
    assert s.node("n2").parent == "n1"


def test_parallel_changes_are_serialised(photo):
    from concurrent.futures import ThreadPoolExecutor

    EditSession.open(photo).tweak({"tone.contrast": 0.0})
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda i: EditSession.open(photo).rate(None, note=str(i)), range(6)))
    s = EditSession.open(photo)
    assert sorted(f.rsplit(": ", 1)[1] for f in s.state.feedback) == [str(i) for i in range(6)]


def test_lock_timeout_and_stale_lock(photo, monkeypatch):
    import os
    import time

    from lumora.ai.session import session as sm

    s = EditSession.open(photo)
    s.tweak({"tone.contrast": 0.1})
    lock = EditSession.dir_for(photo) / "session.lock"
    lock.write_text("123")
    monkeypatch.setattr(sm, "LOCK_TIMEOUT", 0.2)
    with pytest.raises(sm.SessionBusy):
        with sm._file_lock(lock, timeout=0.2):
            pass
    old = time.time() - sm.LOCK_STALE - 5
    os.utime(lock, (old, old))  # left over from a crashed process
    s.tweak({"tone.contrast": 0.2})
    assert not lock.exists()


def test_a_new_merge_starts_a_new_tree(photo):
    s = EditSession.open(photo)
    s.tweak({"tone.contrast": 0.3})
    m = s.add_node("merge", by="merge_hdr", extra={"tool": "merge_hdr"})
    assert m.parent is None and m.params == EditParams() and s.root.id == m.id
    assert len(s.roots()) == 2 and s.tree_text().count("\n") == 2


def test_a_tweak_that_cannot_render_leaves_the_session_as_it_was(photo, tmp_path):
    """A film.lut that is not there used to be kept as HEAD, and every later change failed."""
    from lumora.agent.tools import run_tool

    s = EditSession.open(photo)
    head = s.tweak({"tone.contrast": 0.1}).id
    bad = tmp_path / "bad.cube"
    bad.write_text("not a lut", encoding="utf-8")
    for lut in (tmp_path / "missing.cube", bad):
        r = run_tool("edit_tweak", {"input_path": str(photo), "changes": {"film.lut": str(lut)}})
        assert r["rejected"] and lut.name in r["reason"]
        s = EditSession.open(photo)
        assert s.state.head == head and "film.lut" not in s.state.locks
    assert "rejected" not in run_tool(
        "edit_tweak", {"input_path": str(photo), "changes": {"tone.contrast": 0.2}})


def test_a_spec_is_found_by_its_spec_id_too():
    from lumora.agent.tools import run_tool

    spec = run_tool("get_task_spec", {"task": "edit"})
    assert run_tool("get_task_spec", {"task": spec["spec_id"]}) == spec


def test_no_tool_tells_the_ai_to_skip_looking_at_its_result():
    from lumora.agent.tools import REGISTRY

    assert not [n for n, t in REGISTRY.items() if "only for nonempty checks" in t.description]
