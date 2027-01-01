"""An AI looks at the spots on a face before any is healed (task `blemishes`).

Contract: a plan of an AI that turns `retouch.blemish_removal` up heals nothing by itself;
the result says how many spots wait and names `prepare_blemishes`. That request shows every
spot enlarged and numbered, the answer names the ones to heal, and only those go. A person's
own change and the rule (no AI) heal what the rules are sure of, as before.
"""

import json

import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.ai import external
from lumora.ai.blemishes import BLEMISHES_TASK, prepare_blemishes, submit_blemishes
from lumora.ai.edit import edit_with_providers, prepare_edit, submit_edit
from lumora.ai.providers.scripted import ScriptedVLM
from lumora.ai.session import EditSession
from lumora.ai.task import TaskError
from lumora.masks.portrait import Face
from tests.synthetic import portrait_scene

SIDE = 640
PLAN = {"adjustments": {"retouch": {"blemish_removal": 0.5}}}


def _photo(tmp_path, monkeypatch, **kw):
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, truth = portrait_scene(SIDE, SIDE, pores=0.04, **{"blemishes": 10, **kw})
    src = tmp_path / "portrait.tif"
    write_tiff16(img, src)
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path, *_: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    return src


@pytest.fixture
def photo(tmp_path, monkeypatch):
    return _photo(tmp_path, monkeypatch)


def _healed(photo, by="blemish"):
    return [h.points[0] for h in EditSession.open(photo).current().heal if h.by == by]


def _candidates(request):
    return external.load(request)[1].candidates


def test_a_plan_heals_no_spot_nobody_looked_at(photo):
    res = submit_edit(prepare_edit(photo), PLAN)
    assert not _healed(photo)
    assert any("prepare_blemishes" in w for w in res["warnings"])
    assert res["next"][0].startswith("prepare_blemishes")
    # and no later change lets them in by the back door
    s = EditSession.open(photo)
    s.tweak({"tone.exposure_ev": "+0.1"})
    assert not _healed(photo)
    res = submit_edit(prepare_edit(photo), {"deltas": {"tone": {"contrast": 0.05}}})
    assert not _healed(photo) and res["next"][0].startswith("prepare_blemishes")


def test_only_the_picked_spots_are_healed(photo):
    submit_edit(prepare_edit(photo), PLAN)
    req = prepare_blemishes(photo)
    cands = _candidates(req)
    sure = [c for c in cands if c.sure]
    assert len(sure) >= 8 and [c.n for c in cands] == list(range(1, len(cands) + 1))
    pick = [sure[0].n, sure[2].n]
    res = submit_blemishes(req, {"heal": pick, "reason": "two pimples"}, "claude-chat")
    want = {(round(c.x, 3), round(c.y, 3)) for c in cands if c.n in pick}
    assert {(round(x, 3), round(y, 3)) for x, y in _healed(photo)} == want
    assert res["healed"] == 2 and res["left"] == len(cands) - 2 and res["decided_by"] \
        == "claude-chat"
    s = EditSession.open(photo)
    assert s.current().retouch.blemish_removal == 0.5
    # the choice lasts: through another turn, and when the spots are looked for again
    again = submit_edit(prepare_edit(photo), {"deltas": {"tone": {"contrast": 0.05}}})
    assert not any("prepare_blemishes" in t for t in again["next"] + again["warnings"])
    EditSession.open(photo).tweak({"retouch.freckles": 0.8})
    assert len(_healed(photo)) == 2


def test_picking_needs_no_plan_first(photo):
    req = prepare_blemishes(photo, sensitivity=0.7)
    n = next(c.n for c in _candidates(req) if c.sure)
    submit_blemishes(req, {"heal": [n]})
    assert len(_healed(photo)) == 1
    assert EditSession.open(photo).current().retouch.blemish_removal == 0.7


def test_choosing_none_heals_none_and_settles_it(photo):
    submit_edit(prepare_edit(photo), PLAN)
    res = submit_blemishes(prepare_blemishes(photo), {"heal": []})
    assert res["healed"] == 0 and not _healed(photo)
    after = submit_edit(prepare_edit(photo), {"deltas": {"tone": {"contrast": 0.05}}})
    assert not any("prepare_blemishes" in t for t in after["next"] + after["warnings"])


def test_an_ai_may_take_heals_back_but_add_none(photo):
    s = EditSession.open(photo)
    s.tweak({"retouch.blemish_removal": 0.4}, lock=False)
    before = _healed(photo)
    assert len(before) >= 6  # a person's own change heals at once
    res = submit_edit(prepare_edit(photo), {"adjustments": {"retouch": {
        "blemish_removal": 1.0, "heal_skip": [list(before[0])]}}})
    after = _healed(photo)
    assert len(after) == len(before) - 1
    near = [min(np.hypot(x - a, y - b) for a, b in before) for x, y in after]
    assert max(near) < 0.01
    assert res["next"][0].startswith("prepare_blemishes") or not res["warnings"]
    submit_edit(prepare_edit(photo), {"adjustments": {"retouch": {"blemish_removal": 0}}})
    assert not _healed(photo)


def test_moles_are_shown_kept_and_healed_only_when_picked(tmp_path, monkeypatch):
    photo = _photo(tmp_path, monkeypatch, mole=True, blemishes=4)
    req = prepare_blemishes(photo)
    mole = [c for c in _candidates(req) if c.kind == "mole"]
    assert mole and not any(c.sure for c in mole)
    rule = BLEMISHES_TASK.fallback(external.load(req)[1])
    assert mole[0].n not in rule.heal and rule.heal
    submit_blemishes(req, {"heal": [mole[0].n]})
    (x, y), = _healed(photo)
    assert np.hypot(x - mole[0].x, y - mole[0].y) < 0.01


def test_a_doubtful_spot_can_be_picked(photo, monkeypatch):
    from lumora.single import blemish

    real = blemish.detect_blemishes

    def one_doubtful(*a, **k):
        r = real(*a, **k)
        r.spots.pop(0)
        r.doubtful.insert(0, (r.found.pop(0), "on a shadow's edge"))
        return r

    monkeypatch.setattr(blemish, "detect_blemishes", one_doubtful)
    req = prepare_blemishes(photo)
    c = next(c for c in _candidates(req) if c.why)
    assert not c.sure and "shadow" in c.why
    submit_blemishes(req, {"heal": [c.n]})
    assert not _healed(photo) and len(_healed(photo, "ai")) == 1
    # a second look that leaves it out takes the heal back
    submit_blemishes(prepare_blemishes(photo), {"heal": []})
    assert not _healed(photo, "ai")


def test_answers_that_name_no_such_spot_are_refused(photo):
    req = prepare_blemishes(photo)
    with pytest.raises(TaskError, match="999"):
        submit_blemishes(req, {"heal": [999]})
    assert EditSession.open(photo).state.head == "n0"


def test_a_field_the_photographer_locked_is_not_changed(photo):
    s = EditSession.open(photo)
    s.tweak({"retouch.blemish_removal": 0.0})
    s.lock("retouch.blemish_removal")
    with pytest.raises(TaskError, match="locked"):
        prepare_blemishes(photo)


def test_an_answer_to_an_older_state_becomes_a_branch(photo):
    req = prepare_blemishes(photo)
    head = EditSession.open(photo).tweak({"tone.exposure_ev": 0.2}).id
    res = submit_blemishes(req, {"heal": [1]})
    assert res["branched"] and EditSession.open(photo).state.head == head


def test_a_crowded_face_is_picked_in_rounds(photo, monkeypatch):
    from lumora.ai import blemishes

    monkeypatch.setattr(blemishes, "PER_SHEET", 2)
    monkeypatch.setattr(blemishes, "MAX_SHEETS", 2)
    first = prepare_blemishes(photo)
    got = external.load(first)[1]
    assert len(got.candidates) == 4 and got.waiting >= 4
    res = submit_blemishes(first, {"heal": [1, 2]})
    assert res["waiting"] == got.waiting and "prepare_blemishes" in res["next"][0]
    second = external.load(prepare_blemishes(photo))[1]
    seen = {(c.x, c.y) for c in got.candidates}
    assert not seen & {(c.x, c.y) for c in second.candidates}
    submit_blemishes(prepare_blemishes(photo), {"heal": [1]})
    assert len(_healed(photo)) == 3  # the first round stays


def test_a_built_in_model_is_asked_to_pick(photo):
    grade = json.dumps({"kind": "plan", "plan": PLAN})
    vlm = ScriptedVLM([grade, json.dumps({"heal": [1, 3]})])
    res = edit_with_providers(photo, providers=[vlm])
    assert len(vlm.calls) == 2 and len(vlm.calls[1][1][0]["images"]) >= 1
    assert len(_healed(photo)) == 2
    assert res["head"] == EditSession.open(photo).state.head
    assert not any("prepare_blemishes" in t for t in res["next"])


def test_when_the_model_cannot_pick_the_rule_does(photo):
    vlm = ScriptedVLM([json.dumps({"kind": "plan", "plan": PLAN}), "no", "no"])
    edit_with_providers(photo, providers=[vlm])
    assert len(_healed(photo)) >= 8


def test_tools_show_and_take_the_choice(photo):
    out = run_tool("prepare_blemishes", {"input_path": str(photo)})
    assert out["task"] == "blemishes" and out["images"]
    res = run_tool("submit_blemishes", {"request": out["request"], "plan": {"heal": [1]}})
    assert res["healed"] == 1
    bad = run_tool("submit_blemishes", {"request": out["request"], "plan": {"heal": [1]}})
    assert bad["rejected"] and "already" in bad["reason"]


def test_without_a_face_there_is_nothing_to_pick(tmp_path):
    from lumora.core.io import write_tiff16

    src = tmp_path / "noface.tif"
    write_tiff16(portrait_scene(200, 200, blemishes=4)[0], src)
    out = run_tool("prepare_blemishes", {"input_path": str(src)})
    assert out["rejected"] and "no face" in out["reason"]


def test_clean_skin_says_so(tmp_path, monkeypatch):
    from lumora.single import blemish

    src = _photo(tmp_path, monkeypatch, blemishes=0)
    monkeypatch.setattr(blemish, "detect_blemishes", lambda *a, **k: blemish.BlemishResult())
    out = run_tool("prepare_blemishes", {"input_path": str(src)})
    assert out["rejected"] and "no spots" in out["reason"]
