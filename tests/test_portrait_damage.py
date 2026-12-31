"""The portrait damage checks reach every photo and every reviewer: a cropped photo is measured
like the whole one, and the rule review does not call a damaged face good."""

import json

import pytest

from lumora.ai.checks import run_checks
from lumora.ai.review import REVIEW_TASK, ReviewRequest
from lumora.ai.session import EditSession
from lumora.core.io import write_tiff16
from lumora.masks import portrait
from lumora.masks.portrait import Face
from tests.synthetic import portrait_scene

SIDE = 512
SOFT = {"retouch.skin_refine": 0.9, "retouch.pore_refine": 0.8, "retouch.micro_dodge_burn": 0.6}


@pytest.fixture
def session(tmp_path, monkeypatch):
    img, truth = portrait_scene(SIDE, SIDE, pores=0.04)
    src = tmp_path / "portrait.tif"
    write_tiff16(img, src)
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path, *_: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    return EditSession.open(src)


def _blur_face(s, amount=-1.0):
    """What took the nose's light on 9477: a wide texture local over the skin."""
    s.tweak({"tone.exposure_ev": 0.0, "presence.texture": amount, "presence.clarity": amount},
            lock=False)


@pytest.mark.parametrize("geometry", [
    {"geometry.crop": (0.02, 0.02, 0.96, 0.96)},
    {"geometry.rotate_deg": 3.0},
    {"geometry.flip_h": True, "geometry.crop": (0.05, 0.0, 0.9, 1.0)}])
def test_a_reframed_photo_gets_the_same_portrait_numbers(session, geometry):
    _blur_face(session)
    whole = session.measure()["metrics"]["portrait"]
    assert whole["detail_lost_pct"] > 5
    session.tweak(geometry, lock=False)
    framed = session.measure()["metrics"]["portrait"]
    for k in ("detail_lost_pct", "modelling_lost_pct"):
        assert framed[k] == pytest.approx(whole[k], abs=3), k
    assert framed["added_marks"] == whole["added_marks"]


def test_a_face_cropped_away_is_not_checked(session):
    _blur_face(session)
    session.tweak({"geometry.crop": (0.0, 0.0, 0.12, 0.12)}, lock=False)
    assert not session.measure()["metrics"].get("portrait")


DAMAGE = {"detail_lost_pct": 60.0, "edges_lost_pct": 50.0, "modelling_lost_pct": 45.0,
          "added_marks": 4}


@pytest.mark.parametrize("name", DAMAGE)
def test_the_rule_review_does_not_call_a_damaged_face_good(name):
    m = {"portrait": {name: DAMAGE[name]}}
    req = ReviewRequest(measured=m, checks=run_checks(m))
    out = REVIEW_TASK.fallback(req)
    assert out.verdict == "fix" and [i.kind for i in out.issues] == ["skin"]
    # nothing the rule knows caused it: it says that somebody has to look
    assert out.plan is None and "look" in out.message
    assert REVIEW_TASK.parse(req, out.model_dump_json()) == out


def test_the_rule_review_lowers_the_smoothing_that_took_the_features():
    m = {"portrait": {"detail_lost_pct": 60.0}}
    now = {"retouch.skin_refine": 0.8, "retouch.pore_refine": 0.6}
    out = REVIEW_TASK.fallback(ReviewRequest(measured=m, presence=now))
    assert out.verdict == "fix"
    assert out.plan.deltas["retouch"] == {"skin_refine": -0.4, "pore_refine": -0.3}
    locked = REVIEW_TASK.fallback(ReviewRequest(measured=m, presence=now,
                                                locked=["retouch"]))
    assert locked.plan is None and locked.verdict == "fix"


def test_a_model_still_has_to_repair_what_it_finds():
    from lumora.ai.task import TaskError

    for m in ({}, {"portrait": DAMAGE}):
        with pytest.raises(TaskError, match="plan"):
            REVIEW_TASK.parse(ReviewRequest(measured=m), json.dumps(
                {"verdict": "fix", "issues": [{"kind": "skin", "detail": "soft"}]}))


def test_auto_review_reports_a_face_it_cannot_repair(session, monkeypatch):
    from lumora.agent.tools import run_tool
    from lumora.single import portrait_tone

    session.tweak({"tone.exposure_ev": 0.1}, lock=False)
    head = session.state.head
    real = portrait_tone.portrait_kept
    monkeypatch.setattr(portrait_tone, "portrait_kept",
                        lambda *a, **k: {**real(*a, **k), "added_marks": 4})
    res = run_tool("auto_review", {"input_path": str(session.image)})
    assert res["verdict"] == "fix" and any(i["kind"] == "skin" for i in res["issues"])
    assert EditSession.open(session.image).state.head == head  # nothing changed by rule


def test_auto_review_repairs_an_over_smoothed_face(session, monkeypatch):
    from lumora.agent.tools import run_tool
    from lumora.single import portrait_tone

    session.tweak(SOFT, lock=False)
    real = portrait_tone.portrait_kept
    monkeypatch.setattr(portrait_tone, "portrait_kept",
                        lambda *a, **k: {**real(*a, **k), "detail_lost_pct": 60.0})
    res = run_tool("auto_review", {"input_path": str(session.image)})
    assert res["verdict"] == "fix" and any(i["kind"] == "skin" for i in res["issues"])
    assert EditSession.open(session.image).current().retouch.skin_refine == pytest.approx(0.45)
