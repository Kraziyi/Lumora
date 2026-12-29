"""Two ways to finish a photo: natural (keep the photo's own look) and crafted (rebuild the
light, elaborate finish). The person chooses per edit; branches of one photo may differ."""

import json

import cv2
import numpy as np
import pytest

from lumora.agent.tools import REGISTRY, run_tool
from lumora.ai.session import EditSession
from lumora.ai.task import TaskError
from lumora.core.params import EditParams, LightParams, LightRays

DESIGN = {"light": "low sun from the left, through the gap", "first_look": "the lit ridge",
          "quiet": "upper sky and foreground", "depth": "ridges paler with distance",
          "colour": "warm light, blue-grey shade"}


@pytest.fixture
def photo(tmp_path):
    yy, xx = np.mgrid[0:300, 0:450] / np.array([300, 450]).reshape(2, 1, 1)
    y = np.where(yy < 0.5, 0.6 + 0.2 * xx, 0.25 + 0.1 * np.sin(xx * 20))
    rgb = np.stack([y, y * 0.95, y * (0.8 + 0.3 * (yy < 0.5))], -1).clip(0, 1)
    p = tmp_path / "ridge.png"
    cv2.imwrite(str(p), (rgb[..., ::-1] * 255).astype(np.uint8))
    return p


def _message(req):
    return (req / "message.md").read_text(encoding="utf-8")


def _plan(**kw):
    return {"intent": "x", "adjustments": {"tone": {"exposure_ev": -1.2}}, **kw}


def test_natural_is_the_default(photo):
    s = EditSession.open(photo)
    req = s.prepare()
    assert "Finish: natural" in _message(req)
    assert "light_design" not in _message(req)
    res = s.submit(req, _plan())
    assert s.finish() == "natural"
    assert any("darker than the camera" in c for c in res["checks"])


def test_crafted_asks_for_a_light_design_first(photo):
    s = EditSession.open(photo)
    req = s.prepare(finish="crafted")
    assert "Finish: crafted" in _message(req) and "light_design" in _message(req)
    with pytest.raises(TaskError, match="light_design"):
        s.submit(req, _plan())
    s.submit(req, _plan(light_design=DESIGN))
    assert s.finish() == "crafted"


def test_later_turns_inherit_the_finish_and_see_the_design(photo):
    s = EditSession.open(photo)
    s.submit(s.prepare(finish="crafted"), _plan(light_design=DESIGN))
    s.tweak({"tone.contrast": 0.1})
    s = EditSession.open(photo)
    req = s.prepare("calmer sky")
    assert "Finish: crafted" in _message(req) and "the lit ridge" in _message(req)
    s.submit(req, _plan())  # the design is known, no need to repeat it
    assert s.finish() == "crafted"
    n = s.strength(s.state.head, 0.5)
    assert s.finish(n.id) == "crafted"


def test_two_finishes_of_one_photo_live_side_by_side(photo):
    s = EditSession.open(photo)
    a = s.submit(s.prepare(), _plan())["head"]
    root = s.root.id
    b = s.submit(s.prepare(from_node=root, finish="crafted"),
                 _plan(light_design=DESIGN))["nodes"][-1]["id"]
    assert (s.finish(a), s.finish(b)) == ("natural", "crafted")


def test_a_deliberate_look_is_not_reported_as_damage(photo):
    s = EditSession.open(photo)
    req = s.prepare(finish="crafted")
    res = s.submit(req, _plan(light_design=DESIGN))
    assert not [c for c in res["checks"] if "camera JPEG" in c]
    assert res["metrics"]["camera"]["darker_by"] > 0.06  # still measured


def test_real_damage_is_reported_in_both(photo):
    blown = {"tone": {"exposure_ev": 2.5}}
    for finish in ("natural", "crafted"):
        s = EditSession.open(photo)
        s._ensure_root()
        res = s.submit(s.prepare(from_node=s.root.id, finish=finish),
                       {"intent": "x", "adjustments": blown, "light_design": DESIGN})
        checks = s.measure(res["nodes"][-1]["id"])["checks"]
        assert any("highlights clipped" in c for c in checks), finish


def test_light_shaping_needs_the_crafted_finish(photo):
    light = {"light": {"sculpt": 0.5, "glow": 7}}
    s = EditSession.open(photo)
    res = s.submit(s.prepare(), {"intent": "x", "adjustments": light})
    assert s.current().light == EditParams().light
    assert any("crafted" in w for w in res["warnings"])
    s.submit(s.prepare(finish="crafted"),
             {"intent": "x", "adjustments": light, "light_design": DESIGN})
    assert s.current().light.sculpt == 0.5 and s.current().light.glow == 1.0


def test_by_hand_light_works_in_any_finish(photo):
    s = EditSession.open(photo)
    s.tweak({"light.sculpt": 0.4})
    s.submit(s.prepare("a little darker"), _plan())
    assert s.current().light.sculpt == 0.4


def test_review_knows_the_finish(photo):
    from lumora.ai.review import build_review_request

    s = EditSession.open(photo)
    s.submit(s.prepare(finish="crafted"), _plan(light_design=DESIGN))
    req = build_review_request(s)
    assert req.finish == "crafted" and "the lit ridge" in json.dumps(req.light_design)


def test_tools_and_history(photo):
    r = run_tool("prepare_edit", {"input_path": str(photo), "finish": "crafted"})
    assert "Finish: crafted" in r["message"]
    run_tool("submit_edit", {"request": r["request"], "plan": _plan(light_design=DESIGN)})
    assert run_tool("edit_history", {"input_path": str(photo)})[-1]["finish"] == "crafted"
    r = run_tool("auto_edit", {"input_path": str(photo), "finish": "natural"})
    assert EditSession.open(photo).finish() == "natural"
    assert "finish" in REGISTRY["prepare_edit"].input_model.model_fields


def test_guide_finds_the_heavy_finish():
    for q in ("重度精修 雪山日出", "风光 光影重塑", "competition landscape, heavy finish"):
        assert "landscape/crafted" in run_tool("guide", {"query": q})["ids"], q


def test_masks_named_only_by_the_light_are_found(photo):
    s = EditSession.open(photo)
    s._ensure_root()
    assert {"sky", "depth"} <= set(s._masks_for(EditParams(light=LightParams(haze=0.3))))
    p = EditParams(light=LightParams(rays=[LightRays(x=0.5, y=0, strength=0.4, mask="sky")]))
    assert "sky" in s._masks_for(p)
    assert s._masks_for(EditParams(light=LightParams(glow=0.3))) is None


def test_later_turns_are_told_how_to_change_a_local_edit(photo):
    """`local` adds to what is there: sent again without removing, an edit applies twice."""
    s = EditSession.open(photo)
    first = s.prepare("darker sky")
    assert "applies twice" not in (first / "message.md").read_text(encoding="utf-8")
    plan = json.loads(json.dumps(_plan()))
    plan["local"] = [{"mask": {"components": [{"shape": {
        "type": "linear", "x0": 0.5, "y0": 0, "x1": 0.5, "y1": 0.5}}]},
        "adjustments": {"tone": {"exposure_ev": -0.3}}}]
    s.submit(first, json.dumps(plan))
    text = (s.prepare("darker still") / "message.md").read_text(encoding="utf-8")
    assert "applies twice" in text and "remove_local" in text
