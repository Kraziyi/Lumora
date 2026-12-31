"""One name per idea (docs/naming.md), and every former name keeps working."""

import json
import re

import cv2
import numpy as np
import pytest

from lumora.agent.tools import REGISTRY, run_tool
from lumora.ai.config import AIConfig
from lumora.ai.session import EditSession
from lumora.ai.task import get_task, list_tasks
from lumora.core.names import Renamed
from lumora.core.params import EditParams, current_path


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "a.jpg"
    ramp = np.linspace(40, 200, 90, dtype=np.uint8)
    cv2.imwrite(str(p), np.dstack([np.tile(ramp, (60, 1))] * 3))
    return str(p)


# ---- the rules -----------------------------------------------------------------------------


def test_a_prepare_tool_and_its_task_share_a_word():
    for name, t in REGISTRY.items():
        if name.startswith("prepare_"):
            assert t.decision, name
            if t.decision.task is not None:  # prepare_script: the script is the AI's own
                assert t.decision.task == name.removeprefix("prepare_"), name
    assert [n for n, t in REGISTRY.items() if n.startswith("prepare_")
            and t.decision.task is None] == ["prepare_script"]


def test_every_task_a_tool_names_exists():
    named = {t.decision.task for t in REGISTRY.values() if t.decision and t.decision.task}
    assert named <= set(list_tasks())


def test_edit_and_cull_tools_start_with_their_object():
    verbs = ("prepare_", "submit_", "auto_")
    for name in REGISTRY:
        if re.search(r"_(edit|cull)$", name):
            assert name.startswith(verbs), f"{name}: edit_x or cull_x"


def test_one_name_for_a_list_of_photos_and_for_an_output_folder():
    former = {"images", "photos", "input_paths", "image_paths", "out_dir", "output_folder"}
    for name, t in REGISTRY.items():
        assert not former & set(t.input_model.model_fields), name


def _numbers(model, path=""):
    from lumora.agent.registry import _models

    for key, f in model.model_fields.items():
        subs = _models(f.annotation)
        for sub in subs:
            yield from _numbers(sub, f"{path}{key}.")
        if not subs:
            yield f"{path}{key}", f


def test_angles_say_so():
    for path, f in _numbers(EditParams):
        top = max((m.le for m in f.metadata if getattr(m, "le", None) is not None), default=0)
        if top in (45, 180, 360):
            assert path.endswith("_deg"), path


def test_names_are_plain_ascii_words():
    names = [*REGISTRY, *list_tasks(), *(k for t in REGISTRY.values()
                                         for k in t.input_model.model_fields)]
    assert [n for n in names if not re.fullmatch(r"[a-z][a-z0-9_]*", n)] == []


# ---- former names ---------------------------------------------------------------------------


def _all(cls):
    for c in cls.__subclasses__():
        yield c
        yield from _all(c)


def test_a_former_name_is_never_a_name_in_use():
    for model in _all(Renamed):
        for old, new in model.OLD_NAMES.items():
            assert old not in model.model_fields and new in model.model_fields, (model, old)
    for t in REGISTRY.values():
        assert not set(t.old_names) & set(list(REGISTRY))
    for n in list_tasks():
        assert not set(get_task(n).old_names) & set(list_tasks())


def test_former_tool_and_argument_names_still_work(photo, tmp_path):
    run_tool("edit_tweak", {"input_path": photo, "changes": {"tone.contrast": 0.2}})
    assert run_tool("undo_edit", {"input_path": photo})["params"]["tone"]["contrast"] == 0
    assert "undo_edit" not in list(REGISTRY)
    res = run_tool("edit_export_many", {"images": [photo], "out_dir": str(tmp_path / "o")})
    assert len(res["exported"]) == 1
    assert run_tool("edit_lock", {"input_path": photo, "paths": ["tone"]})["locks"] == ["tone"]
    with pytest.raises(ValueError, match="unknown argument 'images'"):  # both: today's counts
        run_tool("edit_export_many", {"images": [photo], "files": [photo], "output_dir": "o"})


def test_photos_reach_a_tool_over_mcp_by_either_name(photo, tmp_path):
    """`images` is also the MCP word for how to send previews; a list of photos was refused."""
    pytest.importorskip("mcp")
    from lumora.agent import mcp_server

    for key in ("files", "images"):
        reply = mcp_server.call("edit_export_many", {
            key: [photo], "output_dir": str(tmp_path / key)})
        assert len(json.loads(reply[0].text)["exported"]) == 1


def test_saved_edits_plans_and_locks_with_former_names(photo):
    old = {"palette": {"amount": 0.5, "warm_hue": 12, "cool_hue": 192}, "deblur": {"deg": 30}}
    p = EditParams.model_validate(old)
    assert (p.palette.warm_hue_deg, p.palette.cool_hue_deg, p.deblur.angle_deg) == (12, 192, 30)
    assert "warm_hue" not in p.palette.model_dump()
    req = run_tool("prepare_edit", {"input_path": photo})["request"]
    res = run_tool("submit_edit", {"request": req, "plan": {
        "summary": "x", "adjustments": {"palette": {"amount": 0.4, "warm_hue": 335}}}})
    assert "warm_hue" not in json.dumps(res["warnings"])
    s = EditSession.open(photo)
    assert s.current().palette.warm_hue_deg == 335
    s.tweak({"palette.warm_hue": 20})
    assert s.current().palette.warm_hue_deg == 20
    assert s.state.locks == ["palette.warm_hue_deg"]
    assert s.unlock("palette.warm_hue") == []
    saved = s.state.model_dump() | {"locks": ["palette.warm_hue", "tone"]}
    assert type(s.state).model_validate(saved).locks == ["palette.warm_hue_deg", "tone"]
    assert current_path("local") == "local" and current_path("nope.x") == "nope.x"


def test_former_task_names_in_requests_and_config():
    assert get_task("hdr_merge") is get_task("hdr") and "hdr_merge" not in list_tasks()
    cfg = AIConfig.model_validate({"chain": ["rule"], "tasks": {"qa_review": {
        "chain": ["claude"]}}})
    assert cfg.chain_for("review") == ["claude"] and cfg.chain_for("hdr") == ["rule"]
