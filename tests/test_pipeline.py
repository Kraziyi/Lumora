"""One call for the technical steps of a multi-image job (#74)."""

import json

import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.core.io import read_image, write_linear_tiff
from tests.synthetic import night_sequence
from tests.test_hdr import bracket_files  # noqa: F401 (fixture)


@pytest.fixture
def night(tmp_path):
    d = tmp_path / "night"
    d.mkdir()
    frames, _ = night_sequence(n=5, h=240, w=320, n_stars=300)
    return [str(write_linear_tiff(f, d / f"n{i}.tif")) for i, f in enumerate(frames)]


def requests(folder):
    return list(folder.rglob("request.json"))


def test_milky_way_runs_to_the_grade_without_asking(night, tmp_path, monkeypatch):
    monkeypatch.setenv("LUMORA_AI_MODE", "off")
    out = tmp_path / "mw.tif"
    res = run_tool("run_pipeline", {"recipe": "milky_way", "files": night,
                                    "output_path": str(out)})
    assert res["status"] == "done"
    assert [s["tool"] for s in res["steps"]] == ["stack_astro", "remove_background",
                                                 "process_milky_way"]
    assert all(s["decided_by"] == "rule" and "confidence" in s for s in res["steps"])
    assert read_image(out).data.shape == (240, 320, 3)
    assert res["next"] == {"tool": "prepare_edit", "input_path": str(out)}
    assert requests(tmp_path) == [] and not (tmp_path / "mw.steps").exists()
    assert len(res.get("images", [])) <= 1 and len(json.dumps(res)) < 6000


def test_same_result_as_the_steps_one_by_one(night, tmp_path):
    run_tool("run_pipeline", {"recipe": "milky_way", "files": night,
                              "output_path": str(tmp_path / "a.tif")})
    a, b, c = (str(tmp_path / f"{n}.tif") for n in ("s1", "s2", "s3"))
    run_tool("stack_astro", {"files": night, "output_path": a, "preview": None})
    run_tool("remove_background", {"input_path": a, "output_path": b, "preview": None})
    run_tool("process_milky_way", {"input_path": b, "output_path": c, "preview": None})
    np.testing.assert_array_equal(read_image(tmp_path / "a.tif").data, read_image(
        tmp_path / "s3.tif").data)


def test_unsure_step_warns_and_goes_on_or_pauses_in_review(bracket_files, tmp_path,  # noqa: F811
                                                           monkeypatch):
    args = {"recipe": "hdr", "files": bracket_files, "output_path": str(tmp_path / "h.tif")}
    res = run_tool("run_pipeline", args)  # no exposures in these files
    assert res["status"] == "done" and any("merge_hdr" in w for w in res["warnings"])
    assert len(res["images"]) == 1

    monkeypatch.setenv("LUMORA_AI_MODE", "review")
    paused = run_tool("run_pipeline", args)
    assert paused["status"] == "paused" and paused["step"] == "merge_hdr"
    assert len(requests(tmp_path)) == 1
    assert paused["request"]["task"] == "hdr_merge"
    done = run_tool("run_pipeline", {**args, "plans": {"merge_hdr": {
        "reference": 1, "mode": "fusion"}}})
    assert done["status"] == "done" and done["steps"][0]["decided_by"] == "external-agent"
    assert len(requests(tmp_path)) == 1


def test_finished_steps_are_not_repeated(night, tmp_path, monkeypatch):
    from lumora.ai.background import BACKGROUND_TASK

    monkeypatch.setenv("LUMORA_AI_MODE", "review")
    monkeypatch.setattr(type(BACKGROUND_TASK), "confidence", lambda self, req, out: 0.3)
    args = {"recipe": "milky_way", "files": night, "output_path": str(tmp_path / "m.tif")}
    paused = run_tool("run_pipeline", args)
    assert paused["step"] == "remove_background" and len(paused["steps"]) == 1
    done = run_tool("run_pipeline", {**args, "plans": {"remove_background": {
        "remove": True, "strength": 0.5}}})
    assert done["status"] == "done"
    assert [bool(s.get("reused")) for s in done["steps"]] == [True, False, False]


def test_mistakes_are_explained(night, tmp_path):
    out = str(tmp_path / "x.tif")
    for change, says in (({"files": ["nowhere.tif"]}, "nowhere.tif"),
                         ({"files": []}, "photos"),
                         ({"plans": {"merge_hdr": {}}}, "merge_hdr"),
                         ({"output_path": night[0]}, "overwrite")):
        res = run_tool("run_pipeline", {"recipe": "milky_way", "files": night,
                                        "output_path": out, **change})
        assert res["rejected"] and says in res["reason"]


def test_confidence_of_the_other_rules():
    from lumora.ai.focus import FOCUS_TASK, FocusFrame, FocusRequest
    from lumora.ai.framing import FRAMING_TASK, build_framing_request
    from lumora.ai.panorama import PANORAMA_TASK, PanoramaRequest
    from tests.test_level import seascape, tilt

    def pano(conf, dropped=()):
        req = PanoramaRequest(frames=3, kept=[0, 1, 2], dropped=list(dropped), fov_h_deg=100,
                              fov_v_deg=50, pairs=[{"a": 0, "b": 1, "confidence": 2.0},
                                                   {"a": 1, "b": 2, "confidence": conf}])
        return PANORAMA_TASK.confidence(req, PANORAMA_TASK.fallback(req))

    assert pano(2.0) >= 0.6 > pano(0.8) and pano(2.0, [3]) < 0.6
    req = build_framing_request(tilt(seascape(), 1.5))
    assert FRAMING_TASK.confidence(req, FRAMING_TASK.fallback(req)) >= 0.6
    fields = {n: (1.0 if f.annotation is float else 0) for n, f in FocusFrame.model_fields.items()
              if f.is_required()}
    good = FocusRequest(frames=[FocusFrame(**{**fields, "index": i, "coverage_pct": 50.0,
                                              "sharpness_rel": 1.0}) for i in range(2)])
    assert FOCUS_TASK.confidence(good, FOCUS_TASK.fallback(good)) >= 0.6
