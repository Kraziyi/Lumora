"""AI mode and rule confidence (issue #74): deterministic steps run on their rules and say
how sure they are; low confidence never blocks, it warns (and in review mode names the
prepare_* call); mode "off" never asks a model."""

from __future__ import annotations

import pytest

from lumora.agent.tools import run_tool
from lumora.ai.config import ai_mode, load_config
from lumora.ai.providers import build_chain
from tests.test_ai_config import photo, user_config  # noqa: F401 (fixtures)
from tests.test_hdr import T, bracket_files  # noqa: F401 (fixture)


def test_mode_defaults_to_auto_and_follows_config_and_env(user_config, monkeypatch):  # noqa: F811
    assert ai_mode() == "auto"
    user_config.write_text('[ai]\nmode = "review"\n')
    assert ai_mode() == "review"
    monkeypatch.setenv("LUMORA_AI_MODE", "off")
    assert ai_mode() == "off"
    monkeypatch.setenv("LUMORA_AI_MODE", "sometimes")
    with pytest.raises(ValueError):
        load_config()


def test_mode_off_never_asks_a_model(user_config, photo, monkeypatch):  # noqa: F811
    from lumora.ai.session import EditSession

    user_config.write_text('[ai]\nchain = ["busy:x"]\nmode = "off"\n')
    assert build_chain() == [] and build_chain("claude") == []
    res = EditSession.open(photo).run("warmer", previews=False)
    assert [a["provider"] for a in res["attempts"]] == ["rule"]


def test_known_exposures_give_a_confident_rule_merge(bracket_files, tmp_path):  # noqa: F811
    res = run_tool("merge_hdr", {"files": bracket_files, "output_path": str(tmp_path / "a.tif"),
                                 "exposures": T, "align": False, "preview": None})
    assert res["decided_by"] == "rule" and res["confidence"] >= 0.6
    assert not res.get("warnings") and "review" not in res


def test_unknown_exposures_continue_with_a_warning(bracket_files, tmp_path,  # noqa: F811
                                                   user_config, monkeypatch):  # noqa: F811
    args = {"files": bracket_files, "output_path": str(tmp_path / "b.tif"), "align": False,
            "preview": None}
    res = run_tool("merge_hdr", args)
    assert res["decided_by"] == "rule" and res["confidence"] < 0.6
    assert (tmp_path / "b.tif").is_file()  # nothing blocks
    assert any("hdr_merge" in w and "low confidence" in w for w in res["warnings"])
    assert "review" not in res
    monkeypatch.setenv("LUMORA_AI_MODE", "review")
    rev = run_tool("merge_hdr", args)
    assert rev["review"]["tool"] == "prepare_hdr" and rev["review"]["task"] == "hdr_merge"


def test_a_given_plan_has_no_rule_confidence(bracket_files, tmp_path):  # noqa: F811
    res = run_tool("merge_hdr", {"files": bracket_files, "output_path": str(tmp_path / "c.tif"),
                                 "plan": {"reference": 1, "mode": "fusion"}, "align": False,
                                 "preview": None})
    assert res["decided_by"] != "rule" and "confidence" not in res


def test_astro_confidence_drops_with_many_rejected_or_uneven_frames():
    from lumora.ai.astro import ASTRO_TASK, AstroFrame, AstroPlan, AstroRequest

    frames = [AstroFrame(index=i, stars=100, fwhm_px=2.5, elongation=1.05, background=0.02,
                         noise=0.002) for i in range(8)]
    req = AstroRequest(frames=frames, sky_pct=70)
    assert ASTRO_TASK.confidence(req, AstroPlan(exclude=[3])) >= 0.6
    assert ASTRO_TASK.confidence(req, AstroPlan(exclude=[0, 1, 2, 3])) < 0.6
    frames[5] = frames[5].model_copy(update={"fwhm_px": 4.5})
    assert ASTRO_TASK.confidence(AstroRequest(frames=frames, sky_pct=70), AstroPlan()) < 0.6
