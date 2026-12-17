"""The guide reaches every client (#167): grading requests carry the chosen fragments'
hints, MCP serves a start prompt and fragment resources, and a Claude Skill is generated
from the same files."""

from __future__ import annotations

import json

import pytest

from lumora import playbooks
from lumora.agent.tools import REGISTRY, run_tool

FRAGS, _ = playbooks.load()


@pytest.fixture
def photo(tmp_path, scene):
    from lumora.core.io import write_tiff16

    (tmp_path / "shoot").mkdir()
    return write_tiff16(scene, tmp_path / "shoot" / "p.tif")


def message(res: dict) -> str:
    from pathlib import Path

    return (Path(res["request"]) / "message.md").read_text(encoding="utf-8")


def hint(fid: str) -> str:
    return FRAGS[fid].grading[:40]


def test_prepare_edit_carries_the_chosen_guide_and_remembers_it(photo):
    from lumora.ai.session import EditSession

    first = message(run_tool("prepare_edit", {"input_path": str(photo),
                                              "guide": ["portrait/close-up"]}))
    assert hint("portrait/close-up") in first
    assert hint("astro/meteor-shower") not in first
    assert EditSession.open(photo).state.guide == ["portrait/close-up"]
    again = message(run_tool("prepare_edit", {"input_path": str(photo), "prompt": "warmer"}))
    assert hint("portrait/close-up") in again  # later turns reuse the choice


def test_genre_hint_maps_to_fragments(photo):
    text = message(run_tool("prepare_edit", {"input_path": str(photo), "genre_hint": "流星雨"}))
    assert hint("astro/meteor-shower") in text


def test_bare_genre_hint_gets_portrait_hints(photo):
    text = message(run_tool("prepare_edit", {"input_path": str(photo), "genre_hint": "portrait"}))
    assert hint("portrait/general") in text


def test_no_guide_no_guide_section(photo):
    assert "Guide for this kind of shot" not in message(
        run_tool("prepare_edit", {"input_path": str(photo)}))


def test_unknown_guide_id_is_refused_and_not_saved(photo):
    from lumora.ai.session import EditSession

    with pytest.raises(ValueError, match="unknown guide fragment"):
        run_tool("prepare_edit", {"input_path": str(photo), "guide": ["astro/nope"]})
    assert EditSession.open(photo).state.guide == []


@pytest.mark.parametrize("fid", sorted(f for f in FRAGS if not f.startswith("base/")))
def test_guidance_stays_small(fid):
    lines = playbooks.grading_hints(playbooks.compose(FRAGS, [fid]))
    assert lines and sum(map(len, lines)) <= playbooks.GUIDANCE_CHARS


def test_auto_edit_takes_a_guide(photo):
    from lumora.ai.session import EditSession

    run_tool("auto_edit", {"input_path": str(photo), "provider": "rule",
                           "guide": ["landscape/snow"]})
    s = EditSession.open(photo)
    assert s.state.guide == ["landscape/snow"]
    assert any(hint("landscape/snow") in g for g in s._guidance(None))


def test_mcp_start_prompt_and_resources():
    pytest.importorskip("mcp")
    from lumora.agent import mcp_server as m

    assert [p.name for p in m.prompt_list()] == ["lumora_start"]
    assert "guide {}" in m.prompt_text("lumora_start").replace("`", "")
    uris = [str(r.uri) for r in m.resource_list()]
    assert len(uris) == len(FRAGS)
    text = m.resource_text("lumora://guide/astro/meteor-shower")
    assert "`detect_meteors`" in text and "流星雨合成" in text
    with pytest.raises(ValueError):
        m.resource_text("lumora://guide/astro/nope")


def test_skill_export(tmp_path):
    from typer.testing import CliRunner

    from lumora.cli import app

    res = CliRunner().invoke(app, ["skill", "export", str(tmp_path / "a")])
    assert res.exit_code == 0, res.output
    playbooks.export_skill(tmp_path / "b", set(REGISTRY))
    skill = (tmp_path / "a" / "SKILL.md").read_text(encoding="utf-8")
    assert skill.startswith("---\nname: lumora\ndescription: ")
    for f in FRAGS.values():
        name = f.id.replace("/", "-") + ".md"
        a = (tmp_path / "a" / "guide" / name).read_text(encoding="utf-8")
        assert a == (tmp_path / "b" / "guide" / name).read_text(encoding="utf-8")  # stable
        assert f.id.startswith("base/") or f"(guide/{name})" in skill
    assert round(len(skill) / 3.5) <= 1200  # loaded whenever the skill triggers
    assert "skin_retouch" not in (tmp_path / "a" / "guide" / "portrait-close-up.md").read_text(
        encoding="utf-8").split("## Planned")[0]


def test_guide_ids_answer_points_to_prepare_edit():
    out = run_tool("guide", {"ids": ["bird/perched"]})
    assert "prepare_edit" in out["next"]
    json.dumps(out)
