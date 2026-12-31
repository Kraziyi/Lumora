"""Guide fragments (#165): data validity, lookup from the person's words, composition,
overrides, token size. No genre logic in code."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from lumora import playbooks
from lumora.agent.tools import REGISTRY, run_tool

FRAGS, PROBLEMS = playbooks.load()


def tok(obj) -> int:
    return round(len(json.dumps(obj, ensure_ascii=False)) / 3.5)


def test_builtin_library_is_valid():
    assert not PROBLEMS
    for f in FRAGS.values():
        for inc in (*f.includes, *f.composes_with):
            assert inc in FRAGS, (f.id, inc)
        for s in f.steps:
            missing = [t for t in s["tools"] if t not in REGISTRY]
            assert not missing or s.get("status") == "planned", (f.id, s["id"], missing)
        assert f.id.startswith("base/") or (f.zh and f.aliases), f.id


@pytest.mark.parametrize("fid", sorted(FRAGS))
def test_every_fragment_composes_in_order(fid):
    out = playbooks.compose(FRAGS, [fid], available=set(REGISTRY))
    assert "conflicts" not in out, out
    assert all(t in REGISTRY for s in out["steps"] for t in s["tools"])


def test_index_is_small():
    idx = run_tool("guide", {})
    assert len(idx["index"]) >= 20
    assert tok(idx) <= 1000


@pytest.mark.parametrize("query,want", [
    ("人像特写", "portrait/close-up"), ("close-up portrait", "portrait/close-up"),
    ("流星雨合成", "astro/meteor-shower"), ("把银河堆栈一下", "astro/milky-way"),
    ("海景慢门", "landscape/seascape"), ("环境人像", "portrait/environmental"),
    ("白沙沙尘暴", "landscape/whiteout"), ("salt flat in a dust storm", "landscape/whiteout"),
    ("star trails over a lighthouse", "astro/star-trails"),
])
def test_lookup_from_the_persons_words(query, want):
    assert run_tool("guide", {"query": query})["ids"][0] == want


@pytest.mark.parametrize("word", ["portrait", "Portrait", "人像", "人物", "landscape", "风光",
                                  "bird", "鸟", "astro", "星空", "星野"])
def test_bare_genre_words_find_a_fragment(word):
    """genre_hint is often a single word; it must reach some fragment (bug found on real
    portraits: "portrait" / "人像" found nothing, so grading got no hints)."""
    assert run_tool("guide", {"query": word})["ids"], word


def test_specific_words_still_beat_the_genre_word():
    assert run_tool("guide", {"query": "人像特写"})["ids"][0] == "portrait/close-up"
    assert run_tool("guide", {"query": "environmental portrait"})["ids"][0] == \
        "portrait/environmental"


def test_lookup_without_match_says_where_to_look():
    out = run_tool("guide", {"query": "xyzzy"})
    assert out["ids"] == [] and out["candidates"] == [] and "tasks" not in out
    assert "list_tools" in out["next"] and "Black and white" in out["next"]


# what an outside AI asked in Dec 2026; 18 of 30 such questions found nothing
@pytest.mark.parametrize("query,job", [
    ("毛孔 皮肤", "skin"), ("去痘 去痣", "blemishes"), ("去掉路人 杂物", "remove_things"),
    ("去水印 路灯", "remove_things"), ("焦点堆栈", "focus_stack"), ("黑白", "black_white"),
    ("电影感 青橙", "colour_look"), ("加 logo 签名", "logo"), ("水平 裁剪", "crop_level"),
    ("去紫边", "fringing"), ("降噪 高感光", "noise"), ("pores skin retouch", "skin"),
    ("remove tourists", "remove_things"), ("Black and White", "black_white"),
    ("watermark logo", "logo"), ("雾里有色斑", "even_backdrop"),
    ("把雪地上的脚印去掉", "clean_ground"),
])
def test_a_job_is_found_by_name(query, job):
    out = run_tool("guide", {"query": query})
    assert job in [t["id"] for t in out["tasks"]][:2]


def test_words_inside_other_words_are_no_job():
    assert "tasks" not in run_tool("guide", {"query": "molecule"})  # no mole
    assert "tasks" not in run_tool("guide", {"query": "Provence"})


def test_spaces_between_chinese_words_do_not_matter():
    assert run_tool("guide", {"query": "逆光 人像"})["ids"][0] == "portrait/backlit"


def test_jobs_name_tools_and_fields_that_exist():
    from lumora import playbooks
    from lumora.agent.tools import REGISTRY
    from lumora.ai.plan import ALLOWED_GLOBAL
    from lumora.core.params import EditParams

    jobs = playbooks.tasks()
    assert len({t["id"] for t in jobs}) == len(jobs)
    plan_only = {"local", "heal"}  # keys of the plan itself
    for t in jobs:
        assert set(t) == {"id", "title", "zh", "aliases", "tools", "fields", "how"}
        assert set(t["tools"]) <= set(REGISTRY), t["id"]
        for path in t["fields"]:
            section, _, name = path.partition(".")
            assert section in plan_only or section in ALLOWED_GLOBAL, path
            node = EditParams.model_fields[section].annotation
            if name:
                assert name in node.model_fields, path
                assert (ALLOWED_GLOBAL[section] or {name}) >= {name}, path


def test_milky_way_and_meteors_compose_without_duplicates():
    out = run_tool("guide", {"ids": ["astro/milky-way", "astro/meteor-shower"]})
    ids = [s["id"] for s in out["steps"]]
    assert ids.count("stack_sky") == 1 and ids.count("grade") == 1
    assert ids.index("stack_sky") < ids.index("composite") < ids.index("grade")
    assert ids.index("milky_way") < ids.index("grade")
    assert tok(out) <= 1200


def test_planned_tools_are_not_offered():
    have = set(REGISTRY) - {"cull_scan"}
    out = playbooks.compose(FRAGS, ["bird/in-flight"], available=have)
    assert all("cull_scan" not in s["tools"] for s in out["steps"])
    assert any(p.startswith("pick") for p in out["planned"])
    assert out["grading"] and out["pitfalls"]


@pytest.mark.parametrize("fid", ["bird/in-flight", "bird/perched"])
def test_every_step_for_birds_exists(fid):
    out = run_tool("guide", {"ids": [fid]})
    assert not out.get("planned")
    assert {"pick", "masks"} <= {s["id"] for s in out["steps"]}


def test_group_photo_starts_with_the_frame_where_everyone_looks_good():
    out = run_tool("guide", {"ids": ["portrait/group"]})
    assert any("cull_group" in s["tools"] for s in out["steps"]) and not out.get("planned")


@pytest.mark.parametrize("words", ["帮我从这些照片里选片", "cull this shoot"])
def test_culling_has_its_own_guide(words):
    ids = run_tool("guide", {"query": words})["ids"]
    assert ids[0] == "workflow/cull"
    tools = {t for s in run_tool("guide", {"ids": ids})["steps"] for t in s["tools"]}
    assert {"cull_scan", "prepare_cull_group", "cull_group", "cull_picks"} <= tools


def test_close_up_offers_blemish_healing():
    out = run_tool("guide", {"ids": ["portrait/close-up"]})
    tools = {t for s in out["steps"] for t in s["tools"]}
    assert {"detect_blemishes", "edit_face_closeups"} <= tools


def test_unknown_id_is_an_error():
    with pytest.raises(ValueError, match="unknown guide fragment"):
        run_tool("guide", {"ids": ["astro/nope"]})


def test_after_conflict_is_reported():
    frags = {"x": playbooks.Fragment.parse({"id": "x", "title": "X", "steps": [
        {"id": "a", "need": "must", "stage": 90, "tools": ["prepare_edit"]},
        {"id": "b", "need": "must", "stage": 10, "tools": ["merge_hdr"], "after": ["a"]}]})}
    assert playbooks.compose(frags, ["x"])["conflicts"] == ["b must come after a"]


def test_folder_override_replaces_and_bad_file_is_reported(tmp_path):
    d = tmp_path / ".lumora" / "playbooks"
    d.mkdir(parents=True)
    (d / "mine.toml").write_text('id = "portrait/close-up"\ntitle = "Mine"\nzh = "我的"\n'
                                 'aliases = ["特写"]\ngrading = "my own look"\n',
                                 encoding="utf-8")
    (d / "broken.toml").write_text('id = "x"\nnot toml [', encoding="utf-8")
    out = run_tool("guide", {"ids": ["portrait/close-up"], "folder": str(tmp_path)})
    assert out["grading"] == ["portrait/close-up: my own look"]
    assert len(out["problems"]) == 1 and "broken.toml" in out["problems"][0]


def test_unknown_fragment_key_is_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        playbooks.Fragment.parse({"id": "x", "title": "X", "applies_when": {}})


def test_no_genre_logic_in_code():
    """Adding a sub-genre is adding a TOML file: genre names never appear in the code."""
    code = "\n".join(p.read_text(encoding="utf-8")
                     for p in Path(playbooks.__file__).parent.glob("*.py"))
    code = re.sub(r'""".*?"""', "", code, flags=re.S)  # docstrings may give examples
    for word in ("portrait", "astro", "landscape", "bird", "meteor", "milky", "人像"):
        assert word not in code.lower(), word


def test_index_says_what_each_tool_does():
    from lumora.agent.disclosure import index

    rows = {r["name"]: r["summary"] for r in index()}
    assert rows["prepare_hdr"] == "-> merge_hdr"
    assert rows["merge_hdr"].startswith("Merge a bracketed")
    assert not any(s.startswith("Inspect the image") for s in rows.values())
