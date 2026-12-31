"""Tool registry contract: every capability is one JSON-in/JSON-out tool with a category and
a declared AI decision point, callable the same way from Python, the CLI and MCP."""

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from lumora.agent.tools import CATEGORIES, REGISTRY, catalog, run_tool
from lumora.cli import app

runner = CliRunner()


def test_every_tool_declares_category_and_decision():
    from lumora.ai.task import list_tasks

    tasks = set(list_tasks())
    for t in REGISTRY.values():
        assert t.category in CATEGORIES, t.name
        assert t.description.strip(), t.name
        if t.decision is not None:
            assert t.decision.what.strip(), t.name
            assert t.decision.task is None or t.decision.task in tasks, t.name


def test_catalog_is_json_and_filterable():
    full = catalog()
    json.dumps(full)
    assert {c["name"] for c in full} == set(REGISTRY)
    single = catalog(category="single")
    assert single and all(c["category"] == "single" for c in single)
    entry = next(c for c in full if c["name"] == "prepare_edit")
    assert entry["ai_decision"]["task"] == "edit"
    assert "properties" in entry["input_schema"]


def test_run_tool_reports_unknown_and_invalid():
    with pytest.raises(KeyError, match="unknown tool"):
        run_tool("nope", {})
    with pytest.raises(ValueError, match="render_image"):
        run_tool("render_image", {"input_path": 3})


def test_tools_doc_lists_every_tool():
    doc = (Path(__file__).parents[1] / "docs" / "tools.md").read_text(encoding="utf-8")
    missing = [n for n in REGISTRY if f"`{n}`" not in doc]
    assert not missing, f"docs/tools.md is missing {missing}"


def test_cli_tool_list_and_schema():
    res = runner.invoke(app, ["tool", "list", "--json"])
    assert res.exit_code == 0, res.output
    assert {c["name"] for c in json.loads(res.output)} == set(REGISTRY)
    res = runner.invoke(app, ["tool", "list"])
    assert res.exit_code == 0 and "render_image" in res.output
    res = runner.invoke(app, ["tool", "schema", "render_image"])
    assert res.exit_code == 0 and "input_path" in json.loads(res.output)["input_schema"][
        "properties"]


def test_cli_tool_run_inline_and_file(tmp_path, scene):
    from lumora.core.io import read_image, write_tiff16

    res = runner.invoke(app, ["tool", "run", "list_film_stocks", "{}"])
    assert res.exit_code == 0 and "warm-negative" in json.loads(res.output)
    src = write_tiff16(scene, tmp_path / "in.tif")
    args = tmp_path / "args.json"
    args.write_text(json.dumps({"input_path": str(src), "output_path": str(tmp_path / "o.jpg"),
                                "params": {"tone": {"exposure_ev": 1}}}))
    res = runner.invoke(app, ["tool", "run", "render_image", f"@{args}"])
    assert res.exit_code == 0, res.output
    assert read_image(tmp_path / "o.jpg").data.mean() > read_image(src).data.mean()


def test_cli_tool_run_errors_are_readable():
    res = runner.invoke(app, ["tool", "run", "nope", "{}"])
    assert res.exit_code != 0 and "unknown tool" in res.output
    res = runner.invoke(app, ["tool", "run", "render_image", "{not json"])
    assert res.exit_code != 0 and "JSON" in res.output


def test_linear_tiff_roundtrip_keeps_hdr_headroom(tmp_path, scene):
    from lumora.core.io import read_image, write_linear_tiff

    data = scene * 4.0  # values well above 1
    p = write_linear_tiff(data, tmp_path / "merged.tif")
    back = read_image(p).data
    assert back.dtype == np.float32 and back.max() > 1.0
    np.testing.assert_array_equal(back, data.astype(np.float32))


def test_write_output_picks_format_by_suffix(tmp_path, scene):
    from lumora.core.io import read_image, write_output

    lin = write_output(scene * 3, tmp_path / "a.tif")
    assert read_image(lin).data.max() > 1.0
    disp = write_output(scene * 3, tmp_path / "a16.tif", linear=False)
    assert read_image(disp).data.max() <= 1.0 + 1e-6
    jpg = write_output(scene, tmp_path / "a.jpg")
    assert jpg.suffix == ".jpg" and read_image(jpg).data.shape == scene.shape


# --- argument errors: one line an agent can act on ---------------------------------------

def test_unknown_and_missing_arguments_are_named():
    with pytest.raises(ValueError) as e:
        run_tool("render_image", {"image_path": "x.dng", "output_path": "o.jpg", "params": {}})
    msg = str(e.value)
    assert "\n" not in msg
    assert "unknown argument 'image_path'" in msg and "did you mean 'input_path'" in msg
    assert "missing argument 'input_path'" in msg


def test_unknown_nested_parameter_is_rejected():
    with pytest.raises(ValueError, match=r"params\.tone\.exposur.*exposure_ev"):
        run_tool("render_image", {"input_path": "x.dng", "output_path": "o.jpg",
                                  "params": {"tone": {"exposur": 1}}})


def test_out_of_range_value_names_the_field():
    with pytest.raises(ValueError) as e:
        run_tool("render_image", {"input_path": "x.dng", "output_path": "o.jpg",
                                  "params": {"tone": {"exposure_ev": 9}}})
    assert "params.tone.exposure_ev" in str(e.value) and "\n" not in str(e.value)


def test_every_registered_tool_rejects_unknown_arguments():
    for t in REGISTRY.values():
        with pytest.raises(ValueError, match="unknown argument 'zz_not_a_field'"):
            t({"zz_not_a_field": 1})


def test_list_tools_index_and_lookup():
    """Lazy tool loading (#163): no arguments -> short index of every tool; names or a
    category -> the full registry info; unknown names suggest the closest tool."""
    from lumora.agent.disclosure import SUMMARY_WORDS

    idx = run_tool("list_tools", {})
    assert [e["name"] for e in idx] == list(REGISTRY)
    for e in idx:
        assert set(e) == {"name", "category", "summary"} and e["summary"], e
        assert len(e["summary"].removesuffix(" …").split()) <= SUMMARY_WORDS, e
    got = run_tool("list_tools", {"names": ["detect_meteors", "merge_hdr"]})
    assert got == [REGISTRY["detect_meteors"].info(), REGISTRY["merge_hdr"].info()]
    assert {e["category"] for e in run_tool("list_tools", {"category": "astro"})} == {"astro"}
    with pytest.raises(ValueError, match="did you mean 'detect_meteors'"):
        run_tool("list_tools", {"names": ["detect_meteor"]})


def test_mcp_lists_core_tools_with_index(monkeypatch):
    pytest.importorskip("mcp")
    from lumora.agent.disclosure import CORE
    from lumora.agent.mcp_server import tool_list

    assert CORE <= set(REGISTRY)
    monkeypatch.delenv("LUMORA_MCP_TOOLS", raising=False)
    listed = {t.name: t for t in tool_list()}
    assert set(listed) == CORE
    lines = listed["list_tools"].description.splitlines()
    for n in set(REGISTRY) - CORE:  # submit_x shares the line of prepare_x
        assert any(ln.startswith(f"{n}: ") or ln.endswith(f"-> {n}") for ln in lines), n
    monkeypatch.setenv("LUMORA_MCP_TOOLS", "all")
    assert {t.name for t in tool_list()} == set(REGISTRY)


def test_every_tool_module_is_loaded():
    """`lumora.agent.tools` must import each tools_* module: a forgotten one would drop its
    tools without any error."""
    from lumora import agent
    from lumora.agent import tools

    files = {p.stem for p in Path(agent.__file__).parent.glob("tools_*.py")}
    assert files == {n for n in vars(tools) if n.startswith("tools_")}
    assert {t.fn.__module__.rsplit(".", 1)[1] for t in REGISTRY.values()} == \
        files - {"tools_common"}


def test_the_table_of_tools_is_the_registry():
    """python -m lumora.agent.tool_table writes it; edit the tool's code, not the table."""
    from lumora.agent.tool_table import update

    doc = (Path(__file__).parents[1] / "docs" / "tools.md").read_text(encoding="utf-8")
    assert update(doc) == doc


def test_every_argument_says_what_it_is():
    bare = [f"{t.name}.{k}" for t in REGISTRY.values()
            for k, p in t.input_schema().get("properties", {}).items()
            if not p.get("description")]
    assert bare == []
