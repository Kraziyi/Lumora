"""Tool registry contract: every capability is one JSON-in/JSON-out tool with a category and
a declared AI decision point, callable the same way from Python, the CLI and MCP."""

import json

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
    assert entry["ai_decision"]["task"] == "grading"
    assert "properties" in entry["input_schema"]


def test_run_tool_reports_unknown_and_invalid():
    with pytest.raises(KeyError, match="unknown tool"):
        run_tool("nope", {})
    with pytest.raises(ValueError, match="render_image"):
        run_tool("render_image", {"input_path": 3})


def test_tools_doc_lists_every_tool():
    from pathlib import Path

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
