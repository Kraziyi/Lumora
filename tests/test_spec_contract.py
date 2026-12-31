"""Compact external requests keep the full validation contract available on demand."""

import json

from lumora.agent.tools import REGISTRY
from lumora.ai import external
from lumora.ai.task import get_task
from tests.test_ai_external import photo  # noqa: F401


def test_all_prepare_tools_opt_in():
    """Every one with an AI task; prepare_script has none, so it has no instructions to send."""
    for name, tool in REGISTRY.items():
        if name.startswith("prepare_") and name != "prepare_script":
            assert tool.input_model.model_fields["include_spec"].default is False, name


def test_spec_files(photo):  # noqa: F811
    task = get_task("edit")
    spec = external.task_spec("edit")
    d = REGISTRY["prepare_edit"]({"input_path": str(photo), "include_spec": True})
    from pathlib import Path

    folder = Path(d["request"])
    assert d["schema"] == task.schema()
    assert (folder / "message.md").read_text(encoding="utf8").startswith(
        f"Spec: {spec['spec_id']} (unchanged unless this id changes)\n")
    assert len(json.dumps(spec["schema"], separators=(",", ":"))) <= len(
        json.dumps(task.schema(), indent=2)) / 2
    assert spec["schema"] == json.loads((folder / "schema.json").read_text(encoding="utf8"))
    assert spec["spec_id"] == d["spec_id"]


def test_annotations_never_strip_property_names():
    schema = {"properties": {"title": {"type": "string", "title": "Title"},
                             "description": {"enum": ["yes", "no"], "description": "Repeated"}}}
    assert external.compact_schema(schema, "Repeated") == {
        "properties": {"title": {"type": "string"}, "description": {"enum": ["yes", "no"]}}}


def test_cli_full_and_compact(photo):  # noqa: F811
    from typer.testing import CliRunner

    from lumora.cli import app

    runner = CliRunner()
    for flags in ([], ["--full"]):
        result = runner.invoke(app, ["ai", "prepare", str(photo), *flags])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert ("schema" in data) == bool(flags)
        assert ("instructions" in data) == bool(flags)
        assert data["spec_id"] == external.task_spec("edit")["spec_id"]
