"""Command line entry point: `lumora --help`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="Lumora: AI landscape / astro / timelapse post-processing", no_args_is_help=True
)


@app.command()
def doctor() -> None:
    """Show hardware acceleration and external tool availability."""
    from lumora.accel.device import describe
    from lumora.engines.base import status

    typer.echo(json.dumps({"device": describe(), "tools": status()}, indent=2))


@app.command()
def cull(folder: Path, write_xmp: bool = False) -> None:
    """Score every image in FOLDER and print a ranking (optionally write XMP ratings)."""
    from lumora.core.raw import load
    from lumora.cull.scoring import tech_score
    from lumora.cull.xmp import write_rating

    files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
    rows = []
    for p in files:
        try:
            s = tech_score(load(p, half_size=True))
        except Exception as e:  # noqa: BLE001
            typer.echo(f"skip {p.name}: {e}", err=True)
            continue
        rows.append((s.overall(), p))
    rows.sort(reverse=True)
    for score, p in rows:
        typer.echo(f"{score:.3f}  {p.name}")
        if write_xmp:
            write_rating(p, rating=max(1, round(score * 5)))


@app.command()
def hdr(files: list[Path], out: Path = Path("hdr.tif"),
        plan: Annotated[Path | None, typer.Option(help="JSON plan (else the rule plan)")] = None,
        provider: Annotated[str | None, typer.Option(help="Let a built-in AI decide")] = None,
        linear: bool = True) -> None:
    """Merge a bracketed set (see `lumora tool schema merge_hdr`)."""
    from lumora.agent.tools import run_tool

    res = run_tool("merge_hdr", {
        "files": [str(f) for f in files], "output_path": str(out), "provider": provider,
        "plan": json.loads(plan.read_text(encoding="utf-8")) if plan else None,
        "decided_by": "cli", "linear": linear})
    _echo_json(res)
    if res.get("rejected"):
        raise typer.Exit(1)


@app.command()
def focus(files: list[Path], out: Path = Path("focus.tif"),
          plan: Annotated[Path | None, typer.Option(help="JSON plan (else the rule plan)")] = None,
          provider: Annotated[str | None, typer.Option(help="Let a built-in AI decide")] = None,
          linear: bool = True) -> None:
    """Focus-stack a set of frames (see `lumora tool schema stack_focus`)."""
    from lumora.agent.tools import run_tool

    res = run_tool("stack_focus", {
        "files": [str(f) for f in files], "output_path": str(out), "provider": provider,
        "plan": json.loads(plan.read_text(encoding="utf-8")) if plan else None,
        "decided_by": "cli", "linear": linear})
    _echo_json(res)
    if res.get("rejected"):
        raise typer.Exit(1)


@app.command()
def edit(image: Path, params: Path, out: Path = Path("edit.tif"),
         max_side: int | None = None, auto: bool = False) -> None:
    """Render the EditParams JSON file PARAMS onto IMAGE.

    OUT: .tif writes 16-bit, .jpg/.png an 8-bit preview. MAX_SIDE downscales first.
    AUTO fills exposure/highlights/shadows per image where PARAMS leaves them at 0.
    """
    from lumora.core.params import EditParams
    from lumora.single.pipeline import render_file

    p = EditParams.model_validate_json(params.read_text(encoding="utf-8"))
    typer.echo(render_file(image, p, out, max_side=max_side, auto=auto))


ai_app = typer.Typer(help="Let an AI edit photos: prepare a task, the AI decides, submit.",
                     no_args_is_help=True)
app.add_typer(ai_app, name="ai")


def _echo_json(obj) -> None:
    typer.echo(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


@ai_app.command("tasks")
def ai_tasks() -> None:
    """List the decisions Lumora asks an AI to make."""
    from lumora.ai.task import list_tasks

    typer.echo("\n".join(list_tasks()))


@ai_app.command("spec")
def ai_spec(task: str) -> None:
    """Print a task's instructions and answer schema."""
    from lumora.ai.task import get_task

    t = get_task(task)
    _echo_json({"task": t.name, "instructions": t.system(), "schema": t.schema()})


@ai_app.command("prepare")
def ai_prepare(
    image: Path,
    prompt: Annotated[str | None, typer.Option(help="The photographer's request")] = None,
    genre: Annotated[str | None, typer.Option(help="Genre hint, e.g. milky_way")] = None,
) -> None:
    """Prepare a grading request for an AI: preview image, instructions, schema.

    Without a prompt on a fresh photo this asks for a base grade; otherwise it asks to change
    the current edit. Read instructions.md and message.md, look at image_0.jpg, write a JSON
    plan, then run `lumora ai submit`.
    """
    from lumora.ai import external
    from lumora.ai.edit import prepare_edit

    d = external.describe(prepare_edit(image, prompt, genre))
    d.pop("instructions"), d.pop("schema")
    _echo_json({**d, "instructions_file": str(Path(d["request"]) / "instructions.md"),
                "schema_file": str(Path(d["request"]) / "schema.json")})


@ai_app.command("submit")
def ai_submit(
    request: Path,
    answer: Annotated[Path, typer.Argument(help="JSON answer file, or - for stdin")],
    out: Annotated[Path | None, typer.Option(help="Render the result here")] = None,
    by: Annotated[str, typer.Option(help="Who decided, recorded in the history")] = "external",
    strength: float = 1.0,
    max_side: Annotated[int | None, typer.Option(
        help="Render --out at most this many pixels on the long side (fast check, e.g. 1024)")]
    = None,
) -> None:
    """Validate an AI's answer, record it in the edit history and render it."""
    import sys

    from lumora.ai.edit import submit_edit
    from lumora.ai.task import TaskError

    text = sys.stdin.read() if str(answer) == "-" else answer.read_text(encoding="utf-8")
    try:
        _echo_json(submit_edit(request, text, by, out, strength, max_side))
    except TaskError as e:
        typer.echo(f"answer rejected: {e}", err=True)
        raise typer.Exit(1) from e


@ai_app.command("auto")
def ai_auto(
    image: Path,
    prompt: Annotated[str | None, typer.Option(help="The photographer's request")] = None,
    provider: Annotated[str | None, typer.Option(
        help="Built-in model chain, e.g. 'claude' or 'openai-compat:qwen2.5vl@"
             "http://localhost:11434/v1'. Defaults to $LUMORA_GRADER; rules as fallback.")] = None,
    out: Annotated[Path | None, typer.Option(help="Render the result here")] = None,
    local_only: Annotated[bool, typer.Option(help="Never send the preview off this machine")]
    = False,
    strength: float = 1.0,
) -> None:
    """Headless: let a built-in model provider decide (rule-based grade as fallback)."""
    from lumora.ai.edit import edit_with_providers

    _echo_json(edit_with_providers(image, prompt, provider, out, strength,
                                   allow_remote=not local_only))


@ai_app.command("history")
def ai_history(image: Path) -> None:
    """Show who decided each edit step of IMAGE, and why."""
    from lumora.ai.edit import EditHistory

    h = EditHistory.open(image)
    _echo_json([{"step": i + 1, "at": s.at, "decided_by": s.decided_by, "mode": s.mode,
                 "prompt": s.prompt, "intent": s.plan.intent if s.plan else "",
                 "warnings": s.warnings} for i, s in enumerate(h.steps)])


@ai_app.command("undo")
def ai_undo(image: Path) -> None:
    """Drop the last edit step of IMAGE."""
    from lumora.ai.edit import EditHistory, undo_edit

    undo_edit(image)
    typer.echo(f"{len(EditHistory.open(image).steps)} step(s) left")


@ai_app.command("render")
def ai_render(image: Path, out: Path, max_side: int | None = None) -> None:
    """Render the current edit of IMAGE (16-bit .tif or .jpg/.png preview)."""
    from lumora.ai.edit import render_current

    typer.echo(render_current(image, out, max_side))


tool_app = typer.Typer(help="Call any Lumora tool with JSON arguments (same tools as MCP).",
                       no_args_is_help=True)
app.add_typer(tool_app, name="tool")


@tool_app.command("list")
def tool_list(
    category: Annotated[str | None, typer.Option(help="Only this category")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Full catalogue as JSON")] = False,
) -> None:
    """List tools by category, with their AI decision points."""
    from lumora.agent.tools import CATEGORIES, catalog

    entries = catalog(category)
    if as_json:
        _echo_json(entries)
        return
    for cat, label in CATEGORIES.items():
        rows = [e for e in entries if e["category"] == cat]
        if not rows:
            continue
        typer.echo(f"[{cat}] {label}")
        for e in rows:
            first = e["description"].split(". ")[0].rstrip(".")
            typer.echo(f"  {e['name']:<22} {first}")
            if e["ai_decision"]:
                d = e["ai_decision"]
                task = f" (AI task: {d['task']})" if d["task"] else ""
                typer.echo(f"  {'':<22} AI decides: {d['what']}{task}")


@tool_app.command("schema")
def tool_schema(name: str) -> None:
    """Print one tool's description, input schema and AI decision point."""
    from lumora.agent.tools import REGISTRY

    if name not in REGISTRY:
        typer.echo(f"unknown tool {name!r}; see `lumora tool list`", err=True)
        raise typer.Exit(2)
    _echo_json(REGISTRY[name].info())


@tool_app.command("run")
def tool_run(
    name: str,
    args: Annotated[str, typer.Argument(help="JSON object, or @file.json")] = "{}",
) -> None:
    """Run a tool and print its JSON result."""
    from lumora.agent.tools import run_tool

    text = Path(args[1:]).read_text(encoding="utf-8") if args.startswith("@") else args
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        typer.echo(f"arguments are not valid JSON: {e}", err=True)
        raise typer.Exit(2) from e
    try:
        result = run_tool(name, data)
    except KeyError as e:
        typer.echo(e.args[0], err=True)
        raise typer.Exit(2) from e
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    _echo_json(result)


@app.command("grading-providers")
def grading_providers() -> None:
    """List the grading model kinds that can be used with --provider."""
    from lumora.ai.providers import available_kinds

    typer.echo("\n".join(available_kinds()))


@app.command("bake-lut")
def bake_lut(params: Path, out: Path = Path("look.cube"), size: int = 33) -> None:
    """Export the colour part of an EditParams JSON file as a .cube LUT."""
    from lumora.core.params import EditParams
    from lumora.single.pipeline import bake_look

    p = EditParams.model_validate_json(params.read_text(encoding="utf-8"))
    typer.echo(bake_look(p, out, size))


@app.command("params-schema")
def params_schema() -> None:
    """Print the JSON schema of EditParams (for writing presets by hand or by an agent)."""
    from lumora.core.params import EditParams

    typer.echo(json.dumps(EditParams.model_json_schema(), indent=2))


@app.command()
def mcp() -> None:
    """Serve Lumora tools over MCP for external agents."""
    from lumora.agent.mcp_server import serve

    serve()


if __name__ == "__main__":
    app()
