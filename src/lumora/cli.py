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
def hdr(files: list[Path], out: Path = Path("hdr.tif")) -> None:
    """Fuse a bracketed set into one 16-bit TIFF."""
    from lumora.core.io import write_tiff16
    from lumora.core.raw import load
    from lumora.multi.hdr import fuse

    write_tiff16(fuse([load(f).data for f in files]), out)
    typer.echo(out)


@app.command()
def focus(files: list[Path], out: Path = Path("focus.tif")) -> None:
    """Focus-stack a set of frames."""
    from lumora.core.io import write_tiff16
    from lumora.core.raw import load
    from lumora.multi.focus import stack_laplacian

    write_tiff16(stack_laplacian([load(f).data for f in files]), out)
    typer.echo(out)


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


@app.command()
def grade(
    image: Path,
    out: Path = Path("graded.jpg"),
    provider: Annotated[str | None, typer.Option(
        help="Model chain, e.g. 'claude' or 'openai-compat:qwen2.5vl@http://localhost:11434/v1'"
             ". Defaults to $LUMORA_GRADER, then the rule-based grade.")] = None,
    prompt: Annotated[list[str] | None, typer.Option(
        help="Request applied after the auto grade; repeat for several turns")] = None,
    params: Annotated[Path | None, typer.Option(help="Start from this EditParams JSON")] = None,
    no_auto: Annotated[bool, typer.Option(help="Skip the automatic base grade")] = False,
    strength: Annotated[float, typer.Option(help="0 keeps the input, 1 applies fully")] = 1.0,
    rounds: Annotated[int, typer.Option(help="Self-check rounds per step")] = 0,
    local_only: Annotated[bool, typer.Option(
        help="Never send the preview off this machine")] = False,
    save_params: Annotated[Path | None, typer.Option(
        help="Write the resulting EditParams JSON here")] = None,
    max_side: int | None = None,
) -> None:
    """Let a model analyse IMAGE and grade it, optionally following PROMPTs.

    Falls back to the rule-based default grade when no model is configured or all fail.
    Prints what each step did (provider, scene, intent, warnings) as JSON.
    """
    from lumora.ai import Grader, GradingSession
    from lumora.core.params import EditParams
    from lumora.core.raw import load
    from lumora.single.pipeline import render_file

    frame = load(image, half_size=True)
    start = (EditParams.model_validate_json(params.read_text(encoding="utf-8"))
             if params else None)
    session = GradingSession(frame.data, Grader(provider, allow_remote=not local_only),
                             params=start, meta=frame.exif)
    if not no_auto:
        session.auto(strength=strength, rounds=rounds)
    for p in prompt or []:
        session.ask(p, strength=strength, rounds=rounds)
    if save_params:
        save_params.write_text(session.params.model_dump_json(indent=2), encoding="utf-8")
    report = [r.summary() for r in session.results]
    typer.echo(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    typer.echo(render_file(image, session.params, out, max_side=max_side))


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
