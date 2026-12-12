"""Command line entry point: `lumora --help`."""

from __future__ import annotations

import json
from pathlib import Path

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
def mcp() -> None:
    """Serve Lumora tools over MCP for external agents."""
    from lumora.agent.mcp_server import serve

    serve()


if __name__ == "__main__":
    app()
