"""Command line entry point: `lumora --help`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="Lumora: AI landscape / astro / timelapse post-processing", no_args_is_help=True,
    pretty_exceptions_enable=False,
)


# options that describe the exported file, shared by the export commands
StripGps = Annotated[bool | None, typer.Option(
    "--strip-gps/--keep-gps", help="Leave the GPS position out, or keep it whatever the place "
    "(default: kept, except for sensitive places)")]
ColorSpaceOpt = Annotated[str, typer.Option(help="srgb, display-p3, adobe-rgb or rec2020")]
UpscaleOpt = Annotated[int, typer.Option(help="1, 2 or 4")]
SharpenOpt = Annotated[str | None, typer.Option(
    help="Output sharpening for: screen, matte or glossy")]
SharpenAmountOpt = Annotated[float, typer.Option(min=0, max=1)]
HdrOpt = Annotated[bool, typer.Option(
    "--hdr", help="JPEG with a gain map: brighter highlights on HDR screens")]


def _one_line(e: BaseException) -> str:
    if isinstance(e, FileNotFoundError):
        return f"file not found: {e.filename or e}"
    if isinstance(e, json.JSONDecodeError):
        return f"invalid JSON: {e}"
    msg = " ".join(str(e).split()) or type(e).__name__
    return msg if len(msg) <= 400 else msg[:397] + "..."


def main() -> None:
    """Console entry point: errors print one line (`error: ...`) and exit 1; set
    LUMORA_DEBUG=1 for the traceback."""
    import os
    import sys

    try:
        app()
    except KeyboardInterrupt:
        typer.echo("interrupted", err=True)
        sys.exit(130)
    except Exception as e:  # noqa: BLE001 - the one place that turns errors into messages
        if os.environ.get("LUMORA_DEBUG"):
            raise
        typer.echo(f"error: {_one_line(e)}", err=True)
        sys.exit(1)


@app.callback()
def _main(state_dir: Annotated[Path | None, typer.Option(
        "--state-dir", envvar="LUMORA_HOME",
        help="Keep edit sessions, requests and notes here instead of <photo folder>/.lumora")]
        = None) -> None:
    import os

    if state_dir is not None:
        os.environ["LUMORA_HOME"] = str(state_dir.expanduser().resolve())


@app.command()
def doctor() -> None:
    """Show hardware acceleration and external tool availability."""
    import importlib.util

    from lumora.accel.device import describe
    from lumora.accel.onnx import available_providers
    from lumora.ai.looks import LOOKS
    from lumora.ai.portrait_looks import RECIPES
    from lumora.engines.base import status
    from lumora.engines.platesolve import SOLVERS
    from lumora.masks import objects, portrait, segment
    from lumora.masks.models import DepthAnythingV2Small
    from lumora.single.film import STOCKS

    libraries = {x.kind: {"entries": len(x), "own_folder": str(x.user_dir()),
                          "problems": x.problems} for x in (STOCKS, LOOKS, RECIPES)}
    models = {"faces": portrait.yunet_path().exists(), "objects": objects.model_path().exists(),
              "cut-out": segment.ready(), "depth": DepthAnythingV2Small().ready()}
    lens_db = importlib.util.find_spec("lensfunpy") is not None
    typer.echo(json.dumps({"device": describe(), "onnx_providers": available_providers(),
                           "mask_models_downloaded": models, "lens_database": lens_db,
                           "libraries": libraries,
                           "tools": status(), "plate_solvers": {
        k: s.available() for k, s in SOLVERS.items()}}, indent=2))


@app.command()
def cull(folder: Path, write_xmp: Annotated[bool, typer.Option(
            help="Write ratings to XMP sidecars; an existing sidecar is merged into, never "
                 "replaced (develop settings, keywords and labels are kept)")] = False,
         overwrite_ratings: Annotated[bool, typer.Option(
             help="With --write-xmp: replace ratings already in the sidecars")] = False,
         provider: Annotated[str | None, typer.Option(help="Let a built-in AI choose")] = None,
         prompt: Annotated[str | None, typer.Option(help="Criteria for the AI")] = None,
         picks: Annotated[int, typer.Option(help="Give the best N kept photos 5 stars")] = 0,
         again: Annotated[bool, typer.Option(help="Decide groups again that are already "
                                                  "decided (your own choices stay)")] = False,
         plan: Annotated[bool, typer.Option(help="Also print the processing jobs as JSON")]
         = False) -> None:
    """Group FOLDER into bursts, brackets, panoramas ..., choose the best frames and print them.

    Each line: score, file, group, kept or not, rating and why. An AI chat drives the same
    steps with `lumora tool run cull_scan`, `prepare_cull_group`, `cull_group`.
    """
    from lumora.agent.tools import run_tool
    from lumora.cull.catalog import Catalog

    cat = Catalog(folder)
    cat.scan(on_skip=lambda n, e: typer.echo(f"skip {n}: {_one_line(e)}", err=True))
    ids = [g["id"] for g in cat.groups if again or any(
        p not in cat.decisions for p in g["photos"])]
    if ids:
        res = run_tool("cull_group", {"folder": str(folder), "groups": ids,
                                      "provider": provider, "prompt": prompt})
        for w in res.get("warnings", []):
            typer.echo(f"warning: {w}", err=True)
    if picks:
        run_tool("cull_picks", {"folder": str(folder), "target": picks, "provider": provider,
                                "prompt": prompt})
    cat = Catalog(folder)
    group = {n: g for g in cat.groups for n in g["photos"]}
    for n in sorted(cat.photos, key=lambda n: -cat.photos[n]["metrics"]["score"]):
        d, g = cat.decisions[n], group[n]
        typer.echo(f"{cat.photos[n]['metrics']['score']:.3f}  {n}  {g['id']}:{g['kind']}  "
                   f"{'keep' if d['keep'] else 'drop'} {d['rating']}  {d['reason']}")
    if write_xmp:
        res = cat.write_xmp(overwrite_ratings)
        for n, e in res["errors"].items():
            typer.echo(f"skip sidecar {n}: {e}", err=True)
        if res["kept_existing_rating"]:
            typer.echo(f"kept the existing rating in {len(res['kept_existing_rating'])} "
                       "sidecar(s); --overwrite-ratings replaces them", err=True)
    if plan:
        _echo_json({"jobs": cat.tasks()})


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
         max_side: int | None = None, auto: bool = False,
         quality: Annotated[int, typer.Option(min=1, max=100, help="JPEG quality")] = 95,
         strip_gps: StripGps = None,
         ) -> None:
    """Render the EditParams JSON file PARAMS onto IMAGE.

    OUT: .tif writes 16-bit, .jpg/.png 8-bit; both get an sRGB profile and IMAGE's EXIF.
    MAX_SIDE downscales first. AUTO fills exposure/highlights/shadows per image where PARAMS
    leaves them at 0.
    """
    from lumora.core.params import EditParams
    from lumora.single.pipeline import render_file

    p = EditParams.model_validate_json(params.read_text(encoding="utf-8"))
    typer.echo(render_file(image, p, out, max_side=max_side, auto=auto, quality=quality,
                           strip_gps=strip_gps))


@app.command()
def filmstrip(files: list[Path], out: Path = Path("filmstrip.jpg"),
              stock: Annotated[list[str] | None, typer.Option(
                  help="Film of all strips, or once per strip")] = None,
              rows: Annotated[int, typer.Option(min=1, help="Number of strips")] = 2,
              strength: Annotated[float, typer.Option(
                  min=0, max=1, help="Film look; 0 keeps the photos' own colour")] = 1.0,
              grain: Annotated[float, typer.Option(min=0, max=1)] = 0.0,
              fit: Annotated[str, typer.Option(help="whole | crop (to 3:2)")] = "whole",
              background: str = "light",
              signature: Annotated[Path | None, typer.Option(
                  help="PNG with transparency, set in the margin")] = None,
              long_side: int = 6000) -> None:
    """Lay finished photos out as 35 mm film strips, with the film's look and edge print
    (see `lumora tool schema make_film_strips`)."""
    from lumora.agent.tools import run_tool

    _echo_json(run_tool("make_film_strips", {
        "files": [str(f) for f in files], "output_path": str(out), "stocks": stock or ["rvp"],
        "rows": rows, "strength": strength, "grain": grain, "fit": fit,
        "background": background, "signature_path": str(signature) if signature else None,
        "long_side": long_side}))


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
    from lumora.ai.external import task_spec

    typer.echo(json.dumps(task_spec(task), ensure_ascii=False, separators=(",", ":")))


def _session(image: Path):
    from lumora.ai.session import EditSession

    return EditSession.open(image)


def _fail(e: Exception) -> None:
    typer.echo(f"error: {_one_line(e)}", err=True)
    raise typer.Exit(1) from e


FINISH_HELP = ("natural: keep the photo's own look, light finishing (default); crafted: heavy "
               "finish that rebuilds the light. Later turns keep the choice")


def _check_finish(finish: str | None) -> None:
    if finish not in (None, "natural", "crafted"):
        _fail(ValueError("--finish must be natural or crafted"))


@ai_app.command("prepare")
def ai_prepare(
    image: Path,
    prompt: Annotated[str | None, typer.Option(help="The photographer's request")] = None,
    genre: Annotated[str | None, typer.Option(help="Genre hint, e.g. milky_way")] = None,
    from_node: Annotated[str | None, typer.Option(
        "--from", help="Continue from this state instead of HEAD (makes a branch)")] = None,
    kind: Annotated[str, typer.Option(help="edit, or variants for several directions")]
    = "edit",
    n: Annotated[int, typer.Option(help="Number of variants")] = 3,
    guide: Annotated[str | None, typer.Option(
        help="Guide ids for this kind of photo, comma separated (see `lumora guide`)")] = None,
    finish: Annotated[str | None, typer.Option(help=FINISH_HELP)] = None,
    full: Annotated[bool, typer.Option("--full", help="Include the full spec")] = False,
) -> None:
    """Prepare an edit turn for an AI: previews, instructions, the edit path, answer schema.

    Without a prompt on a fresh photo this asks for a base grade; otherwise it asks to change
    the current state (HEAD). Read instructions.md and message.md, look at image_0.jpg
    (current state) and image_1.jpg (starting point), write a JSON answer, then run
    `lumora ai submit`.
    """
    from lumora.ai import external

    if kind not in ("edit", "variants"):
        _fail(ValueError("--kind must be edit or variants"))
    _check_finish(finish)
    try:
        if guide:
            _session(image).set_guide([g.strip() for g in guide.split(",") if g.strip()])
        req = _session(image).prepare(  # type: ignore[arg-type]
            prompt, kind, from_node, n, genre, finish=finish)
    except KeyError as e:
        _fail(e)
    d = external.describe(req, include_spec=full)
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
    """Validate an AI's answer, add its states to the edit tree, write previews."""
    import sys

    from lumora.ai.edit import submit_edit
    from lumora.ai.task import TaskError

    text = sys.stdin.read() if str(answer) == "-" else answer.read_text(encoding="utf-8")
    try:
        _echo_json(submit_edit(request, text, by, out, strength, max_side))
    except TaskError as e:
        typer.echo(f"error: answer rejected: {_one_line(e)}", err=True)
        raise typer.Exit(1) from e


@ai_app.command("auto")
def ai_auto(
    images: Annotated[list[Path], typer.Argument(help="One or more photos")],
    prompt: Annotated[str | None, typer.Option(help="The photographer's request")] = None,
    provider: Annotated[str | None, typer.Option(
        help="Built-in model chain, e.g. 'claude' or 'openai-compat:qwen2.5vl@"
             "http://localhost:11434/v1'. Defaults to $LUMORA_GRADER; rules as fallback.")] = None,
    out: Annotated[Path | None, typer.Option(help="Render the result here (one photo)")] = None,
    out_dir: Annotated[Path | None, typer.Option(
        help="Render each result here as <name>.<format>")] = None,
    format: Annotated[str, typer.Option(help="With --out-dir: tif (16-bit), jpg or png")]
    = "tif",
    local_only: Annotated[bool, typer.Option(help="Never send the preview off this machine")]
    = False,
    strength: float = 1.0,
    finish: Annotated[str | None, typer.Option(help=FINISH_HELP)] = None,
) -> None:
    """Headless: let a built-in model provider decide (rule-based grade as fallback). With
    several photos each gets its own turn; a photo that fails is reported and the rest go on."""
    from lumora.ai.edit import edit_with_providers

    _check_finish(finish)
    if out and len(images) > 1:
        raise ValueError("--out takes one photo; use --out-dir for several")
    if format not in ("tif", "jpg", "png"):
        raise ValueError(f"unknown format '{format}' (tif, jpg or png)")
    results, failed = [], 0
    for image in images:
        dst = out or (out_dir / f"{image.stem}.{format}" if out_dir else None)
        try:
            res = edit_with_providers(image, prompt, provider, dst, strength,
                                      allow_remote=False if local_only else None,
                                      finish=finish)
        except Exception as e:  # noqa: BLE001
            if len(images) == 1:
                raise
            failed += 1
            typer.echo(f"error: {image.name}: {_one_line(e)}", err=True)
            results.append({"image": str(image), "error": _one_line(e)})
            continue
        for w in res.get("warnings", []):
            typer.echo(f"warning: {w}", err=True)
        results.append(res)
    _echo_json(results[0] if len(images) == 1 else results)
    if failed:
        raise typer.Exit(1)


@ai_app.command("sync")
def ai_sync(
    source: Path, targets: list[Path],
    only: Annotated[str | None, typer.Option(
        help="Comma-separated sections to copy (default: all but geometry, lens, local)")]
    = None,
    exclude: Annotated[str | None, typer.Option(help="Comma-separated sections to skip")]
    = None,
    match_skin: Annotated[bool, typer.Option(
        "--match-skin", help="Then match each target's skin colour to the source's")]
    = False,
) -> None:
    """Sync settings: copy SOURCE's current edit onto TARGETS as a new state on each.
    Framing, lens and local masks stay per photo; fields locked on a target are kept."""
    from lumora.ai.batch import sync

    def split(v):
        return [x.strip() for x in v.split(",") if x.strip()] if v else None

    for p in (source, *targets):
        if not p.exists():
            raise FileNotFoundError(2, "file not found", str(p))
    _echo_json(sync(source, targets, split(only), split(exclude), match_skin=match_skin))


@ai_app.command("looks")
def ai_looks(
    images: list[Path],
    look: Annotated[list[str] | None, typer.Option(
        help="violet_gold, rose_blue, gold_teal or coral_blue (repeatable)")] = None,
    strength: Annotated[list[float] | None, typer.Option(
        help="Above 0 and up to 1 (repeatable): 0.3-0.5 natural, 0.7 bold")] = None,
    match: Annotated[bool, typer.Option(
        help="Fit several photos to each other, so that they read as one evening")] = True,
    from_node: Annotated[str | None, typer.Option(
        help="Start from this state instead of the current one (one photo)")] = None,
) -> None:
    """Try colour looks in several strengths on one labelled sheet. The current edit stays;
    pick a state with `lumora ai select`."""
    from lumora.ai.looks import STRENGTHS, try_looks

    _echo_json(try_looks(images, look or ["violet_gold"], strength or STRENGTHS, match,
                         from_node))


@ai_app.command("export")
def ai_export(
    images: list[Path],
    out_dir: Annotated[Path, typer.Option(help="Folder for the exports")],
    format: Annotated[str, typer.Option(help="jpg, png or tif (16-bit)")] = "jpg",
    recipe: Annotated[list[str] | None, typer.Option(
        help="Write one file per recipe instead (repeatable): web, wide, print, or your own "
             "from config.toml")] = None,
    max_side: int | None = None,
    quality: Annotated[int, typer.Option(min=1, max=100, help="JPEG quality")] = 95,
    strip_gps: StripGps = None,
    color_space: ColorSpaceOpt = "srgb",
    upscale: UpscaleOpt = 1,
    sharpen: SharpenOpt = None,
    sharpen_amount: SharpenAmountOpt = 0.5,
    hdr: HdrOpt = False,
    device: str | None = None,
) -> None:
    """Export the current edit of many photos into OUT_DIR as <name>.<format>. A photo that
    fails is reported (exit 1) and the rest still export."""
    from lumora.ai.batch import export
    from lumora.core.export import ExportOptions

    opts = ExportOptions(max_side=max_side, quality=quality, strip_gps=strip_gps,
                         color_space=color_space, upscale=upscale, sharpen=sharpen,
                         sharpen_amount=sharpen_amount, hdr=hdr)
    res = export(images, out_dir, format, opts=opts, recipes=recipe, device=device)
    for r in res:
        for note in r.get("notes", []):
            typer.echo(f"note: {Path(r['image']).name}: {note}", err=True)
        if "error" in r:
            typer.echo(f"error: {r['error']}", err=True)
    _echo_json(res)
    if any("error" in r for r in res):
        raise typer.Exit(1)


@ai_app.command("config")
def ai_config(
    folder: Annotated[Path | None, typer.Argument(
        help="Photo folder (adds its .lumora/config.toml)")] = None,
    init: Annotated[bool, typer.Option(help="Write a commented user config file")] = False,
) -> None:
    """Show which models Lumora would ask, in order, and where that comes from.

    Nothing is sent to any model. Configure with the user file (see --init), a photo
    folder's .lumora/config.toml, or $LUMORA_GRADER.
    """
    from lumora.ai.config import TEMPLATE
    from lumora.ai.providers import describe_chain
    from lumora.core.config import ConfigError, user_config_path

    if init:
        p = user_config_path()
        if p.exists():
            _fail(FileExistsError(f"{p} already exists"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(TEMPLATE, encoding="utf-8")
        typer.echo(p)
        return
    try:
        _echo_json({"user_config": str(user_config_path()), **describe_chain(folder)})
    except ConfigError as e:
        _fail(e)


@ai_app.command("taste")
def ai_taste(
    folder: Path,
    add: Annotated[str | None, typer.Option(help="Add a note, e.g. 'skies never purple'")]
    = None,
    learn_from: Annotated[Path | None, typer.Option(help="Folder with finished versions of the "
                          "photos in FOLDER: learn what they have in common")] = None,
    kind: Annotated[str, typer.Option(help="What the photos show: landscape or portrait")]
    = "landscape",
    scene: Annotated[list[str] | None, typer.Option(help="Kind of scene of a photo in FOLDER, "
                     "e.g. 'IMG_1=snow peak, blue hour'; repeat for more")] = None,
    forget: Annotated[bool, typer.Option("--forget", help="Delete what was learned")] = False,
) -> None:
    """Show or add the photographer's taste notes for a folder (every AI turn there sees them).

    Ratings with `lumora ai rate --good/--bad --note` are added automatically. With
    --learn-from, natural edits also follow what the finished photos have in common, and with
    --scene what each kind of scene has in common; only numbers
    and those names are kept, on this computer.
    """
    from lumora.ai import habits
    from lumora.ai.session import add_taste, read_taste

    if add:
        add_taste(folder, add, source="by hand")
    if kind not in ("landscape", "portrait"):
        _fail(ValueError("--kind must be landscape or portrait"))
    if forget:
        typer.echo("forgotten" if habits.forget() else "nothing was learned yet")
        return
    named = dict(s.split("=", 1) for s in scene or [] if "=" in s)
    if len(named) != len(scene or []):
        _fail(ValueError("--scene takes FILE=NAME, once for each file"))
    if learn_from or named:
        try:
            _echo_json(habits.learn(folder, learn_from, kind, named) if learn_from
                       else habits.name_scenes(folder, named))
        except OSError as e:
            _fail(e)
        return
    typer.echo(read_taste(folder) or "no taste notes yet")
    for learned in (habits.describe(habits.load(kind)), habits.describe_scenes(kind)):
        if learned:
            typer.echo(learned)


@ai_app.command("log")
def ai_log(image: Path,
           as_json: Annotated[bool, typer.Option("--json", help="Full tree as JSON")] = False
           ) -> None:
    """Show the edit tree of IMAGE: every state, who made it, and where HEAD is."""
    s = _session(image)
    if as_json:
        _echo_json(s.log())
    else:
        typer.echo(s.tree_text() or "no edits yet")
        if s.state.locks:
            typer.echo("locked: " + ", ".join(s.state.locks))


@ai_app.command("history")
def ai_history(image: Path) -> None:
    """The states from the start to HEAD: who decided each one, and why."""
    s = _session(image)
    _echo_json([{"step": i, **n.summary(), "decided_by": n.by}
                for i, n in enumerate(s.path()) if n.parent is not None] if s.state.head else [])


@ai_app.command("checkout")
def ai_checkout(image: Path, node: str) -> None:
    """Move HEAD to another state; the next prompt continues from there."""
    try:
        _echo_json(_session(image).checkout(node).summary())
    except KeyError as e:
        _fail(e)


@ai_app.command("select")
def ai_select(image: Path, node: str) -> None:
    """Pick one of the variants an AI offered (the others are noted as not chosen)."""
    try:
        _echo_json(_session(image).select(node).summary())
    except KeyError as e:
        _fail(e)


@ai_app.command("undo")
def ai_undo(image: Path) -> None:
    """Move HEAD back to the parent state (nothing is deleted; see `redo`)."""
    s = _session(image)
    typer.echo(f"HEAD at {s.undo().id}" if s.state.head else "no edits yet")


@ai_app.command("redo")
def ai_redo(image: Path) -> None:
    """Move HEAD to the newest child state."""
    s = _session(image)
    typer.echo(f"HEAD at {s.redo().id}" if s.state.head else "no edits yet")


@ai_app.command("tweak")
def ai_tweak(
    image: Path,
    changes: Annotated[list[str], typer.Argument(
        help="path=value sets, path+=0.3 / path-=0.3 adjust, e.g. tone.exposure_ev+=0.3")],
    no_lock: Annotated[bool, typer.Option(help="Do not lock the changed fields")] = False,
) -> None:
    """Change parameters by hand (a new state by the photographer). Locks them by default."""
    parsed: dict[str, object] = {}
    for c in changes:
        if "=" not in c:
            _fail(ValueError(f"expected path=value, got {c!r}"))
        k, v = c.split("=", 1)
        if k.endswith(("+", "-")):  # relative: tone.exposure_ev+=0.3
            parsed[k[:-1].strip()] = k[-1] + v.strip()
            continue
        try:
            parsed[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            parsed[k.strip()] = v
    try:
        node = _session(image).tweak(parsed, lock=not no_lock)
    except (KeyError, ValueError) as e:
        _fail(e)
    _echo_json(node.summary())


@ai_app.command("lock")
def ai_lock(image: Path, paths: list[str]) -> None:
    """Lock fields or sections (e.g. white_balance, tone.exposure_ev): the AI must keep them."""
    typer.echo(", ".join(_session(image).lock(*paths)))


@ai_app.command("unlock")
def ai_unlock(image: Path, paths: list[str]) -> None:
    """Unlock fields or sections."""
    typer.echo(", ".join(_session(image).unlock(*paths)) or "nothing locked")


@ai_app.command("strength")
def ai_strength(image: Path, node: str, value: float) -> None:
    """Re-apply the plan of NODE at another strength (0..1), as a sibling state."""
    try:
        _echo_json(_session(image).strength(node, value).summary())
    except (KeyError, ValueError) as e:
        _fail(e)


@ai_app.command("rate")
def ai_rate(
    image: Path,
    node: Annotated[str | None, typer.Argument(help="State to rate (default HEAD)")] = None,
    good: Annotated[bool | None, typer.Option("--good/--bad")] = None,
    note: str = "",
) -> None:
    """Rate a state; the AI sees the feedback in later turns."""
    _echo_json(_session(image).rate(node, good, note).summary())


@ai_app.command("preview")
def ai_preview(image: Path, node: Annotated[str | None, typer.Argument()] = None,
               max_side: int = 1024) -> None:
    """Write (or reuse) the preview of a state and print its path."""
    typer.echo(_session(image).preview(node, max_side))


@ai_app.command("compare")
def ai_compare(image: Path, a: str, b: Annotated[str | None, typer.Argument(
        help="Left side (default: A's parent)")] = None, max_side: int = 1024) -> None:
    """Side-by-side image of two states and print its path."""
    typer.echo(_session(image).compare(a, b, max_side))


@ai_app.command("render")
def ai_render(image: Path, out: Path, node: Annotated[str | None, typer.Option(
        help="State to render (default HEAD)")] = None, max_side: int | None = None,
        quality: Annotated[int, typer.Option(min=1, max=100, help="JPEG quality")] = 95,
        strip_gps: StripGps = None, color_space: ColorSpaceOpt = "srgb",
        upscale: UpscaleOpt = 1, sharpen: SharpenOpt = None,
        sharpen_amount: SharpenAmountOpt = 0.5, hdr: HdrOpt = False,
        ) -> None:
    """Export a state of IMAGE: 16-bit .tif or .jpg/.png, with its colour profile, IMAGE's
    EXIF and the confirmed caption."""
    from lumora.core.export import ExportOptions

    res = _session(image).export(out, node, ExportOptions(
        max_side=max_side, quality=quality, strip_gps=strip_gps, color_space=color_space,
        upscale=upscale, sharpen=sharpen, sharpen_amount=sharpen_amount, hdr=hdr))
    for note in res.get("notes", []):
        typer.echo(f"note: {note}", err=True)
    typer.echo(res["output"])


@ai_app.command("layers")
def ai_layers(image: Path, out: Path, node: Annotated[str | None, typer.Option(
        help="State to export (default HEAD)")] = None,
        region: Annotated[list[str] | None, typer.Option(
            help="Also cut the picture into this mask, e.g. sky (repeatable)")] = None,
        max_side: int | None = None, strip_gps: StripGps = None,
        color_space: ColorSpaceOpt = "srgb") -> None:
    """Export a state of IMAGE as a layered 16-bit PSD for Photoshop."""
    from lumora.core.export import ExportOptions

    _echo_json(_session(image).export_layers(out, node, ExportOptions(
        max_side=max_side, strip_gps=strip_gps, color_space=color_space), regions=region))


@ai_app.command("caption")
def ai_caption(
    image: Path,
    title: str | None = None,
    caption: str | None = None,
    keyword: Annotated[list[str] | None, typer.Option(help="Repeatable")] = None,
    suggest: Annotated[bool, typer.Option(
        help="Ask the configured model for a suggestion; it is shown, not written")] = False,
    accept: Annotated[bool, typer.Option(help="Accept the last suggestion")] = False,
    clear: Annotated[bool, typer.Option(help="Remove the caption")] = False,
    prompt: Annotated[str | None, typer.Option(help="With --suggest: your note")] = None,
    provider: Annotated[str | None, typer.Option(help="With --suggest: model chain")] = None,
) -> None:
    """Set the title, caption and keywords written into every export of IMAGE."""
    from lumora.ai.caption import auto_caption, confirm_caption

    if suggest:
        from lumora.ai.config import load_config

        chain = provider or ",".join(load_config(image.parent).chain_for("caption")) or None
        _echo_json(auto_caption(image, prompt, chain))
        return
    _echo_json(confirm_caption(image, title, caption, keyword, accept, clear))


tool_app = typer.Typer(help="Call any Lumora tool with JSON arguments (same tools as MCP).",
                       no_args_is_help=True)
app.add_typer(tool_app, name="tool")

skill_app = typer.Typer(help="Claude Skill generated from the guide fragments.",
                        no_args_is_help=True)
app.add_typer(skill_app, name="skill")


@skill_app.command("export")
def skill_export(out_dir: Path) -> None:
    """Write SKILL.md and one file per guide fragment into OUT_DIR (e.g. a skills folder)."""
    from lumora import playbooks
    from lumora.agent.tools import REGISTRY

    files = playbooks.export_skill(out_dir, set(REGISTRY))
    typer.echo(f"wrote {len(files)} files to {out_dir}")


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
        typer.echo(f"error: arguments are not valid JSON: {e}", err=True)
        raise typer.Exit(2) from e
    try:
        result = run_tool(name, data)
    except KeyError as e:
        typer.echo(f"error: {e.args[0]}", err=True)
        raise typer.Exit(2) from e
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
