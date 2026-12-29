"""Tool registry: every Lumora capability as one JSON-in / JSON-out tool.

Tools take and return JSON-serialisable values only (paths, params, scores, stats), so the
same registry serves Python callers, the `lumora tool` CLI (Claude in a chat drives Lumora
through it) and MCP clients (`lumora mcp`).

Each tool states its category and, when the tool involves a judgement call, its AI decision
point: what has to be decided, which AI task (lumora.ai.task) answers it if there is one,
and the deterministic rule used when no model is involved. Tools themselves never call a
model; the brain lives outside (see docs/architecture.md and docs/tools.md).
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

CATEGORIES = {
    "meta": "Discover tools and AI tasks",
    "cull": "Culling: scan, group, choose, rate and hand off a shoot",
    "single": "Single-image rendering and analysis",
    "ai": "AI decision requests, submission and edit history",
    "multi": "Multi-image merges: HDR, focus stacking, panorama",
    "astro": "Night sky: stacking, star trails, meteors, Milky Way",
    "timelapse": "Timelapse sequences",
    "export": "Export and interchange formats",
}


@dataclass(frozen=True)
class Decision:
    """Where an AI (or the user) makes a judgement call for this tool."""

    what: str  # the decision, in one sentence
    task: str | None = None  # lumora.ai.task name that asks a model for it, if any
    fallback: str = ""  # deterministic default when nobody decides


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: Callable[[BaseModel], Any]
    category: str = "single"
    decision: Decision | None = None
    destructive: bool = False  # requires confirmation in UI / agent

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "input_schema": self.input_model.model_json_schema()}

    def info(self) -> dict[str, Any]:
        return {**self.schema(), "category": self.category, "destructive": self.destructive,
                "ai_decision": asdict(self.decision) if self.decision else None}

    def validate(self, raw: dict[str, Any]) -> BaseModel:
        """The tool's input model, or a one-line ValueError naming every missing, unknown or
        invalid argument by its dotted path (agents fix their call from it)."""
        return validate_args(self.name, self.input_model, raw)

    def __call__(self, raw: dict[str, Any]) -> Any:
        _RULE_DECISION.set(None)  # a rule decision belongs to the call that made it
        return self.fn(self.validate(raw))


REGISTRY: dict[str, Tool] = {}


def tool(name: str, description: str, input_model: type[BaseModel], *,
         category: str = "single", decision: Decision | None = None,
         destructive: bool = False):
    if category not in CATEGORIES:
        raise ValueError(f"unknown tool category {category!r}")

    if name.startswith("prepare_") and "get_task_spec" not in description:
        description += (" Call get_task_spec once per task per conversation. Refetch only "
                        "when spec_id changes, or pass include_spec=true for the full spec.")

    def deco(fn):
        REGISTRY[name] = Tool(name, description, input_model, fn, category, decision,
                              destructive)
        return fn

    return deco


def catalog(category: str | None = None) -> list[dict[str, Any]]:
    """Every tool's name, description, input schema, category and AI decision point."""
    return [t.info() for t in REGISTRY.values() if category in (None, t.category)]


def run_tool(name: str, args: dict[str, Any]) -> Any:
    """Validate `args` against the tool's input model and run it."""
    if name not in REGISTRY:
        raise KeyError(f"unknown tool {name!r}; see `lumora tool list`")
    return REGISTRY[name](args)


def _models(annotation: Any) -> list[type[BaseModel]]:
    """Pydantic models reachable from a field annotation (Optional[M], list[M], M | None)."""
    import typing

    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for a in typing.get_args(annotation) for m in _models(a)]


def unknown_fields(model: type[BaseModel], raw: Any, prefix: str = "") -> list[str]:
    """Messages for keys in RAW that MODEL (or its nested models) does not have."""
    import difflib

    if not isinstance(raw, dict):
        return []
    fields = model.model_fields
    names = set(fields) | {f.alias for f in fields.values() if f.alias}
    out = []
    for key, value in raw.items():
        path = f"{prefix}{key}"
        if key not in names:
            close = difflib.get_close_matches(key, sorted(names), n=1, cutoff=0.6)
            hint = f" (did you mean '{prefix}{close[0]}'?)" if close else ""
            out.append(f"unknown argument '{path}'{hint}")
            continue
        field = fields.get(key) or next(f for f in fields.values() if f.alias == key)
        for sub in _models(field.annotation)[:1]:
            items = value if isinstance(value, list) else [value]
            for i, item in enumerate(items):
                idx = f"{path}[{i}]." if isinstance(value, list) else f"{path}."
                out += unknown_fields(sub, item, idx)
    return out


def validate_args(name: str, model: type[BaseModel], raw: Any) -> BaseModel:
    if not isinstance(raw, dict):
        raise ValueError(f"{name}: arguments must be a JSON object")
    problems = unknown_fields(model, raw)
    try:
        inp = model.model_validate(raw)
    except ValidationError as e:
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"] if not str(x).startswith("function-"))
            if err["type"] == "missing":
                problems.append(f"missing argument '{loc}'")
            else:
                problems.append(f"'{loc}': {' '.join(err['msg'].split())}")
        inp = None
    if problems:
        raise ValueError(f"{name}: " + "; ".join(dict.fromkeys(problems)))
    return inp


# ---- built-in tools -------------------------------------------------------------------
from lumora.ai.looks import LookSpec  # noqa: E402
from lumora.core.export import ExportOptions  # noqa: E402
from lumora.core.params import EditParams  # noqa: E402
from lumora.multi.frame_checks import FrameMask  # noqa: E402
from lumora.multi.meteor_filters import CompositeFilters  # noqa: E402


class RenderInput(BaseModel):
    input_path: str
    params: EditParams
    output_path: str
    max_side: int | None = None
    quality: int = Field(95, ge=1, le=100, description="JPEG quality")
    strip_gps: bool | None = Field(None, description="Leave the GPS position out of the file "
                                   "(default: only when the place is sensitive)")


@tool("render_image", "Render edit parameters onto a RAW/TIFF/JPEG and write a new file "
      "(.tif = 16-bit, .jpg/.png = 8-bit; sRGB profile and the source's EXIF, GPS unless "
      "strip_gps). Never overwrites the source.", RenderInput)
def render_image(inp: RenderInput) -> dict[str, Any]:
    from lumora.single.pipeline import render_file

    out = render_file(inp.input_path, inp.params, inp.output_path, max_side=inp.max_side,
                      quality=inp.quality, strip_gps=inp.strip_gps)
    return {"output_path": str(out)}


class BakeLutInput(BaseModel):
    params: EditParams
    output_path: str
    size: int = 33


@tool("export_look_lut", "Bake an edit's colour into a .cube LUT. The pointwise part: "
      "white balance, tone, curve, HSL, grading, film/LUT.", BakeLutInput,
      category="export")
def export_look_lut(inp: BakeLutInput) -> dict[str, Any]:
    from lumora.single.pipeline import bake_look

    return {"output_path": str(bake_look(inp.params, inp.output_path, inp.size))}


class NoInput(BaseModel):
    pass


@tool("list_film_stocks", "Film simulation ids for FilmParams.stock.", NoInput,
      category="meta")
def list_film_stocks(inp: NoInput) -> list[str]:
    from lumora.single.film import STOCKS

    return sorted(STOCKS)


class PrepareEditInput(BaseModel):
    input_path: str
    prompt: str | None = None
    genre_hint: str | None = None
    from_node: str | None = Field(None, description="Continue from this state, not HEAD")
    finish: Literal["natural", "crafted"] | None = Field(None, description=(
        "natural (default) or crafted: heavy finish, light rebuilt"))
    kind: Literal["edit", "variants"] = "edit"
    n_variants: int = Field(3, ge=2, le=4)
    include_spec: bool = Field(False, description="Also return instructions + schema")
    guide: list[str] | None = Field(None, description="Guide fragment ids (guide tool); "
                                    "remembered for later turns")
    image_side: int | None = Field(None, ge=256, le=2048, description=(
        "Preview pixels; default 1024 for the first look, then 512 (as submit_edit returns)"))


@tool("prepare_edit", "Start one turn of an AI edit of a photo. Returns the spec_id of the "
      "task's instructions + answer schema (call get_task_spec once per spec_id), the edit "
      "path so far (with the photographer's own changes and locked fields) and previews "
      "(current state, starting point). Look, decide (scene, issues, look; follow the "
      "prompt), then call submit_edit with a lumora.answer/2 envelope (a plan, optionally in "
      "stages; 2-4 variants; or one clarifying question) or a bare plan. Without a prompt a "
      "fresh photo gets a base grade.", PrepareEditInput,
      category="ai",
      decision=Decision("How to edit this photo (scene, issues, look, prompt).", "grading",
                        "rule-based grade"))
def prepare_edit_tool(inp: PrepareEditInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.edit import prepare_edit
    from lumora.ai.session import EditSession

    if inp.guide is not None:
        EditSession.open(inp.input_path).set_guide(inp.guide)
    if inp.from_node is None and inp.kind == "edit" and inp.image_side is None:
        return external.describe(prepare_edit(inp.input_path, inp.prompt, inp.genre_hint,
                                              inp.finish),
                                 inp.include_spec)
    s = EditSession.open(inp.input_path)
    return external.describe(s.prepare(inp.prompt, inp.kind, inp.from_node, inp.n_variants,
                                       inp.genre_hint, inp.image_side, inp.finish),
                             inp.include_spec)


class SubmitEditInput(BaseModel):
    request: str
    plan: dict[str, Any]
    output_path: str | None = None
    decided_by: str = "external-agent"
    strength: float = 1.0
    max_side: int | None = None


@tool("submit_edit", "Submit the answer for a prepare_edit request. Lumora validates it "
      "(rejected answers return the reason, so fix and resubmit), adds the new states to the "
      "photo's edit tree (one per stage or variant), returns their previews and a before/"
      "after image, and renders output_path if given (max_side, e.g. 1024, for a fast "
      "check of a large RAW). Also returns `metrics` (tone and its change, horizon tilt, "
      "frame lost to crop) and `checks`. Numbers miss much: after each turn look "
      "closely with prepare_review. Returned images are 512 px looks at the new "
      "states; full-size previews are listed in preview_paths.", SubmitEditInput,
      category="ai")
def submit_edit_tool(inp: SubmitEditInput) -> dict[str, Any]:
    from lumora.ai.edit import submit_edit
    from lumora.ai.task import TaskError

    try:
        return submit_edit(inp.request, inp.plan, inp.decided_by, inp.output_path, inp.strength,
                           inp.max_side)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


class AutoEditInput(BaseModel):
    input_path: str
    prompt: str | None = None
    provider: str | None = None
    output_path: str | None = None
    strength: float = 1.0
    guide: list[str] | None = None  # guide fragment ids, remembered for later turns
    finish: Literal["natural", "crafted"] | None = None  # as in prepare_edit


@tool("auto_edit", "Edit by Lumora's built-in models (or its rule) without you deciding. "
      "Records the step in the edit history.",
      AutoEditInput, category="ai",
      decision=Decision("How to edit this photo, by a built-in provider.", "grading",
                        "rule-based grade"))
def auto_edit_tool(inp: AutoEditInput) -> dict[str, Any]:
    from lumora.ai.edit import edit_with_providers
    from lumora.ai.session import EditSession

    if inp.guide is not None:
        EditSession.open(inp.input_path).set_guide(inp.guide)
    return edit_with_providers(inp.input_path, inp.prompt, inp.provider, inp.output_path,
                               inp.strength, finish=inp.finish)


class ImageInput(BaseModel):
    input_path: str


@tool("edit_history", "States from start to HEAD: who made each "
      "one (AI, rules or the photographer by hand), prompt, intent, changed fields.",
      ImageInput, category="ai")
def edit_history_tool(inp: ImageInput) -> list[dict[str, Any]]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return [{**n.summary(), "decided_by": n.by} for n in s.path()[1:]] if s.state.head else []


@tool("undo_edit", "Move HEAD back to the parent state (nothing is deleted).", ImageInput,
      category="ai")
def undo_edit_tool(inp: ImageInput) -> dict[str, Any]:
    from lumora.ai.edit import undo_edit

    return {"params": undo_edit(inp.input_path).model_dump()}


class FolderInput(BaseModel):
    folder: str | None = Field(None, description="Photo folder (adds its .lumora/config.toml)")


class TasteInput(BaseModel):
    folder: str
    add: str | None = Field(None, description="A note to remember, in the photographer's words")
    learn_from: str | None = Field(None, description=(
        "Folder with the photographer's finished versions (JPEG, TIFF, PNG) of the originals "
        "in `folder`, paired by file name: measures what they have in common"))
    kind: Literal["landscape", "portrait"] = Field("landscape", description=(
        "What learn_from shows; learned and used apart"))
    scenes: dict[str, str] | None = Field(None, description=(
        "Kind of scene of the originals, by file name: {\"IMG_1\": \"snow peak, blue hour\"}. "
        "Name them after looking (learn_from lists `unnamed`), a few broad names used again"))
    forget_learned: bool = Field(False, description="Delete everything learn_from learned")


@tool("taste_notes", "Taste notes of a folder; learns taste from finished photos. `add` a note: "
      "every AI edit turn in that folder sees the newest ones; ratings add to them "
      "automatically. `learn_from` a folder of finished photos: natural edits of every folder "
      "then follow their common light, contrast and colour, per kind of scene once `scenes` "
      "names them (numbers kept on this computer; "
      "photos are only read). Takes a few seconds per photo.",
      TasteInput, category="ai")
def taste_notes_tool(inp: TasteInput) -> dict[str, Any]:
    from lumora.ai import habits
    from lumora.ai.session import add_taste, read_taste

    if inp.add:
        add_taste(inp.folder, inp.add, source="by hand")
    out: dict[str, Any] = {}
    if inp.forget_learned:
        out["forgotten"] = habits.forget()
    if inp.learn_from:
        out["learned"] = habits.learn(inp.folder, inp.learn_from, inp.kind, inp.scenes)
    elif inp.scenes:
        out["learned"] = habits.name_scenes(inp.folder, inp.scenes)
    text = [habits.describe(habits.load(inp.kind)), habits.describe_scenes(inp.kind)]
    return {"notes": read_taste(inp.folder),
            "habits": "\n".join(t for t in text if t), **out}


class PreviewInput(BaseModel):
    input_path: str
    node: str | None = Field(None, description="State to show (default HEAD)")
    max_side: int = Field(1024, ge=128, le=4096)
    crop: tuple[float, float, float, float] | None = Field(
        None, description="(x, y, w, h) in 0..1 of the frame: show only this region, at up "
        "to max_side, to check a detail (sky edge, faces) without the whole photo")


@tool("edit_preview", "Show an edit state: an image of HEAD or of the given one.",
      PreviewInput, category="ai")
def edit_preview_tool(inp: PreviewInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        if inp.crop is not None:
            p = s.preview_crop(inp.node, inp.crop, inp.max_side)
        else:
            p = s.preview(inp.node, inp.max_side)
        return {"node": inp.node or s.state.head, "images": [str(p)]}
    except (KeyError, ValueError) as e:
        return {"rejected": True, "reason": str(e).strip("'\"")}


class RenderEditInput(ExportOptions):
    input_path: str
    output_path: str
    node: str | None = Field(None, description="State to render (default HEAD)")


@tool("edit_render", "Export a state of a photo's edit (default HEAD) at full size: 16-bit "
      ".tif, or .jpg/.png, with colour profile, EXIF and the confirmed caption.", RenderEditInput,
      category="export")
def edit_render_tool(inp: RenderEditInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        return s.export(inp.output_path, inp.node, inp)
    except (KeyError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}


class SceneAnswer(BaseModel):
    request: str
    answer: dict[str, Any]


class BatchEditInput(BaseModel):
    files: list[str] = Field(min_length=1)
    prompt: str | None = None
    scenes: list[list[int]] | None = Field(None, description=(
        "Your own grouping, as indices into `files`, each once; default: photos taken together "
        "that show about the same picture"))
    answers: list[SceneAnswer] | None = None


@tool("edit_batch", "Edit many photos, one plan per scene. The first call returns an `edit` "
      "request for the middle photo of each scene (spec: get_task_spec edit). Call again with "
      "the same files and answers [{request, answer}] in order: each plan is applied, the rest "
      "of its scene follows (the same picture also in brightness), and one numbered sheet "
      "shows all. `review` lists the photos that need a look of their own.",
      BatchEditInput, category="ai",
      decision=Decision("Grade each representative.", "edit", "External plans required"))
def edit_batch_tool(inp: BatchEditInput) -> dict[str, Any]:
    from lumora.ai.scenes import edit_batch

    try:
        return edit_batch(inp.files, inp.prompt, inp.answers, inp.scenes)
    except (ValueError, OSError, KeyError) as exc:
        return {"rejected": True, "reason": str(exc)}


class SyncInput(BaseModel):
    source: str = Field(description="Photo whose current edit (HEAD) is copied")
    targets: list[str] = Field(description="Photos that receive it")
    only: list[str] | None = Field(
        None, description="Sections to copy (default: all but geometry, lens and local). Name "
                          "heal to also copy wires/clutter spots to photos of the same view; "
                          "sensor dust always goes along")
    exclude: list[str] | None = Field(None, description="Sections to leave out")
    match_skin: bool = Field(False, description=(
        "Then fine-tune each target's white balance shifts so the skin matches the source's "
        "colour (same person across a set; needs faces)"))


@tool("edit_sync", "Sync settings: copy sections of one photo's current edit (tone, colour, "
      "white balance, ...) onto other photos as a new state on each. Framing, lens and local "
      "masks stay per photo unless listed in only; fields locked on a target are kept. The "
      "photographer's choice, no AI judgement.", SyncInput, category="ai")
def edit_sync_tool(inp: SyncInput) -> dict[str, Any]:
    from lumora.ai.batch import sync

    try:
        return {"synced": sync(inp.source, inp.targets, inp.only, inp.exclude,
                               match_skin=inp.match_skin)}
    except (KeyError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}


class LooksInput(BaseModel):
    images: list[str] = Field(description="One photo, or several that become one set")
    looks: list[str | LookSpec] = Field(["violet_gold"], description=(
        "violet_gold, rose_blue, gold_teal, coral_blue, or your own two colours"))
    strengths: list[float] = Field([0.4, 0.7], description=(
        "0.3-0.5 natural, 0.7 bold; one column each, at most four"))
    match_set: bool = Field(True, description=(
        "Several photos: shift the hues a little per photo so that they read as one evening"))
    from_node: str | None = Field(None, description="Start from this state, not HEAD; one photo")


@tool("edit_looks", "Compare colour looks: for landscapes and cities, in several strengths "
      "on one labelled sheet. Each becomes a state on top of the current edit, which stays "
      "where it is. Look at the sheet, then edit_select one per photo; "
      "edit_strength changes its dose later.",
      LooksInput, category="ai")
def edit_looks_tool(inp: LooksInput) -> dict[str, Any]:
    from lumora.ai.looks import try_looks

    try:
        return try_looks(inp.images, inp.looks, inp.strengths, inp.match_set,
                         inp.from_node)
    except (KeyError, OSError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}


class ExportManyInput(ExportOptions):
    device: str | None = None
    images: list[str]
    out_dir: str
    format: Literal["jpg", "png", "tif"] = Field("jpg", description="tif = 16-bit")
    recipes: list[str] | None = Field(None, description=(
        "Write one file per named recipe instead: web (2048 px, sharpened), wide (Display P3), "
        "print (16-bit Adobe RGB TIFF), or one from config.toml"))


@tool("edit_export_many", "Export the current edit of many photos. Into one folder as "
      "<name>.<format>, or as several versions with recipes; a file that fails is reported and "
      "the rest still export.", ExportManyInput, category="export")
def edit_export_many_tool(inp: ExportManyInput) -> dict[str, Any]:
    from lumora.ai.batch import export

    try:
        res = export(inp.images, inp.out_dir, inp.format, opts=inp, recipes=inp.recipes,
                     device=inp.device)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
    return {"exported": [r for r in res if "output" in r],
            "failed": [r for r in res if "error" in r]}


@tool("ai_config", "Which built-in models Lumora would ask (in order), whether previews may "
      "leave this machine, and which config files set that. Calls no model.", FolderInput,
      category="meta")
def ai_config_tool(inp: FolderInput) -> dict[str, Any]:
    from lumora.ai.config import ConfigError
    from lumora.ai.providers import describe_chain

    try:
        return describe_chain(inp.folder)
    except ConfigError as e:
        return {"rejected": True, "reason": str(e)}


@tool("edit_log", "The whole edit tree of a photo: every state with parent, author, prompt, "
      "label, rating, HEAD and locked fields.", ImageInput, category="ai")
def edit_log_tool(inp: ImageInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return {**s.log(), "tree": s.tree_text()}


class NodeInput(BaseModel):
    input_path: str
    node: str


def _node_result(s, n) -> dict[str, Any]:
    return {**n.summary(), "head": s.state.head, "images": [str(s.preview(n.id))]}


@tool("edit_checkout", "Move HEAD to another state (to look at it or continue from it).",
      NodeInput, category="ai")
def edit_checkout_tool(inp: NodeInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return _node_result(s, s.checkout(inp.node))


@tool("edit_select", "Pick one of the variants an AI offered; the others are recorded as not "
      "chosen and the AI sees that in later turns.", NodeInput, category="ai")
def edit_select_tool(inp: NodeInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return _node_result(s, s.select(inp.node))


@tool("edit_redo", "Move HEAD to its newest child state.", ImageInput, category="ai")
def edit_redo_tool(inp: ImageInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return _node_result(s, s.redo())


class TweakInput(BaseModel):
    input_path: str
    changes: dict[str, Any] = Field(description=(
        "Dotted EditParams paths to values, e.g. {'tone.exposure_ev': '+0.3', "
        "'color.vibrance': 0.2}; '+x' / '-x' strings are relative"))
    lock: bool = True
    note: str = ""


@tool("edit_tweak", "Apply the photographer's own parameter change as a new state. The "
      "changed fields are locked so later AI turns keep them (unless lock is false).",
      TweakInput, category="ai")
def edit_tweak_tool(inp: TweakInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        n = s.tweak(inp.changes, lock=inp.lock, note=inp.note)
    except (KeyError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}
    return {**_node_result(s, n), "locks": s.state.locks}


class LockInput(BaseModel):
    input_path: str
    paths: list[str] = Field(description="Sections or fields, e.g. white_balance, "
                                          "tone.exposure_ev, local")
    unlock: bool = False


@tool("edit_lock", "Lock (or unlock) fields: AI answers that change locked fields are "
      "rejected.", LockInput, category="ai")
def edit_lock_tool(inp: LockInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return {"locks": s.unlock(*inp.paths) if inp.unlock else s.lock(*inp.paths)}


class StrengthInput(BaseModel):
    input_path: str
    node: str
    strength: float = Field(ge=0, le=1)


@tool("edit_strength", "Re-apply a state's plan at another strength. 0..1, as a "
      "new sibling state; no AI call.", StrengthInput, category="ai")
def edit_strength_tool(inp: StrengthInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        return _node_result(s, s.strength(inp.node, inp.strength))
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}


class RateInput(BaseModel):
    input_path: str
    node: str | None = None
    good: bool | None = None
    note: str = ""


@tool("edit_rate", "Record the photographer's rating or comment on a state. Default HEAD; "
      "later AI turns see it as feedback.", RateInput, category="ai")
def edit_rate_tool(inp: RateInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    return EditSession.open(inp.input_path).rate(inp.node, inp.good, inp.note).summary()


class CompareInput(BaseModel):
    input_path: str
    a: str | None = Field(None, description="Right-hand state (default HEAD)")
    b: str | None = Field(None, description="Left-hand state (default: a's parent)")
    max_side: int = Field(1024, ge=128, le=4096)


@tool("edit_compare", "Side-by-side image of two states (default: HEAD against its parent).",
      CompareInput, category="ai")
def edit_compare_tool(inp: CompareInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    a = inp.a or s.state.head
    if a is None:
        return {"rejected": True, "reason": "this photo has no edit yet"}
    return {"images": [str(s.compare(a, inp.b, inp.max_side))]}


# ---- framing: straighten and crop ----------------------------------------------------------

class PrepareFramingInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    input_path: str
    prompt: str | None = None
    locked: list[str] = []
    upright: bool = Field(False, description="The person wants upright verticals (buildings)")


@tool("prepare_framing", "Start an AI decision on straightening, perspective and cropping. "
      "Returns spec_id, the measured tilt (horizon / vertical lines) and convergence, the current "
      "geometry, fields the user locked, the photo with the measured lines "
      "drawn and the photo levelled with a thirds grid. Decide, then call submit_framing.",
      PrepareFramingInput, category="ai",
      decision=Decision("Rotation and crop (aspect, box); user-set fields stay locked.",
                        "framing", "level by a confident measurement within 10 deg; no crop"))
def prepare_framing_tool(inp: PrepareFramingInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.framing import prepare_framing

    try:
        return external.describe(prepare_framing(inp.input_path, inp.prompt, inp.locked,
                                                 inp.upright),
                                 include_spec=inp.include_spec)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}


class SubmitFramingInput(BaseModel):
    request: str
    plan: dict[str, Any]
    output_path: str | None = None
    decided_by: str = "external-agent"


@tool("submit_framing", "Submit the plan for a prepare_framing request. Lumora validates it "
      "(locked fields, crop inside the frame, aspect matches), records it in the edit "
      "history and renders output_path if given.", SubmitFramingInput, category="ai")
def submit_framing_tool(inp: SubmitFramingInput) -> dict[str, Any]:
    from lumora.ai.framing import submit_framing
    from lumora.ai.task import TaskError

    try:
        return submit_framing(inp.request, inp.plan, inp.decided_by, inp.output_path)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


class AutoFramingInput(BaseModel):
    input_path: str
    prompt: str | None = None
    locked: list[str] = []
    provider: str | None = None
    plan: dict[str, Any] | None = None
    decided_by: str = "external-agent"
    output_path: str | None = None
    upright: bool = Field(False, description="Also make converging verticals of buildings "
                                             "parallel (camera tilted up or down)")


@tool("auto_framing", "Straighten, upright, crop in one call: with a direct plan, a built-in "
      "provider chain, or the rule (level by the measured horizon or verticals when confident). "
      "Records the step in the edit history.", AutoFramingInput, category="ai",
      decision=Decision("Rotation and crop (aspect, box); user-set fields stay locked.",
                        "framing", "level by a confident measurement within 10 deg; no crop"))
def auto_framing_tool(inp: AutoFramingInput) -> dict[str, Any]:
    from lumora.ai.framing import auto_framing
    from lumora.ai.task import TaskError

    try:
        return auto_framing(inp.input_path, inp.prompt, inp.locked, inp.provider, inp.plan,
                            inp.decided_by, inp.output_path, inp.upright)
    except (TaskError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}


class SetGeometryInput(BaseModel):
    input_path: str
    rotate_deg: float | None = None
    perspective_v: float | None = Field(None, description="-1..1, + opens the top")
    perspective_h: float | None = Field(None, description="-1..1, + opens the left side")
    crop: tuple[float, float, float, float] | None = None
    clear_crop: bool = False
    unlock: list[str] = []
    output_path: str | None = None


@tool("set_geometry", "Inspect the image only for nonempty checks or final review. "
      "The user's own straighten/perspective/crop: sets rotate_deg, perspective and/or crop (x, y, "
      "w, h in 0..1 after rotation) as an edit step. Fields set here are locked for the AI "
      "(framing keeps them) until listed in unlock.", SetGeometryInput, category="ai")
def set_geometry_tool(inp: SetGeometryInput) -> dict[str, Any]:
    from pydantic import ValidationError as VErr

    from lumora.ai.framing import set_geometry

    try:
        return set_geometry(inp.input_path, inp.rotate_deg, inp.crop, inp.clear_crop,
                            inp.unlock, inp.output_path, inp.perspective_v,
                            inp.perspective_h)
    except (ValueError, VErr) as e:
        return {"rejected": True, "reason": str(e)}


@tool("measure_level", "Measure how far a photo is tilted from its horizon and vertical "
      "lines: the rotate_deg correction, which cue it comes from, confidence and the horizon "
      "height; and `upright`, what makes converging verticals of buildings parallel. "
      "Measurement only.", ImageInput, category="single")
def measure_level_tool(inp: ImageInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.single.level import estimate_level, estimate_upright

    img = load(Path(inp.input_path), half_size=True).data
    return {**estimate_level(img), "upright": estimate_upright(img)}


class MasksInput(BaseModel):
    input_path: str
    output_dir: str = Field(..., description="Folder for one 16-bit PNG per mask")
    names: list[str] | None = Field(None, description="Default: every mask available")
    models: bool = Field(False, description="Use (and on first use download) the mask "
                                            "models of lumora[masks] and the face detector; "
                                            "default rules or already-downloaded models")


@tool("compute_masks", "Inspect the image only for nonempty checks or final review. "
      "Semantic masks of a photo (sky, water, vegetation, mountain, "
      "foreground, subject), depth (0 near, 1 far) and, when it has faces, portrait masks "
      "(face, skin, eyes, brows, under_eyes, nose, lips, teeth, cheekbones, jaw, forehead), "
      "as PNGs, with what decided each and the faces found. Plans use them as local targets "
      "or {type: named|depth}.",
      MasksInput, category="single")
def compute_masks_tool(inp: MasksInput) -> dict[str, Any]:
    import cv2
    import numpy as np

    from lumora.core.raw import load
    from lumora.masks.semantic import compute_masks

    ms = compute_masks(load(Path(inp.input_path), half_size=True).data, inp.names,
                       backend="model" if inp.models else "auto")
    out = Path(inp.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for k, m in ms.masks.items():
        p = out / f"{k}.png"
        cv2.imwrite(str(p), (np.clip(m, 0, 1) * 65535 + 0.5).astype(np.uint16))
        paths[k] = str(p)
    faces = [{"box": [round(v, 4) for v in f.box], "score": round(f.score, 3)}
             for f in ms.faces]
    from lumora.ai.checks import mask_report

    return {**mask_report(ms.masks), "masks": paths, "decided_by": ms.decided_by, "faces": faces,
            "face_detection": ms.face_detection}
@tool("measure_portrait_tone", "Tonal numbers of a portrait: skin zone "
      "(p5/p50/p95, zone V = 18% grey), lighting ratio and key-light side, shine (clipped "
      "share, largest hotspot), skin unevenness vs. texture, subject/background separation, "
      "and warnings. Null when no face is found (needs the face detector, see "
      "compute_masks; `reason` says why). Measurement only.", ImageInput, category="single")
def measure_portrait_tone_tool(inp: ImageInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.masks.semantic import compute_masks
    from lumora.single.portrait_tone import measure_portrait_tone

    img = load(Path(inp.input_path), half_size=True).data
    ms = compute_masks(img, ["face", "skin", "eyes", "brows", "teeth"])
    out = {"faces": len(ms.faces), "portrait": measure_portrait_tone(img, ms.masks),
           "face_detection": ms.face_detection}
    if out["portrait"] is None:
        out["reason"] = ms.face_detection["reason"]
    return out


@tool("portrait_looks", "Editorial portrait tonal recipes (high-key beauty, low-key "
      "dramatic, matte editorial, clean commercial, B&W editorial): each a partial plan "
      "(adjustments) and target ranges for measure_portrait_tone. Pick or blend from the "
      "photographer's request, then check the result against the targets.", NoInput,
      category="ai")
def portrait_looks_tool(inp: NoInput) -> dict[str, Any]:
    from lumora.ai.portrait_looks import describe

    return {"recipes": describe()}


class BlemishInput(BaseModel):
    input_path: str
    sensitivity: float = Field(0.5, ge=0, le=1, description="Higher finds fainter spots")
    keep_moles: bool = True
    body: bool = Field(False, description="Also the skin away from the faces")
    freckles: float = Field(0.4, ge=0, le=1, description="How far freckles fade (0 keeps)")
    models: bool = Field(False, description="Download the face detector on first use")


@tool("detect_blemishes", "Find blemishes (acne, red marks, small dark spots) on the skin of "
      "each face, per face at its own scale; moles are listed apart and kept. Returns the "
      "spots and the heal entries that would remove them, and the doubtful spots left "
      "alone with why (look at them; heal those that are acne with plan heal points). "
      "To remove them in an edit, set retouch.blemish_removal (the same detection, "
      "re-run when it changes) or list spots in a plan's heal. Measurement only.",
      BlemishInput, category="single",
      decision=Decision("Which spots to heal: the AI's plan (retouch.blemish_removal "
                        "strength, keep_moles, extra heal spots) or the photographer.",
                        "edit", "nothing is removed unless a plan or the photographer "
                        "asks"))
def detect_blemishes_tool(inp: BlemishInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    # the edit's own frame, masks and faces, so the list is what retouch.blemish_removal
    # at this sensitivity heals
    s = EditSession.open(inp.input_path)
    if inp.models:
        from lumora.masks.portrait import detect_faces

        s._faces = list(detect_faces(s.frame().data, backend="model")[0])
    r = s.blemishes(inp.sensitivity, inp.keep_moles, inp.body, inp.freckles)
    out = {"faces": len(s.faces()), **r.to_json()}
    if not s.faces():
        out["notes"] = ["no face found (the face detector's model is downloaded with "
                        "models: true)"]
    return out


class StrayHairInput(BaseModel):
    input_path: str
    sensitivity: float = Field(0.5, ge=0, le=1, description="Higher finds fainter strands")
    models: bool = Field(False, description="Download the face detector on first use")


@tool("detect_stray_hairs", "Find stray hairs (flyaways): thin strands over a plain "
      "backdrop around each head and across the skin (hair masses, brows and lashes are "
      "left alone). Returns the strands and the heal strokes that would remove them. To "
      "remove them in an edit, set retouch.stray_hair_removal or list strokes in a plan's "
      "heal. Measurement only.", StrayHairInput, category="single",
      decision=Decision("Which strands to remove: the AI's plan (retouch.stray_hair_removal"
                        ", extra heal strokes) or the photographer.", "edit",
                        "nothing is removed unless a plan or the photographer asks"))
def detect_stray_hairs_tool(inp: StrayHairInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.masks.semantic import compute_masks
    from lumora.single.stray_hair import detect_stray_hairs

    img = load(Path(inp.input_path), half_size=True).data
    ms = compute_masks(img, ["face", "skin", "eyes", "brows", "lips", "teeth"],
                       backend="model" if inp.models else "auto")
    out = {"faces": len(ms.faces), **detect_stray_hairs(img, ms.masks, ms.faces,
                                                        inp.sensitivity).to_json(),
           "face_detection": ms.face_detection}
    if not ms.faces:
        out["notes"] = [ms.face_detection["reason"]]
    return out


class CloseupInput(BaseModel):
    input_path: str
    node: str | None = Field(None, description="State to show (default HEAD)")
    max_side: int = Field(768, ge=256, le=2048)
    mark: bool = Field(False, description="Circle every heal spot (yellow: blemishes "
                                          "found, cyan: the AI's, magenta: by hand)")
    view: Literal["color", "light", "uneven", "heals"] = Field("color", description=(
        "light = lightness only, to judge where the light falls; uneven = blotches and hard "
        "shadow edges exaggerated 4x, to see what to dodge and burn (even skin and "
        "everything but skin is flat grey); heals = every heal spot enlarged, before | "
        "after, numbered as in `spots`, tiles about 0.4 x max_side: look for discs, rims, "
        "smears, hair cut through"))


def heal_tile(max_side: int) -> int:
    """Side of one before/after tile of the heals sheet: 320 px at the default 768."""
    return max(128, min(512, round(max_side * 5 / 12)))


@tool("edit_face_closeups", "Close-up of each face in a state of a photo's edit (default "
      "HEAD) at up to max_side px, to check skin, blemishes, eyes and teeth at a resolution "
      "the whole-frame preview lacks (geometry and vignette left out). Empty when no face "
      "was found.", CloseupInput, category="ai")
def edit_face_closeups_tool(inp: CloseupInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    if inp.view == "heals":
        try:
            sheets, spots = s.heal_closeups(inp.node, tile=heal_tile(inp.max_side))
        except KeyError as e:
            return {"rejected": True, "reason": str(e)}
        return {"node": inp.node or s.state.head, "images": [str(p) for p in sheets],
                "spots": spots, **({} if sheets else {"notes": ["no heal spots"]})}
    try:
        paths = s.closeups(inp.node, inp.max_side, inp.mark, inp.view)
    except KeyError as e:
        return {"rejected": True, "reason": str(e)}
    out: dict[str, Any] = {"node": inp.node or s.state.head, "faces": len(s.faces()),
                           "images": [str(p) for p in paths]}
    if not paths:
        out["notes"] = ["no face found (the face detector's model is downloaded by "
                        "compute_masks with models: true)"]
    return out


class DustInput(BaseModel):
    input_paths: list[str] = Field(..., min_length=2, description="Photos from one camera "
                                   "session (same sensor dust); 5 or more work best")


@tool("detect_sensor_dust", "Find sensor dust: dark soft spots at the same place in (nearly) "
      "every photo of a folder, in smooth areas such as the sky. Returns heal spots "
      "(EditParams.heal entries, by=detect) to review, apply to one photo and edit_sync to all.",
      DustInput, category="single")
def detect_sensor_dust_tool(inp: DustInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.single.heal import detect_sensor_dust

    frames = [load(Path(p), half_size=True).data for p in inp.input_paths]
    return {"heal": [s.model_dump() for s in detect_sensor_dust(frames)]}


class MeteorCandidateInput(BaseModel):
    id: str
    crop_path: str | None = None
    length_px: float
    frames_present: int = 1
    straightness: float = 1.0
    width_px: float = 2.0
    peak_brightness: float = 0.5
    brightness_profile: list[float] = []
    radiant_offset_deg: float | None = None
    direction_ok: bool | None = None


class ReviewMeteorsInput(BaseModel):
    candidates: list[MeteorCandidateInput]
    shower: str | None = None
    provider: str | None = None


@tool("review_meteors", "Classify detected streaks as meteor / plane / satellite / noise with "
      "the configured AI model (rule-based fallback). Returns one verdict per candidate.",
      ReviewMeteorsInput, category="astro",
      decision=Decision("Which detected streaks are meteors.", "meteor_review",
                        "length/straightness/frames rules"))
def review_meteors_tool(inp: ReviewMeteorsInput) -> dict[str, Any]:
    from pathlib import Path

    from lumora.ai.meteor import MeteorCandidate, MeteorReviewRequest, review_meteors
    from lumora.ai.providers import build_chain

    cands = []
    for c in inp.candidates:
        data = c.model_dump(exclude={"crop_path"})
        crop = Path(c.crop_path).read_bytes() if c.crop_path else b""
        cands.append(MeteorCandidate(crop_jpeg=crop, **data))
    review, results = review_meteors(MeteorReviewRequest(candidates=cands, shower=inp.shower),
                                     build_chain(inp.provider, task="meteor_review"))
    return {"verdicts": [v.model_dump() for v in review.verdicts],
            "providers": sorted({r.provider for r in results})}


class TaskSpecInput(BaseModel):
    task: str


@tool("get_task_spec", "Instructions and answer schema of an AI task, with their spec_id. "
      "prepare_* tools return only the spec_id: read the spec once per task per "
      "conversation and again only when the id changes.", TaskSpecInput, category="meta")
def get_task_spec(inp: TaskSpecInput) -> dict[str, Any]:
    from lumora.ai import external

    return external.task_spec(inp.task)


@tool("list_ai_tasks", "List the decisions Lumora can delegate to AI models.", NoInput,
      category="meta")
def list_ai_tasks(inp: NoInput) -> list[str]:
    from lumora.ai.task import list_tasks

    return list_tasks()


class AutoToneInput(BaseModel):
    input_path: str


@tool("auto_tone", "Suggest per-image exposure, highlights and shadows from the histogram "
      "of a RAW/TIFF/JPEG (returns EditParams.tone; merge it into the group's params).",
      AutoToneInput)
def auto_tone_tool(inp: AutoToneInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.single.grading import auto_tone

    return auto_tone(load(inp.input_path, half_size=True).data).tone.model_dump()


class ListToolsInput(BaseModel):
    names: list[str] | None = None
    category: str | None = None


@tool("list_tools", "Look up Lumora's tools. With `names` (or `category`): their full input "
      "schema, category and AI decision point (what must be decided, by which AI task, and "
      "the rule fallback). With no arguments: a short index of every tool (name, category, "
      "one-line summary). Any tool can be called by name without looking it up first.",
      ListToolsInput, category="meta")
def list_tools_tool(inp: ListToolsInput) -> list[dict[str, Any]]:
    from lumora.agent.disclosure import describe, index

    if inp.names is None and inp.category is None:
        return index(exclude=frozenset())
    return describe(inp.names, inp.category)


class GuideInput(BaseModel):
    ids: list[str] | None = None
    query: str | None = None
    folder: str | None = None  # photo folder: its .lumora/playbooks overrides built-ins


@tool("guide", "How to process a kind of shot with Lumora, from the person's stated intent. "
      "No arguments: index of guide fragments (id, title). `query` (the person's words, any "
      "language): suggested fragment ids. `ids`: the merged steps in order (which tools, must "
      "/ should / optional), grading hints and pitfalls. Advice only: you decide.",
      GuideInput, category="meta")
def guide_tool(inp: GuideInput) -> dict[str, Any]:
    from lumora import playbooks

    frags, problems = playbooks.load(inp.folder)
    if inp.ids:
        out = playbooks.compose(frags, inp.ids, available=set(REGISTRY))
        out["next"] = "follow the steps; pass these ids to prepare_edit as guide"
    elif inp.query:
        out = playbooks.lookup(frags, inp.query)
    else:
        out = {"index": playbooks.index(frags),
               "next": "pick ids for the person's intent (or pass query), then guide {ids}"}
    if problems:
        out["problems"] = problems
    return out


# ---- intermediate previews and state records ---------------------------------------------
# Every executing tool can write a small sRGB preview next to its output and returns a
# `state` record, so a person (or the AI) sees the intermediate result before the next
# prompt, and a session can store the step (see docs/ai-core.md).

class PreviewOpts(BaseModel):
    max_side: int = 1600
    stretch: bool | None = None  # None: the tool's default (night-sky tools stretch)


def _preview(img, out: Path, opts: PreviewOpts | None, stretch_default: bool = False
             ) -> str | None:
    """Write `<out stem>_preview.jpg` (sRGB, metadata-free) for viewing only."""
    if opts is None:
        return None
    from lumora.ai.frames import stretch, thumbnail_jpeg

    view = stretch(img) if (stretch_default if opts.stretch is None else opts.stretch) else img
    p = out.with_name(f"{out.stem}_preview.jpg")
    p.write_bytes(thumbnail_jpeg(view, opts.max_side))
    return str(p)


def _state(tool_name: str, inputs: dict[str, Any], params: dict[str, Any], decided_by: str,
           plan: dict[str, Any] | None, outputs: dict[str, str]) -> dict[str, Any]:
    return {"tool": tool_name, "inputs": inputs, "params": params, "decided_by": decided_by,
            "plan": plan, "outputs": outputs}


def _measure(img, **groups: dict[str, Any]) -> dict[str, Any]:
    """{"metrics", "checks"} for an executing tool's result (lumora.ai.checks): tone of the
    result plus the tool's own groups (stars, regions, mask, merge)."""
    from lumora.ai.checks import _small, measure, tone_metrics
    from lumora.core.io import to_display

    return measure(tone=tone_metrics(to_display(_small(img))), **groups)


def _with_preview(result: dict[str, Any], tool_name: str, img, out: Path,
                  opts: PreviewOpts | None, inputs: dict[str, Any], params: dict[str, Any],
                  stretch_default: bool = False,
                  metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    result.update(_measure(img, **(metrics or {})))
    rc = _rule_confidence(result)
    if rc.get("warnings"):
        rc["warnings"] = list(result.get("warnings", [])) + rc["warnings"]
    result.update(rc)
    pv = _preview(img, out, opts, stretch_default)
    outputs = {k: v for k, v in result.items() if k.endswith("_path") and isinstance(v, str)}
    if pv:
        result["preview_path"] = pv
        result["images"] = [pv]
    result["state"] = _state(tool_name, inputs, params, result.get("decided_by", "rule"),
                             result.get("plan"), outputs)
    # The output image starts its own edit session with this merge as the root: grading
    # turns on it continue from here, and the log shows how its pixels were made.
    from lumora.ai.session import record_tool_result

    result["session_node"] = record_tool_result(out, result["state"]).id
    return result


# ---- multi-image tools ----------------------------------------------------------------
# Every executing tool returns `metrics` (tone of the result, plus stars, regions, mask or
# merge numbers where it has them) and `checks`, one-line warnings past the thresholds in
# lumora.ai.checks: the AI looks at the preview only when `checks` is not empty.
# Pattern shared by every multi-image tool: `prepare_<x>` writes a request folder for an
# external AI (thumbnails + measurements + answer schema); `<x>` executes with a plan that
# comes from that request, from the caller directly, from a built-in provider, or from the
# task's rule fallback. Rejected plans come back as {"rejected": True, "reason": ...}.

_RULE_DECISION: ContextVar[dict[str, Any] | None] = ContextVar("rule_decision", default=None)


def _decide(task, req, plan: dict[str, Any] | None, provider: str | None,
            decided_by: str) -> tuple[Any, str]:
    import json

    from lumora.ai.task import run_task

    _RULE_DECISION.set(None)
    if plan is not None:
        return task.parse(req, json.dumps(plan)), decided_by
    if provider is not None:
        from lumora.ai.providers import build_chain

        res = run_task(task, req, build_chain(provider, task=task.name))
        return res.output, res.provider
    out = task.fallback(req)
    _RULE_DECISION.set({"task": task.name, "confidence": task.confidence(req, out)})
    return out, "rule"


def _prepare_tool_for(task_name: str) -> str | None:
    for t in REGISTRY.values():
        if t.name.startswith("prepare_") and t.decision and t.decision.task == task_name:
            return t.name
    return None


def _rule_confidence(result: dict[str, Any]) -> dict[str, Any]:
    """`confidence` of a rule decision made by this call, and what to do when it is low
    (issue #74): every mode continues with the rule result and adds a warning; review
    also names the prepare_* call that asks the AI for this step."""
    from lumora.ai.task import CONFIDENCE_THRESHOLD

    d = _RULE_DECISION.get()
    _RULE_DECISION.set(None)
    if not d or d["confidence"] is None or result.get("decided_by") != "rule":
        return {}
    out: dict[str, Any] = {"confidence": round(float(d["confidence"]), 2)}
    if d["confidence"] >= CONFIDENCE_THRESHOLD:
        return out
    from lumora.ai.config import ai_mode

    out["warnings"] = [f"{d['task']}: rule decision with low confidence "
                       f"{d['confidence']:.2f} (< {CONFIDENCE_THRESHOLD:g}); continued "
                       "with it"]
    if ai_mode() == "review":
        out["review"] = {"task": d["task"], "tool": _prepare_tool_for(d["task"]),
                         "reason": "low-confidence rule decision: ask the AI for this step"}
    return out


def _from_request(request: str, plan: dict[str, Any] | None) -> tuple[Any, Any, dict]:
    """Load a prepared request; validate `plan` against it if given (None: rule)."""
    from lumora.ai import external

    task, req, ctx = external.load(request)
    if plan is None:
        return task.fallback(req), "rule", ctx
    _, _, out, ctx = external.submit(request, plan)
    return out, None, ctx


class CalibrationInput(BaseModel):
    darks: list[str] = Field([], description="RAWs with the lens cap on, exposure time and ISO "
                             "of the photos")
    flats: list[str] = Field([], description="RAWs of an evenly lit surface, lens, aperture and "
                             "focal length of the photos")


def _calibration_field():
    return Field(None, description="Dark and flat frames for these RAW photos")


def _calibration(inp: CalibrationInput | None, ctx: dict[str, Any] | None = None):
    """The frames given now, or those a prepared request remembers."""
    from lumora.core.calibrate import Calibration

    spec = inp.model_dump() if inp else (ctx or {}).get("calibration")
    return Calibration(**spec) if spec else None


def _calibration_context(inp: CalibrationInput | None) -> dict[str, Any]:
    if not inp:
        return {}
    return {"calibration": {k: [str(Path(f).resolve()) for f in v]
                            for k, v in inp.model_dump().items()}}


def _calibration_report(result: dict[str, Any], cal: Any) -> None:
    if cal:
        result["calibration"] = cal.report()
        if cal.warnings():
            result["warnings"] = [*(result.get("warnings") or []), *cal.warnings()]


class PrepareHDRInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str]
    exposures: list[float] | None = None
    calibration: CalibrationInput | None = _calibration_field()
    prompt: str | None = None


@tool("prepare_hdr", "Start an AI decision on how to merge a bracketed exposure set. "
      "Returns spec_id, per-frame measurements, and thumbnails (one "
      "per frame plus a motion map). Decide, then call merge_hdr with the request and plan.",
      PrepareHDRInput, category="multi",
      decision=Decision("Merge mode, reference frame, deghosting and frames to exclude.",
                        "hdr_merge", "radiance if EXIF exposures, middle exposure as "
                                     "reference, deghost when motion is found"))
def prepare_hdr_tool(inp: PrepareHDRInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.frames import exif_exposures, load_frames, requests_root
    from lumora.ai.hdr import HDR_TASK, build_hdr_request
    from lumora.core.calibrate import CalibrationError

    try:
        frames = load_frames(inp.files, half_size=True, calibration=_calibration(inp.calibration))
    except CalibrationError as e:
        return {"rejected": True, "reason": str(e)}
    exposures = inp.exposures or exif_exposures(frames)
    req = build_hdr_request([f.data for f in frames], exposures, inp.prompt)
    d = external.prepare(HDR_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "exposures": exposures,
        **_calibration_context(inp.calibration)})
    return external.describe(d, include_spec=inp.include_spec)


class MergeHDRInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    exposures: list[float] | None = None
    calibration: CalibrationInput | None = _calibration_field()
    provider: str | None = None
    decided_by: str = "external-agent"
    align: bool = True
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("merge_hdr", "Inspect the image only for nonempty checks or final review. "
      "Merge a bracketed exposure set into one image. Plan from a prepare_hdr "
      "request, given directly, from a built-in provider, or the rule fallback when none. "
      "Writes a linear float TIFF (.tif, keeps highlight headroom for grading; "
      "linear=false: 16-bit sRGB) or a .jpg preview.", MergeHDRInput, category="multi",
      decision=Decision("Merge mode, reference frame, deghosting and frames to exclude.",
                        "hdr_merge", "rule plan"))
def merge_hdr_tool(inp: MergeHDRInput) -> dict[str, Any]:
    from lumora.ai.frames import exif_exposures, load_frames
    from lumora.ai.hdr import HDR_TASK, build_hdr_request, execute_hdr
    from lumora.ai.task import TaskError
    from lumora.core.calibrate import CalibrationError
    from lumora.core.io import write_output

    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            files = inp.files or ctx["files"]
            exposures = inp.exposures or ctx.get("exposures")
            cal = _calibration(inp.calibration, ctx)
            frames = load_frames(files, calibration=cal)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            cal = _calibration(inp.calibration)
            frames = load_frames(inp.files, calibration=cal)
            exposures = inp.exposures or exif_exposures(frames)
            req = build_hdr_request([f.data for f in frames], exposures)
            plan, by = _decide(HDR_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except (TaskError, CalibrationError) as e:
        return {"rejected": True, "reason": str(e)}
    from lumora.ai.checks import capture_merge

    with capture_merge() as quality:
        out = execute_hdr([f.data for f in frames], exposures, plan, align=inp.align)
    quality["rejected_pct"] = round(100 * len(plan.exclude) / len(frames), 1)
    path = write_output(out, Path(inp.output_path), linear=inp.linear, source=frames[0].path)
    result = {"output_path": str(path), "decided_by": by, "plan": plan.model_dump()}
    _calibration_report(result, cal)
    return _with_preview(result, "merge_hdr", out, path, inp.preview,
                         {"files": [str(f.path) for f in frames], "exposures": exposures},
                         {"align": inp.align}, metrics={"merge": quality})


class PrepareFramesInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str]
    prompt: str | None = None


class AreaMask(BaseModel):
    path: str = Field(..., description="Mask image, white = the area, shaped like the photos")
    invert: bool = Field(False, description="Use the black part (a sky mask as a ground mask)")


class TakeArea(AreaMask):
    frame: int = Field(..., ge=0, description="Frame (index in files) to take the area from; "
                                              "the mask is drawn on that frame")


class FocusAreasInput(BaseModel):
    align: AreaMask | None = Field(None, description="Measure alignment only here: what stands "
                                                     "still in every frame, e.g. the ground")
    exposure: AreaMask | None = Field(None, description="Match exposure here: lit the same in "
                                                        "every frame (no lamp light)")
    take: list[TakeArea] = Field([], description="Areas copied whole from one frame, e.g. a "
                                                 "person, or the sky; later ones win")

    def resolved(self) -> dict[str, Any]:
        """JSON with absolute paths, for request folders and state records."""
        out = self.model_dump()
        for m in (out["align"], out["exposure"], *out["take"]):
            if m:
                m["path"] = str(Path(m["path"]).resolve())
        return out


class PrepareFocusInput(PrepareFramesInput):
    areas: FocusAreasInput | None = None
    calibration: CalibrationInput | None = _calibration_field()


@tool("prepare_focus", "Start an AI decision on how to focus-stack frames shot at different "
      "focus distances. Returns spec_id, per-frame coverage/sharpness/magnification/"
      "alignment, and thumbnails (frames plus a focus map). Decide, then "
      "call stack_focus with the request and plan (it keeps the areas given here).",
      PrepareFocusInput, category="multi",
      decision=Decision("Reference frame, frames to exclude, whether to align.", "focus_stack",
                        "drop frames soft everywhere or misaligned; most magnified frame "
                        "as reference"))
def prepare_focus_tool(inp: PrepareFocusInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.focus import FOCUS_TASK, build_focus_request, load_areas
    from lumora.ai.frames import load_frames, requests_root
    from lumora.core.calibrate import CalibrationError
    from lumora.multi.focus import FocusAreaError

    context: dict[str, Any] = {"files": [str(Path(f).resolve()) for f in inp.files],
                               **_calibration_context(inp.calibration)}
    areas = None
    try:
        frames = load_frames(inp.files, half_size=True, calibration=_calibration(inp.calibration))
        if inp.areas:
            context["areas"] = inp.areas.resolved()
            areas = load_areas(context["areas"], frames[0].shape, len(frames))
        req = build_focus_request([f.data for f in frames], inp.prompt, areas=areas)
    except (FocusAreaError, CalibrationError) as e:
        return {"rejected": True, "reason": str(e)}
    d = external.prepare(FOCUS_TASK, req, requests_root(inp.files), context=context)
    return external.describe(d, include_spec=inp.include_spec)


class StackFocusInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    align: bool = True
    areas: FocusAreasInput | None = None
    calibration: CalibrationInput | None = _calibration_field()
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("stack_focus", "Inspect the image only for nonempty checks or final review. "
      "Focus-stack frames into one image sharp front to back (affine "
      "alignment for focus breathing, pyramid blending). Plan from a prepare_focus request, "
      "given directly, from a built-in provider, or the rule fallback. align=false skips "
      "alignment regardless of the plan. areas (masks) is for frames whose sky, light or "
      "subject differ, e.g. at night: align on the ground only, match exposure, take a person "
      "or the sky whole from one frame. A poor fit on the align area is rejected.",
      StackFocusInput, category="multi",
      decision=Decision("Reference frame, frames to exclude, whether to align.", "focus_stack",
                        "rule plan"))
def stack_focus_tool(inp: StackFocusInput) -> dict[str, Any]:
    from lumora.ai.focus import (
        FOCUS_TASK,
        build_focus_request,
        execute_focus,
        execute_focus_areas,
        load_areas,
    )
    from lumora.ai.frames import load_frames
    from lumora.ai.task import TaskError
    from lumora.core.calibrate import CalibrationError
    from lumora.core.io import write_output
    from lumora.multi.focus import FocusAreaError

    spec = inp.areas.resolved() if inp.areas else None
    areas, report = None, None
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            cal = _calibration(inp.calibration, ctx)
            frames = load_frames(inp.files or ctx["files"], calibration=cal)
            spec = spec or ctx.get("areas")
            areas = load_areas(spec, frames[0].shape, len(frames)) if spec else None
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            cal = _calibration(inp.calibration)
            frames = load_frames(inp.files, calibration=cal)
            areas = load_areas(spec, frames[0].shape, len(frames)) if spec else None
            req = build_focus_request([f.data for f in frames], areas=areas)
            plan, by = _decide(FOCUS_TASK, req, inp.plan, inp.provider, inp.decided_by)
        from lumora.ai.checks import capture_merge

        with capture_merge() as quality:
            data = [f.data for f in frames]
            if areas:
                out, report = execute_focus_areas(data, plan, areas, inp.align)
            else:
                out = execute_focus(data, plan, align=inp.align)
        quality["rejected_pct"] = round(100 * len(plan.exclude) / len(frames), 1)
    except (TaskError, FocusAreaError, CalibrationError) as e:
        return {"rejected": True, "reason": str(e)}
    path = write_output(out, Path(inp.output_path), linear=inp.linear, source=frames[0].path)
    result = {"output_path": str(path), "decided_by": by, "plan": plan.model_dump()}
    params: dict[str, Any] = {"align": inp.align}
    if report:
        result |= {"alignment": report["frames"], "warnings": report["warnings"]}
        params["areas"] = spec
    _calibration_report(result, cal)
    return _with_preview(result, "stack_focus", out, path, inp.preview,
                         {"files": [str(f.path) for f in frames]}, params,
                         metrics={"merge": quality})


def _frame_mask_field():
    return Field(None, description="Parts of single frames to leave out (a car light in one "
                 "frame): [{frame, polygons: [[[x, y], ...]] in 0..1, or mask_path}]")


class LensInput(BaseModel):
    """A lens as the photographer knows it; anything left out comes from EXIF."""

    projection: Literal["rectilinear", "equidistant", "equisolid", "stereographic"] | None = \
        Field(None, description="Lens projection; default: equidistant when the EXIF lens "
                                "name says fisheye, else rectilinear")
    focal_mm: float | None = Field(None, gt=0, description="Default: EXIF focal length")
    sensor_width_mm: float | None = Field(None, gt=0, description="Sensor size along the long "
                                          "side of the image (default: from EXIF, else 36, "
                                          "full frame)")
    k1: float = Field(0.0, description="Starting lens distortion, e.g. the k1 an earlier "
                      "align_sky run measured for this lens (a lens profile, as in PTGui)")
    image_circle_deg: float | None = Field(None, gt=0, le=180, description="Circular "
                                           "fisheye: largest off-axis angle with image "
                                           "(90 for a 180 degree circle)")


def _lens(spec: LensInput | None, exif: dict[str, Any], shape: tuple[int, int]):
    """skymap.Lens for an image of `shape` from the given values, then EXIF; None when the
    focal length is unknown."""
    from lumora.multi.skymap import Lens

    spec = spec or LensInput()
    focal, sensor = spec.focal_mm or exif.get("focal_length"), spec.sensor_width_mm
    if not focal:
        return None
    if sensor is None:  # EXIF gives the crop factor as a second focal length
        real, full = exif.get("focal_length"), exif.get("focal_length_35mm")
        sensor = 36.0 * real / full if real and full else 36.0
    projection = spec.projection or (
        "equidistant" if "fish" in str(exif.get("lens", "")).lower() else "rectilinear")
    h, w = shape
    return Lens.from_focal_mm(float(focal), w, h, projection, sensor
                              ).with_(k1=spec.k1, max_angle_deg=spec.image_circle_deg)


LENS_FIELD = "The frames' lens, for wide-angle sky registration (default: from EXIF)"


class PrepareAstroInput(PrepareFramesInput):
    lens: LensInput | None = Field(None, description=LENS_FIELD)
    frame_masks: list[FrameMask] | None = _frame_mask_field()
    calibration: CalibrationInput | None = _calibration_field()


@tool("prepare_astro_stack", "Start an AI decision on how to stack night-sky sub-exposures. "
      "Returns spec_id, per-frame star count/FWHM/elongation/background and self-checks "
      "(registration: how far a rigid warp misses in the corners, exposure_ev, "
      "ground_shift_px for a moved tripod, ground_ev/glare_pct for car lights), "
      "a contact sheet of stretched frames and the reference frame with "
      "the detected sky tinted. Decide, then call stack_astro with the request and plan.",
      PrepareAstroInput, category="astro",
      decision=Decision("Frames to reject, reference, rejection method, sky/ground split, "
                        "horizon and sky registration.", "astro_stack",
                        "reject outlier frames; sigma clip; automatic sky mask; "
                        "wide-angle registration when the rigid one misses the corners by 1 px"))
def prepare_astro_stack_tool(inp: PrepareAstroInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.astro import ASTRO_TASK, build_astro_request
    from lumora.ai.frames import load_frames, requests_root
    from lumora.core.calibrate import CalibrationError
    from lumora.core.raw import is_raw
    from lumora.multi.frame_checks import frame_masks

    try:
        frames = load_frames(inp.files, half_size=True, calibration=_calibration(inp.calibration))
    except CalibrationError as e:
        return {"rejected": True, "reason": str(e)}
    masked = sorted(frame_masks(inp.frame_masks, len(frames), frames[0].shape[:2]))
    req = build_astro_request([f.data for f in frames], inp.prompt, masked=masked,
                              lens=_lens(inp.lens, frames[0].exif, frames[0].shape),
                              px_scale=2.0 if is_raw(inp.files[0]) else 1.0)
    d = external.prepare(ASTRO_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files],
        "frame_masks": [m.model_dump(mode="json") for m in inp.frame_masks or []],
        "lens": inp.lens.model_dump() if inp.lens else None,
        **_calibration_context(inp.calibration)})
    return external.describe(d, include_spec=inp.include_spec)


class StackAstroInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    lens: LensInput | None = Field(None, description=LENS_FIELD)
    save_layers: bool = False
    sky_only: bool = Field(False, description="Register everything on the stars, whatever the "
                           "plan says: the land comes from its own picture (join_sky)")
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()
    # None: LUMORA_DEVICE, else the GPU when there is one ("auto"); "cpu" = exact CPU path
    device: str | None = None
    frame_masks: list[FrameMask] | None = _frame_mask_field()
    calibration: CalibrationInput | None = _calibration_field()


@tool("stack_astro", "Stack night-sky sub-exposures: register the sky on stars, reject "
      "outliers (planes, satellites, noise), stack the foreground separately and blend. "
      "Plan from a prepare_astro_stack request, given directly, from a built-in provider, "
      "or the rule fallback (which also rejects exposure outliers, a moved tripod and car "
      "lights, with a reason per frame in plan.exclude_reasons). frame_masks leave parts of "
      "single frames out. Wide lenses, whose corners a rigid warp misses, are registered "
      "through the lens (`registration`: star offsets in px). save_layers also writes "
      "<out>_sky, <out>_ground and <out>_matte.png "
      "(soft sky mask for sky-only steps). Runs on the "
      "GPU when there is one (device: auto/cpu/cuda/mps, default LUMORA_DEVICE or auto).",
      StackAstroInput, category="astro",
      decision=Decision("Frames to reject, reference, rejection method, sky/ground split, "
                        "horizon and sky registration.", "astro_stack", "rule plan"))
def stack_astro_tool(inp: StackAstroInput) -> dict[str, Any]:
    from lumora.accel.device import compute_device
    from lumora.ai.astro import ASTRO_TASK, build_astro_request, execute_astro
    from lumora.ai.frames import load_compact, save_mask
    from lumora.ai.task import TaskError
    from lumora.core.calibrate import CalibrationError
    from lumora.core.exif import read_exif
    from lumora.core.io import write_output
    from lumora.multi.frame_checks import frame_masks

    device = compute_device(inp.device)  # fail before loading any frame
    specs = inp.frame_masks
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            cal = _calibration(inp.calibration, ctx)
            frames, paths = load_compact(inp.files or ctx["files"], calibration=cal)
            if specs is None:
                specs = [FrameMask.model_validate(m) for m in ctx.get("frame_masks", [])]
            masks = frame_masks(specs, len(frames), frames[0].shape[:2])
            spec = inp.lens or (LensInput(**ctx["lens"]) if ctx.get("lens") else None)
            lens = _lens(spec, read_exif(paths[0]), frames[0].shape[:2])
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            # float16 in memory, float32 math (owner decision 2026-12-15)
            cal = _calibration(inp.calibration)
            frames, paths = load_compact(inp.files, calibration=cal)
            masks = frame_masks(specs, len(frames), frames[0].shape[:2])
            lens = _lens(inp.lens, read_exif(paths[0]), frames[0].shape[:2])
            req = build_astro_request(frames, masked=sorted(masks), sky_only=inp.sky_only,
                                      lens=lens)
            plan, by = _decide(ASTRO_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except (TaskError, CalibrationError) as e:
        return {"rejected": True, "reason": str(e)}
    if inp.sky_only:
        plan = plan.model_copy(update={"separate_ground": False})
    rows: list[dict[str, Any]] = []
    layers = execute_astro(frames, plan, masks, device=device, sky_only=inp.sky_only,
                           lens=lens, report=rows)
    out = Path(inp.output_path)
    src = paths[0]
    result = {"output_path": str(write_output(layers["composite"], out, linear=inp.linear,
                                              source=src)),
              "decided_by": by, "plan": plan.model_dump(), "device": device}
    _calibration_report(result, cal)
    if "skyline" in layers:
        result["skyline"] = layers["skyline"]
    if rows:
        from lumora.multi.skywarp import summary

        result["registration"] = summary(rows)
    if inp.save_layers:
        for name in ("sky", "ground"):
            p = out.with_name(f"{out.stem}_{name}{out.suffix}")
            result[f"{name}_path"] = str(write_output(layers[name], p, linear=inp.linear,
                                                      source=src))
        if "matte" in layers:
            result["matte_path"] = str(save_mask(layers["matte"], out.with_name(
                f"{out.stem}_matte.png")))
    import numpy as np

    from lumora.ai.checks import star_metrics

    ref = np.asarray(frames[min(max(plan.reference, 0), len(frames) - 1)], np.float32)
    merge = {"frames": len(frames),
             "rejected_pct": round(100.0 * len(set(plan.exclude)) / max(len(frames), 1), 1)}
    return _with_preview(result, "stack_astro", layers["composite"], out, inp.preview,
                         {"files": [str(p) for p in paths]},
                         {"save_layers": inp.save_layers}, stretch_default=True,
                         metrics={"stars": star_metrics(layers["composite"], ref),
                                  "merge": merge})


# ---- sky alignment across cameras --------------------------------------------------------

class SkyFrameSpec(LensInput):
    path: str


class AlignSkyInput(BaseModel):
    frames: list[SkyFrameSpec] = Field(min_length=1)
    output_path: str = Field(description="JSON file to write the alignment to")
    reference: int | None = Field(None, description="Index of the reference frame; "
                                  "default: the widest lens")
    fit_k1: bool = True
    max_side: int = Field(2400, ge=400, description="Stars are found on a copy this size")


@tool("align_sky", "Match night skies of different cameras or lenses. Rectilinear "
      "or fisheye, tracked or not: one shared sky by star patterns. Writes "
      "a JSON alignment: per frame the refined lens (projection, focal length in pixels, "
      "distortion) and the rotation into the reference frame's camera, with matched star "
      "counts and residuals. Frames that share no stars with the rest are reported "
      "unsolved. Measurement only: the lens projection and focal length are inputs.",
      AlignSkyInput, category="astro")
def align_sky_tool(inp: AlignSkyInput) -> dict[str, Any]:
    import json

    import cv2

    from lumora.core.raw import load
    from lumora.multi.skymap import align_sky, find_stars

    stars, lenses, files = [], [], []
    for spec in inp.frames:
        frame = load(Path(spec.path))
        h, w = frame.shape
        lens = _lens(spec, frame.exif, frame.shape)
        if lens is None:
            raise ValueError(f"{spec.path}: no focal length in EXIF; give focal_mm")
        s = min(1.0, inp.max_side / max(h, w))
        img = frame.data if s == 1.0 else cv2.resize(
            frame.data, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        xy = find_stars(img)
        xy[:, :2] = (xy[:, :2] + 0.5) / s - 0.5  # back to full-size pixel centres
        stars.append(xy)
        lenses.append(lens)
        files.append(str(Path(spec.path).resolve()))
    al = align_sky(stars, lenses, inp.reference, fit_k1=inp.fit_k1)
    doc = {"files": files, **al.to_json()}
    out = Path(inp.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    return {"output_path": str(out), "reference": al.reference,
            "solved": sum(f.solved for f in al.frames), "frames": [
                {"file": files[f.index], "solved": f.solved,
                 "solved_against": f.solved_against, "matched_stars": f.matched_stars,
                 "rms_px": None if f.rms_px is None else round(f.rms_px, 3),
                 "focal_px": round(f.lens.focal_px, 2), "k1": round(f.lens.k1, 5),
                 "pointing": f.pointing(), "note": f.note} for f in al.frames]}


# ---- panorama ----------------------------------------------------------------------------

@tool("prepare_panorama", "Start an AI decision on how to stitch a panorama. Estimates the "
      "cameras (which frames connect, field of view) and returns spec_id, a numbered "
      "contact sheet and a quick stitch in each candidate projection "
      "with the automatic crop outlined. Decide, then call stitch_panorama with the request "
      "and plan.", PrepareFramesInput, category="multi",
      decision=Decision("Projection, frames to drop, wave correction, blend, exposure "
                        "compensation and crop.", "panorama_plan",
                        "plane up to 75 degrees, cylindrical for a wide row, else "
                        "spherical; automatic crop"))
def prepare_panorama_tool(inp: PrepareFramesInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.frames import downscale, load_frames, requests_root
    from lumora.ai.panorama import PANORAMA_TASK, build_panorama_request

    frames = [downscale(f.data, 1600) for f in load_frames(inp.files, half_size=True)]
    try:
        req, model = build_panorama_request(frames, inp.prompt)
    except RuntimeError as e:
        return {"rejected": True, "reason": str(e)}
    d = external.prepare(PANORAMA_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "model": model.to_json()})
    return external.describe(d, include_spec=inp.include_spec)


class StitchPanoramaInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    scale: float = 1.0
    save_mask: bool = False
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("stitch_panorama", "Inspect the image only for nonempty checks or final review. "
      "Stitch a panorama in linear float: rotation-only camera model "
      "(SIFT, bundle adjustment, wave correction), chosen projection, linear gain "
      "compensation, graph-cut seams, multi-band or feather blend, crop. Plan from a "
      "prepare_panorama request (its camera estimate is reused), given directly, a "
      "built-in provider, or the rule fallback. scale < 1 renders smaller; save_mask also "
      "writes <out>_mask.png (coverage).", StitchPanoramaInput, category="multi",
      decision=Decision("Projection, frames to drop, wave correction, blend, exposure "
                        "compensation and crop.", "panorama_plan", "rule plan"))
def stitch_panorama_tool(inp: StitchPanoramaInput) -> dict[str, Any]:
    from lumora.ai.frames import load_frames, save_mask
    from lumora.ai.panorama import PANORAMA_TASK, build_panorama_request, execute_panorama
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output
    from lumora.multi.panorama import PanoModel

    if not 0.05 <= inp.scale <= 1.0:
        return {"rejected": True, "reason": "scale must be within 0.05..1"}
    model = None
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            files = inp.files or ctx["files"]
            if ctx.get("model") and not inp.files:
                model = PanoModel.from_json(ctx["model"])
            frames = [f.data for f in load_frames(files)]
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            files = inp.files
            frames = [f.data for f in load_frames(files)]
            req, model = build_panorama_request(frames)
            plan, by = _decide(PANORAMA_TASK, req, inp.plan, inp.provider, inp.decided_by)
        from lumora.ai.checks import capture_merge

        with capture_merge() as quality:
            res = execute_panorama(frames, plan, model, scale=inp.scale)
        quality["rejected_pct"] = round(100 * (1 - len(res["kept"]) / len(frames)), 1)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    except RuntimeError as e:  # frames do not connect
        return {"rejected": True, "reason": str(e)}
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(res["panorama"], out, linear=inp.linear,
                                        source=files[0])),
        "decided_by": by, "plan": plan.model_dump(), "kept": res["kept"],
        "crop": res["crop"], "gains": res["gains"],
        **({"ground_gains": res["ground_gains"]} if res["ground_gains"] else {}),
        "size": list(res["panorama"].shape[:2])}
    if inp.save_mask:
        result["mask_path"] = str(save_mask(res["mask"], out.with_name(f"{out.stem}_mask.png")))
    return _with_preview(result, "stitch_panorama", res["panorama"], out, inp.preview,
                         {"files": [str(f) for f in files]}, {"scale": inp.scale},
                         metrics={"merge": quality})


# ---- Milky Way ---------------------------------------------------------------------------

class PrepareMilkyWayInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    input_path: str
    prompt: str | None = None
    mask_path: str | None = Field(None, description="Sky mask image (white = sky), e.g. "
                                  "join_sky's <out>_matte.png; default: detected")


@tool("prepare_milky_way", "Start an AI decision on how to clean up a Milky Way / night-sky "
      "image before grading. Returns spec_id, gradient strength, star count/size, the "
      "photo stretched and the sky background that gradient removal "
      "would subtract. Decide, then call process_milky_way with the request and plan.",
      PrepareMilkyWayInput, category="astro",
      decision=Decision("Dome and gradient removal (degree, strength), star reduction, "
                        "horizon and the prompt for the grading step.", "milky_way_plan",
                        "remove gradient above 10 %; remove 70 % of a dome above 25 %; "
                        "reduce stars 0.3 when dense; nothing without a sky"))
def prepare_milky_way_tool(inp: PrepareMilkyWayInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.frames import load_frames, requests_root
    from lumora.ai.milky_way import MILKY_WAY_TASK, build_milky_way_request

    img = load_frames([inp.input_path], half_size=True)[0].data
    req = build_milky_way_request(img, inp.prompt,
                                  mask=_sky_mask_arg(inp.mask_path, img.shape[:2]))
    d = external.prepare(MILKY_WAY_TASK, req, requests_root([inp.input_path]), context={
        "input_path": str(Path(inp.input_path).resolve()), "mask_path": inp.mask_path})
    return external.describe(d, include_spec=inp.include_spec)


class ProcessMilkyWayInput(BaseModel):
    input_path: str | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    mask_path: str | None = Field(None, description="Sky mask image (white = sky), e.g. "
                                  "join_sky's <out>_matte.png; default: detected")
    save_layers: bool = False
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("process_milky_way", "Clean up a Milky Way / night-sky image, sky only: remove a "
      "light-pollution dome near the horizon and the sky gradient (light pollution, airglow) "
      "and optionally reduce stars: all alike, or only the faint ones with the plan's "
      "keep_bright_stars (then `star_reduction` reports star size and counts). "
      "Use the optional soft_star_glow plan block for diffusion around bright stars. "
      "The sky comes from the plan's horizon or is detected; "
      "foreground outside the feathered mask is left bit-exact, and with no sky found nothing "
      "is corrected and `warnings` says so. Plan from a prepare_milky_way request, given "
      "directly, from a built-in provider, or the rule fallback. Returns `sky` (source, "
      "sky_pct, corrected_pct), `foreground` (mean change %, chroma shift), `warnings`, a "
      "stretched preview, the state record and `next`: the prepare_edit call that grades the "
      "result with the plan's grading prompt. save_layers also writes <out>_background, "
      "<out>_stars and <out>_mask.png.",
      ProcessMilkyWayInput, category="astro",
      decision=Decision("Dome and gradient removal (degree, strength), star reduction, "
                        "horizon and the prompt for the grading step.", "milky_way_plan",
                        "rule plan"))
def process_milky_way_tool(inp: ProcessMilkyWayInput) -> dict[str, Any]:
    from lumora.ai.frames import load_frames
    from lumora.ai.milky_way import MILKY_WAY_TASK, build_milky_way_request, execute_milky_way
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output

    mask_path = inp.mask_path
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            src = inp.input_path or ctx["input_path"]
            mask_path = mask_path or ctx.get("mask_path")
            img = load_frames([src])[0].data
        else:
            if not inp.input_path:
                raise ValueError("give input_path or a prepared request")
            src = inp.input_path
            img = load_frames([src])[0].data
            req = build_milky_way_request(img, mask=_sky_mask_arg(mask_path, img.shape[:2]))
            plan, by = _decide(MILKY_WAY_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    layers = execute_milky_way(img, plan, _sky_mask_arg(mask_path, img.shape[:2]))
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(layers["result"], out, linear=inp.linear, source=src)),
        "decided_by": by, "plan": plan.model_dump(), **layers["report"]}
    if inp.save_layers:
        from lumora.ai.frames import save_mask

        result["mask_path"] = str(save_mask(layers["mask"], out.with_name(
            f"{out.stem}_mask.png")))
        for name in ("background", "stars"):
            p = out.with_name(f"{out.stem}_{name}{out.suffix}")
            result[f"{name}_path"] = str(write_output(layers[name], p, linear=inp.linear,
                                                      source=src))
    import numpy as np

    from lumora.ai.checks import mask_metrics, region_metrics
    from lumora.core.io import to_display

    groups: dict[str, Any] = {}
    if layers["mask"] is not None and float(np.max(layers["mask"])) > 0:
        groups = {"regions": region_metrics(to_display(layers["result"]), layers["mask"]),
                  "mask": mask_metrics(layers["mask"])}
    result = _with_preview(result, "process_milky_way", layers["result"], out, inp.preview,
                           {"input_path": str(src)}, {"save_layers": inp.save_layers},
                           stretch_default=True, metrics=groups)
    result["next"] = {"tool": "prepare_edit", "input_path": result["output_path"],
                      "prompt": plan.grading_prompt}
    return result


# ---- star separation ------------------------------------------------------------------------

class SeparateStarsInput(BaseModel):
    input_path: str
    output_path: str = Field(..., description="Starless layer")
    stars_path: str | None = Field(None, description="Star layer (default <out>_stars)")
    fwhm_px: float = Field(3.0, ge=1, le=12, description="Typical star size in pixels")
    linear: bool = True


@tool("separate_stars", "Split a night sky into stars and the rest. "
      "Classical white top-hat, no model; starless + stars == input. Use it to look at "
      "or export the layers; to grade the nebula without touching the stars, set "
      "`stars.separate` in the edit instead (prepare_edit/submit_edit), which also gives the "
      "stars their own brightness, saturation and reduction. Returns both paths and the "
      "share of the light in the star layer.", SeparateStarsInput, category="astro")
def separate_stars_tool(inp: SeparateStarsInput) -> dict[str, Any]:
    from lumora.ai.frames import load_frames
    from lumora.core.io import write_output
    from lumora.single.stars import separate_stars

    img = load_frames([inp.input_path])[0].data
    starless, stars = separate_stars(img, inp.fwhm_px)
    out = Path(inp.output_path)
    sp = Path(inp.stars_path) if inp.stars_path else out.with_name(
        f"{out.stem}_stars{out.suffix}")
    total = float(img.sum()) or 1.0
    return {"output_path": str(write_output(starless, out, linear=inp.linear,
                                            source=inp.input_path)),
            "stars_path": str(write_output(stars, sp, linear=inp.linear,
                                           source=inp.input_path)),
            "star_flux_pct": round(100.0 * float(stars.sum()) / total, 3)}


# ---- background extraction --------------------------------------------------------------

class PrepareBackgroundInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    input_path: str
    prompt: str | None = None
    mask_path: str | None = Field(None, description="Sky mask image (white = sky), e.g. "
                                  "process_milky_way's <out>_mask.png; default: detected")


def _sky_mask_arg(path: str | None, shape: tuple[int, int]):
    if path is None:
        return None
    from lumora.ai.frames import read_mask

    return read_mask(Path(path), shape)


@tool("prepare_background", "Start an AI decision on removing the background (light-"
      "pollution domes, gradients, vignetting) from a stacked, stitched or composited "
      "night sky. Returns spec_id, the residual gradient and vignetting estimate, the "
      "image stretched with the sky tinted and the background that "
      "would be subtracted. Decide, then call remove_background with the request and plan.",
      PrepareBackgroundInput, category="astro",
      decision=Decision("Whether and how strongly to remove the background, vignetting to "
                        "divide out, areas never sampled (Milky Way core), smoothness, "
                        "horizon.", "background_plan",
                        "remove above 10 % residual; no vignetting division; nothing "
                        "without a sky"))
def prepare_background_tool(inp: PrepareBackgroundInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.background import BACKGROUND_TASK, build_background_request
    from lumora.ai.frames import load_frames, requests_root

    img = load_frames([inp.input_path], half_size=True)[0].data
    req = build_background_request(img, inp.prompt,
                                   _sky_mask_arg(inp.mask_path, img.shape[:2]))
    d = external.prepare(BACKGROUND_TASK, req, requests_root([inp.input_path]), context={
        "input_path": str(Path(inp.input_path).resolve()),
        "mask_path": str(Path(inp.mask_path).resolve()) if inp.mask_path else None})
    return external.describe(d, include_spec=inp.include_spec)


class RemoveBackgroundInput(BaseModel):
    input_path: str | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    mask_path: str | None = Field(None, description="Sky mask image (white = sky); "
                                  "default: the prepared request's, else detected")
    save_layers: bool = False
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("remove_background", "Remove light pollution and vignetting. Domes and gradients in "
      "the sky of any linear night image (a stack_astro, stitch_panorama or "
      "composite_meteors output): a smooth surface through star-clipped grid samples "
      "(following a dome into a corner; exclusion polygons keep the Milky Way core out), "
      "subtracted, and a cos^4 vignetting term divided out. The foreground and empty "
      "borders come back bit-exact. Plan from a prepare_background request, given directly, "
      "from a built-in provider or the rule fallback. Returns residual_gradient_pct "
      "before/after, the vignetting divided out and warnings. save_layers also writes "
      "<out>_background and <out>_mask.png.",
      RemoveBackgroundInput, category="astro",
      decision=Decision("Whether and how strongly to remove the background, vignetting to "
                        "divide out, areas never sampled, smoothness, horizon.",
                        "background_plan", "rule plan"))
def remove_background_tool(inp: RemoveBackgroundInput) -> dict[str, Any]:
    from lumora.ai.background import BACKGROUND_TASK, build_background_request, execute_background
    from lumora.ai.frames import load_frames
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output

    mask_path = inp.mask_path
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            src = inp.input_path or ctx["input_path"]
            mask_path = mask_path or ctx.get("mask_path")
            img = load_frames([src])[0].data
        else:
            if not inp.input_path:
                raise ValueError("give input_path or a prepared request")
            src = inp.input_path
            img = load_frames([src])[0].data
            req = build_background_request(img, mask=_sky_mask_arg(mask_path, img.shape[:2]))
            plan, by = _decide(BACKGROUND_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    layers = execute_background(img, plan, _sky_mask_arg(mask_path, img.shape[:2]))
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(layers["result"], out, linear=inp.linear, source=src)),
        "decided_by": by, "plan": plan.model_dump(), **layers["report"]}
    if inp.save_layers:
        from lumora.ai.frames import save_mask

        result["mask_path"] = str(save_mask(layers["mask"], out.with_name(
            f"{out.stem}_mask.png")))
        p = out.with_name(f"{out.stem}_background{out.suffix}")
        result["background_path"] = str(write_output(layers["background"], p,
                                                     linear=inp.linear, source=src))
    return _with_preview(result, "remove_background", layers["result"], out, inp.preview,
                         {"input_path": str(src)}, {"save_layers": inp.save_layers},
                         stretch_default=True)


# ---- emission nebulae (H-alpha) ------------------------------------------------------------

class EmissionGuide(BaseModel):
    guide: Literal["none", "file", "survey"] = Field(
        "none", description="Where H-alpha may be boosted: none (the whole sky), file (a "
        "0..1 weight image aligned with the photo) or survey (a HEALPix NESTED Galactic "
        "H-alpha map reprojected with a plate solution; only its shape is used)")
    guide_path: str | None = Field(None, description="guide=file: weight image (PNG/TIFF)")
    survey_path: str | None = Field(
        None, description="guide=survey: .npy or .fits HEALPix map, e.g. NASA LAMBDA "
        "lambda_halpha_fwhm06_0512.fits (Finkbeiner 2003); downloaded by the user")
    plate: dict[str, float] | None = Field(
        None, description="guide=survey: ra_deg, dec_deg, deg_per_px, rotation_deg, cx, cy, "
        "optional k1, norm_px, parity")
    horizon: list[list[float]] | None = Field(
        None, description="Horizon polyline [[x, y], ...] in 0..1; nothing below changes")
    mask_path: str | None = Field(None, description="Sky mask PNG (e.g. process_milky_way's "
                                                    "<out>_mask.png); nothing outside changes")
    exclude_low: float = Field(0.0, ge=0.0, le=0.9, description="Leave this fraction of the "
                               "image height above the horizon alone (lit low cloud, dome)")


class PrepareEmissionInput(EmissionGuide):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    input_path: str
    prompt: str | None = None


def _emission_inputs(g: EmissionGuide, shape: tuple[int, int]):
    """(guide weight | None, guide source, sky mask | None) for an image of `shape`."""
    from lumora.ai.frames import read_mask

    guide = None
    if g.guide == "file":
        if not g.guide_path:
            raise ValueError("guide=file needs guide_path")
        guide = read_mask(Path(g.guide_path), shape)
    elif g.guide == "survey":
        if not (g.survey_path and g.plate):
            raise ValueError("guide=survey needs survey_path and plate")
        from lumora.single.emission import load_survey, survey_guide

        guide = survey_guide(load_survey(g.survey_path), g.plate, shape)
    sky = None
    if g.mask_path:
        sky = read_mask(Path(g.mask_path), shape)
    elif g.horizon:
        from lumora.ai.astro import horizon_to_mask

        h, w = shape
        sky = horizon_to_mask(g.horizon, h, w, feather_px=max(1.0, max(h, w) / 400))
    return guide, g.guide, sky


@tool("prepare_emission_nebulae", "Start an AI decision on whether and how strongly to bring "
      "out faint H-alpha emission nebulae (optional step, off by default). Returns "
      "spec_id, the red-excess SNR inside the guide, the photo "
      "stretched and the denoised red-excess map. Decide, then call enhance_emission_nebulae "
      "with the request and plan.", PrepareEmissionInput, category="astro",
      decision=Decision("H-alpha strength (0 = off .. 8).", "emission_nebulae",
                        "off without a guide or below SNR 3, else 4"))
def prepare_emission_tool(inp: PrepareEmissionInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.emission import EMISSION_TASK, build_emission_request
    from lumora.ai.frames import load_frames, requests_root

    img = load_frames([inp.input_path], half_size=True)[0].data
    guide, source, sky = _emission_inputs(inp, img.shape[:2])
    req = build_emission_request(img, guide, source, sky, inp.exclude_low, inp.prompt)
    ctx = {"input_path": str(Path(inp.input_path).resolve()),
           **inp.model_dump(exclude={"input_path", "prompt"})}
    d = external.prepare(EMISSION_TASK, req, requests_root([inp.input_path]), context=ctx)
    return external.describe(d, include_spec=inp.include_spec)


class EnhanceEmissionInput(EmissionGuide):
    input_path: str | None = None
    output_path: str
    strength: float | None = Field(None, ge=0.0, le=8.0, description="Set by the user: wins "
                                   "over any plan (0 = off)")
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    g_ratio: float = Field(0.10, ge=0.0, le=0.5, description="Green added per unit of red "
                           "(hue: deep red, not magenta)")
    b_ratio: float = Field(0.12, ge=0.0, le=0.5, description="Blue added per unit of red")
    save_layers: bool = False
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("enhance_emission_nebulae", "Optional H-alpha step. Linear sky data, after "
      "process_milky_way and before grading or meteor compositing: boosts the photo's own "
      "red excess over the continuum where the guide says emission exists (no survey pixel "
      "is ever written into the image), inside the sky. Strength from the user (`strength`, "
      "locked), a prepare_emission_nebulae request and plan, a built-in provider, or the "
      "rule (off without a guide). Returns strength, snr, clip_pct per channel, hue_deg of "
      "the boosted region and warnings (past 6.5 or above the SNR the result looks "
      "airbrushed). save_layers also writes <out>_added.", EnhanceEmissionInput,
      category="astro",
      decision=Decision("H-alpha strength (0 = off .. 8).", "emission_nebulae",
                        "off without a guide or below SNR 3, else 4"))
def enhance_emission_tool(inp: EnhanceEmissionInput) -> dict[str, Any]:
    from lumora.ai.emission import EMISSION_TASK, EmissionPlan, build_emission_request
    from lumora.ai.frames import load_frames
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output
    from lumora.single.emission import enhance_emission

    g: EmissionGuide = inp
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            src = inp.input_path or ctx["input_path"]
            g = EmissionGuide.model_validate({k: ctx[k] for k in EmissionGuide.model_fields
                                              if k in ctx})
            img = load_frames([src])[0].data
            guide, source, sky = _emission_inputs(g, img.shape[:2])
        else:
            if not inp.input_path:
                raise ValueError("give input_path or a prepared request")
            src = inp.input_path
            img = load_frames([src])[0].data
            guide, source, sky = _emission_inputs(g, img.shape[:2])
            if inp.strength is not None:
                plan, by = EmissionPlan(strength=inp.strength, reason="user"), "user"
            else:
                req = build_emission_request(img, guide, source, sky, g.exclude_low)
                plan, by = _decide(EMISSION_TASK, req, inp.plan, inp.provider,
                                   inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    if inp.request and inp.strength is not None:  # a user's strength is locked
        plan, by = EmissionPlan(strength=inp.strength, reason="user"), "user"
    out_img, added, rep = enhance_emission(img, plan.strength, guide, sky, inp.g_ratio,
                                           inp.b_ratio, g.exclude_low)
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(out_img, out, linear=inp.linear, source=src)),
        "decided_by": by, "plan": plan.model_dump(), "guide": source, **rep}
    if inp.save_layers:
        p = out.with_name(f"{out.stem}_added{out.suffix}")
        result["added_path"] = str(write_output(added, p, linear=inp.linear, source=src))
    return _with_preview(result, "enhance_emission_nebulae", out_img, out, inp.preview,
                         {"input_path": str(src), "guide": source},
                         {"g_ratio": inp.g_ratio, "b_ratio": inp.b_ratio,
                          "exclude_low": g.exclude_low}, stretch_default=True)


# ---- star trails -------------------------------------------------------------------------

@tool("prepare_star_trails", "Start an AI decision on how to blend a night sequence into "
      "star trails. Returns spec_id, per-frame sky background/stars/streaks, sky motion "
      "against star arc length (dotted trails), a contact sheet and a "
      "plain lighten blend with the detected sky tinted. Decide, then call "
      "stack_star_trails with the request and plan.", PrepareFramesInput, category="astro",
      decision=Decision("Frames to drop, gap filling, levelling, fade (comet look), "
                        "foreground source and horizon.", "star_trails_plan",
                        "drop bright-sky frames; fill gaps when arcs do not join; level; "
                        "median foreground"))
def prepare_star_trails_tool(inp: PrepareFramesInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.frames import requests_root
    from lumora.ai.star_trails import STAR_TRAILS_TASK, build_star_trails_request

    small, meta = _small_sequence(inp.files, max_side=1024)
    req = build_star_trails_request(small, inp.prompt, full_size=_full_size(inp.files[0]),
                                    exif=[m.exif for m in meta])
    d = external.prepare(STAR_TRAILS_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files]})
    return external.describe(d, include_spec=inp.include_spec)


def _full_size(path: str) -> tuple[int, int]:
    from lumora.core.raw import load

    return load(Path(path)).data.shape[:2]


class StackStarTrailsInput(BaseModel):
    device: str | None = None
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    linear: bool = True
    target_degrees: float | None = Field(
        None, gt=0, le=360, description="Wanted trail angle: reports the shooting time it needs")
    sequence_dir: str | None = None
    sequence_format: str = "tif"
    extend_to_degrees: float | None = Field(
        None, gt=0, le=360, description="Only when the person asks for longer trails than were "
        "photographed: also write <output>_extended_<n>deg, labelled as extended")
    preview: PreviewOpts | None = PreviewOpts()


@tool("stack_star_trails", "Blend a night sequence into star trails: sky lighten with gap "
      "filling (copies moved along the measured sky rotation), per-frame sky levelling and "
      "optional fade, foreground from the median / lighten / one frame. Reads each frame "
      "once. Plan from a prepare_star_trails request, given directly, a built-in provider, "
      "or the rule fallback. sequence_dir also writes the growing trails as numbered frames "
      "(.tif linear for grading with render_timelapse, or .jpg). extend_to_degrees also "
      "draws the trails on to a longer angle, as a second file; tell the person that this one "
      "is extended.", StackStarTrailsInput,
      category="astro",
      decision=Decision("Frames to drop, gap filling, levelling, fade (comet look), "
                        "foreground source and horizon.", "star_trails_plan", "rule plan"))
def stack_star_trails_tool(inp: StackStarTrailsInput) -> dict[str, Any]:
    from lumora.accel.device import compute_device
    from lumora.ai.frames import StreamFrames
    from lumora.ai.star_trails import (
        STAR_TRAILS_TASK,
        build_star_trails_request,
        execute_star_trails,
    )
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output
    from lumora.multi.startrail import hours_for_angle, turned_angle

    device = compute_device(inp.device)
    if inp.sequence_format not in ("tif", "jpg"):
        return {"rejected": True, "reason": "sequence_format must be tif or jpg"}
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            files = inp.files or ctx["files"]
            small, meta = _small_sequence(files, max_side=1024)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            files = inp.files
            small, meta = _small_sequence(files, max_side=1024)
            req = build_star_trails_request(small, full_size=_full_size(files[0]),
                                            exif=[m.exif for m in meta])
            plan, by = _decide(STAR_TRAILS_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    on_frame = None
    seq_dir = Path(inp.sequence_dir) if inp.sequence_dir else None
    if seq_dir is not None:
        seq_dir.mkdir(parents=True, exist_ok=True)
        fmt = inp.sequence_format

        def on_frame(i, img):
            write_output(img, seq_dir / f"{i:05d}.{fmt}", linear=fmt == "tif",
                         source=files[i] if i < len(files) else None)

    layers = execute_star_trails(StreamFrames(files), plan, small=small, on_frame=on_frame,
                                 device=device)
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(layers["composite"], out, linear=inp.linear,
                                        source=files[0])),
        "decided_by": by, "plan": plan.model_dump(), "device": device}
    turned = turned_angle([m.exif for i, m in enumerate(meta) if i not in set(plan.exclude)])
    if turned or inp.target_degrees:
        result["turned"] = turned or {}
    if inp.target_degrees:
        result["turned"]["hours_for_target"] = round(hours_for_angle(inp.target_degrees), 2)
    if seq_dir is not None:
        result["sequence_dir"] = str(seq_dir)
    if inp.extend_to_degrees is not None:
        result["extended"] = _extended_trails(inp, files, plan, by, layers)
    return _with_preview(result, "stack_star_trails", layers["composite"], out, inp.preview,
                         {"files": [str(f) for f in files]},
                         {"sequence_format": inp.sequence_format}, stretch_default=True)


def _extended_trails(inp: StackStarTrailsInput, files: list[str], plan, by: str, layers
                     ) -> dict[str, Any]:
    """The second picture of stack_star_trails, longer than photographed, or why not."""
    from lumora.ai.frames import StreamFrames
    from lumora.core.exif import read_exif
    from lumora.core.export import Credit
    from lumora.core.io import write_output
    from lumora.multi.sky_turn import SkyTurnError
    from lumora.multi.trail_extend import capture_seconds, extend_star_trails, focal_guesses

    kept = [f for i, f in enumerate(files) if i not in set(plan.exclude)]
    exif = [read_exif(Path(f)) for f in kept]
    ground = layers["ground"]
    try:
        img, report = extend_star_trails(
            StreamFrames(kept), capture_seconds(exif), inp.extend_to_degrees,
            layers["sky_mask"], ground,
            focal_guesses(exif[0].get("focal_length"), max(ground.shape[:2])),
            exif[-1].get("exposure_time") or 0.0)
    except SkyTurnError as e:
        return {"rejected": True, "reason": str(e)}
    out = Path(inp.output_path)
    out = out.with_name(f"{out.stem}_extended_{inp.extend_to_degrees:g}deg{out.suffix}")
    path = write_output(img, out, linear=inp.linear, source=files[0],
                        credit=Credit(note=report["label"]))
    return _with_preview({"output_path": str(path), **report, "decided_by": by},
                         "stack_star_trails", img, out, inp.preview,
                         {"files": [str(f) for f in files]},
                         {"extend_to_degrees": inp.extend_to_degrees, "label": report["label"],
                          "plan": plan.model_dump()}, stretch_default=True)


class DetectMeteorsInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str]
    shower: str | None = Field(None, description="Shower name or IMO code (geminids, GEM); "
                               "default: the one active at the capture time")
    max_side: int | None = Field(
        None, description="Detect on frames downscaled to this size; default (null) is full "
                          "resolution, which finds faint, short meteors a downscale loses")
    sensitivity: float = 5.0
    background_path: str | None = Field(
        None, description="Background image (e.g. the stack) to detect against; needed for "
                          "a single frame, optional otherwise")
    horizon_margin: float = Field(0.03, ge=0.0, le=0.2,
                                  description="Widen the sky mask by this fraction of the "
                                              "height for detection only")
    device: str | None = Field(None, description="auto / cpu / cuda / mps; defaults to "
                               "LUMORA_DEVICE or auto (CUDA if available, otherwise CPU)")
    plate_solve: bool = Field(False, description="Plate-solve a sky-only stack (ASTAP or "
                              "astrometry.net, installed by the user) to place the radiant "
                              "and measure each streak's radiant_offset_deg")
    solver: str | None = Field(None, description="astap or astrometry; default: the first "
                               "installed")
    wcs_path: str | None = Field(None, description="A .wcs file from your own plate solve "
                                 "of this frame (instead of plate_solve)")
    fov_deg: float | None = Field(None, gt=0, description="Field width hint for the solver")
    capture_time: str | None = Field(None, description="UTC capture time (ISO 8601) when "
                                     "EXIF has none; picks the shower and its radiant drift")
    frame_masks: list[FrameMask] | None = _frame_mask_field()


@tool("detect_meteors", "Find streaks (meteors, planes, satellites, noise) in a night-sky "
      "sequence of any length (a single frame needs background_path) and prepare a review: "
      "returns candidates, measurements, spec_id and up to two numbered crop sheets. "
      "Numeric hints replace obvious aircraft and satellite crops. See `detection` (noise, "
      "candidates per pass). Detection runs at full resolution, tile by tile. Label each "
      "candidate, then call prepare_meteor_composite (or composite_meteors) with this "
      "request and your review.", DetectMeteorsInput, category="astro",
      decision=Decision("What each streak is: meteor, plane, satellite or noise.",
                        "meteor_review", "length/straightness/frames/blink rules"))
def detect_meteors_tool(inp: DetectMeteorsInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.frames import requests_root, save_mask
    from lumora.ai.meteor import MAX_PER_REQUEST, METEOR_REVIEW, MeteorReviewRequest
    from lumora.multi.meteors import detect_in_files, meteor_device, to_candidates

    device = meteor_device(inp.device)  # validate before reading any frame
    det = detect_in_files(inp.files, max_side=inp.max_side, sensitivity=inp.sensitivity,
                          background_path=inp.background_path,
                          horizon_margin=inp.horizon_margin, device=device)
    frames, thumbs, mask, report, scale = (det.frames, det.thumbs, det.sky_mask, det.report,
                                           det.scale)
    h, w = det.shape
    streaks = det.streaks
    masked_out: list[str] = []
    if inp.frame_masks:
        from lumora.multi.frame_checks import frame_masks

        th, tw = thumbs[0].shape[:2]
        hidden = frame_masks(inp.frame_masks, len(frames), (th, tw))

        def is_hidden(s) -> bool:
            m = hidden.get(s.frame)
            if m is None:
                return False
            cx, cy = s.center  # detection pixels -> thumbnail pixels
            return bool(m[min(th - 1, int(cy / scale / h * th)),
                          min(tw - 1, int(cx / scale / w * tw))])

        masked_out = [s.id for s in streaks if is_hidden(s)]
        streaks = [s for s in streaks if s.id not in set(masked_out)]
    total = len(streaks)
    streaks = sorted(streaks, key=lambda s: -(s.peak * s.length_px))[:MAX_PER_REQUEST]
    streaks.sort(key=lambda s: (s.frame, s.x0))
    req = MeteorReviewRequest(candidates=to_candidates(streaks, frames), shower=inp.shower)
    radiant = None
    if inp.plate_solve or inp.wcs_path:
        radiant = _shower_radiant(inp, thumbs, mask, streaks, scale, (h, w))
        for c, fit in zip(req.candidates, radiant.pop("fits"), strict=True):
            if fit is not None:
                c.radiant_offset_deg, c.direction_ok = fit.offset_deg, fit.direction_ok
        req.shower = req.shower or radiant.get("shower")
    full_streaks = [s.scaled(1 / scale).to_dict() for s in streaks]
    d = external.prepare(METEOR_REVIEW, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "streaks": full_streaks,
        "sky_mask": "sky_mask.png"})
    save_mask(mask, d / "sky_mask.png")
    info = external.describe(d, include_spec=inp.include_spec)
    info["candidates"] = [{**{k: s[k] for k in ("id", "frame", "length_px", "frames_present",
                                                 "straightness")},
                           "radiant_offset_deg": c.radiant_offset_deg,
                           "direction_ok": c.direction_ok}
                          for s, c in zip(full_streaks, req.candidates, strict=True)]
    info["detected"] = total
    if inp.frame_masks:
        info["masked_out"] = masked_out
    info["detection"] = {**report, "scale": round(scale, 5)}
    info["radiant"] = radiant
    return info


def _shower_radiant(inp: DetectMeteorsInput, thumbs, mask, streaks, scale: float,
                    full_shape: tuple[int, int]) -> dict[str, Any]:
    """Place the shower radiant (plate solution or WCS file; else where the streak lines
    meet) and measure each streak against it. Returns the report plus 'fits'."""
    from datetime import datetime

    import numpy as np

    from lumora.core.exif import read_exif
    from lumora.core.wcs import Wcs
    from lumora.engines.platesolve import pick_solver, solve_image
    from lumora.multi.radiant import (
        active_showers,
        find_shower,
        line_radiant,
        offset_px,
        radiant_at,
        radiant_offset,
    )

    warnings: list[str] = []
    when = None
    if inp.capture_time:
        when = datetime.fromisoformat(inp.capture_time)
    else:
        when = read_exif(Path(inp.files[0])).get("captured_at")
        if when is not None:
            warnings.append("capture time from EXIF (camera clock, time zone unknown)")
    shower = find_shower(inp.shower) if inp.shower else None
    if shower is None and when is not None:
        active = active_showers(when)
        shower = active[0] if active else None
    if shower is None:
        warnings.append("no shower: give `shower` or a capture time inside a shower's "
                        "activity")
    dw = round(full_shape[1] * scale)  # detection width: streaks are in these pixels
    wcs, source = None, None
    try:
        if inp.wcs_path:
            w = Wcs.read(inp.wcs_path)
            wcs, source = w.scaled(dw / w.width), "wcs_file"
        else:
            solver = pick_solver(inp.solver)
            wcs, err = solve_image(np.median(np.stack(thumbs), axis=0), solver, mask,
                                   inp.fov_deg)
            if wcs is not None:
                wcs, source = wcs.scaled(dw / wcs.width), "plate_solve"
            if err:
                warnings.append(err)
    except (OSError, ValueError) as e:
        warnings.append(f"WCS unusable: {e}")
    segs = [(s.x0, s.y0, s.x1, s.y1) for s in streaks]
    out: dict[str, Any] = {"shower": shower.code if shower else None, "source": None,
                           "warnings": warnings}
    if wcs is not None and shower is not None:
        ra, dec = radiant_at(shower, when)
        x, y, front = wcs.world_to_pixel(ra, dec)
        out.update(source=source, ra=round(ra, 3), dec=round(dec, 3),
                   in_front=bool(front))
        if front:
            out.update(x=round(float(x) / scale, 1), y=round(float(y) / scale, 1))
        out["fits"] = [radiant_offset(wcs, s, (ra, dec)) for s in segs]
        return out
    pt = line_radiant(segs)
    if pt is None:
        warnings.append("radiant unknown: fewer than 3 streaks point back to one place")
        out["fits"] = [None] * len(segs)
        return out
    warnings.append("using the radiant where the streak lines meet (image plane, less "
                    "exact than a plate solution)")
    out.update(source="lines", x=round(pt[0] / scale, 1), y=round(pt[1] / scale, 1))
    out["fits"] = [offset_px(s, pt) for s in segs]
    return out


def _review_and_streaks(review_request: str, review: dict[str, Any] | None):
    """Validated (or rule) meteor review plus the detection context of a review request."""
    from lumora.ai import external
    from lumora.multi.meteors import Streak

    task, req, ctx = external.load(review_request)
    if review is None:
        verdicts, by = task.fallback(req), "rule"
    else:
        _, _, verdicts, ctx = external.submit(review_request, review)
        by = None
    streaks = [Streak(**s) for s in ctx["streaks"]]
    ctx = {**ctx, "measured": list(req.candidates)}
    return verdicts, by, streaks, ctx


def _filters_field():
    return Field(None, description="Your filter values (locked: a plan cannot change them): "
                 "shower_only, radiant_tolerance_deg, min_length_px, min_snr, max_count, "
                 "exclude_labels")


class PrepareCompositeInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    review_request: str
    review: dict[str, Any] | None = None
    base_path: str
    prompt: str | None = None
    filters: CompositeFilters | None = _filters_field()
    lens: LensInput | None = Field(None, description=LENS_FIELD)


@tool("prepare_meteor_composite", "After reviewing a detect_meteors request: validate the "
      "review and prepare the composite decision. Returns spec_id, the reviewed "
      "candidates and an overview of the base image with every streak numbered. Decide, "
      "then call composite_meteors with this request and plan.", PrepareCompositeInput,
      category="astro",
      decision=Decision("Which meteors to composite, blend mode, brightness and sky "
                        "registration.",
                        "meteor_composite_plan", "all meteors reviewed with confidence >= "
                                                 "0.5, lighten, brightness 1; wide-angle "
                                                 "registration when the rigid one misses "
                                                 "the corners by 1 px"))
def prepare_meteor_composite_tool(inp: PrepareCompositeInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.meteor_composite import COMPOSITE_TASK, build_composite_request
    from lumora.core.raw import load

    verdicts, by, streaks, ctx = _review_and_streaks(inp.review_request, inp.review)
    base = load(Path(inp.base_path)).data
    user = inp.filters.model_dump(exclude_none=True) if inp.filters else {}
    req = build_composite_request(base, streaks, verdicts, inp.prompt, ctx["measured"], user,
                                  **_composite_sky(inp.review_request, ctx, base, inp.lens))
    d = external.prepare(COMPOSITE_TASK, req, Path(inp.review_request).parent, context={
        "review_request": str(Path(inp.review_request).resolve()),
        "base_path": str(Path(inp.base_path).resolve()), "review_by": by or "external",
        "filters": user, "lens": inp.lens.model_dump() if inp.lens else None})
    return external.describe(d, include_spec=inp.include_spec)


def _composite_sky(review_request: str, det: dict[str, Any], base, spec: LensInput | None
                   ) -> dict[str, Any]:
    """What registering meteor frames to the base needs: the frames (loaded on demand), the
    sky mask and the lens."""
    from lumora.ai.frames import LazyFrames, read_mask
    from lumora.core.exif import read_exif

    return {"frames": LazyFrames(det["files"]),
            "sky_mask": read_mask(Path(review_request) / det["sky_mask"], base.shape[:2]),
            "lens": _lens(spec, read_exif(Path(det["files"][0])), base.shape[:2])}


class CompositeMeteorsInput(BaseModel):
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    review_request: str | None = None
    review: dict[str, Any] | None = None
    base_path: str | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    meteor_gains: dict[str, float] | None = Field(
        None, description="Per-meteor brightness the photographer set by hand (id -> gain, "
                          "0..4, 1 = as captured). Only from the user, never from a plan; "
                          "it replaces the plan's global brightness for that meteor.")
    filters: CompositeFilters | None = _filters_field()
    include_ids: list[str] = Field([], description="Candidates to composite whatever the "
                                   "plan and filters say")
    exclude_ids: list[str] = Field([], description="Candidates never to composite")
    lens: LensInput | None = Field(None, description=LENS_FIELD)
    linear: bool = True
    layers_path: str | None = Field(None, description="Also write a layered 16-bit .psd: the "
                                    "base and every meteor on its own layer")
    preview: PreviewOpts | None = PreviewOpts()


@tool("composite_meteors", "Blend the chosen meteors onto a base image (usually the "
      "stack_astro result), each registered to it on the stars, from its own frame's "
      "pixels at the brightness it was captured with (frames normalised to the base "
      "exposure). Plan from a "
      "prepare_meteor_composite request, or from review_request (+ review, else rules) and "
      "base_path with a direct plan, a built-in provider or the rule fallback. Returns "
      "per-meteor photometry: measured flux, flux in the output and whether the ratio "
      "between meteors was kept. Filters (shower members only, minimum length and snr, "
      "labels, brightest N) narrow the plan's choice; your filter values are locked, and "
      "every dropped meteor is listed with its reason. `registration`: star offsets in px "
      "when the plan registers through the lens (wide).",
      CompositeMeteorsInput, category="astro",
      decision=Decision("Which meteors to composite, blend mode, brightness and sky "
                        "registration.", "meteor_composite_plan", "rule plan"))
def composite_meteors_tool(inp: CompositeMeteorsInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.meteor_composite import COMPOSITE_TASK, build_composite_request, select_meteors
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output
    from lumora.core.raw import load
    from lumora.multi.meteor_filters import effective_filters
    from lumora.multi.meteors import composite_meteors_report

    user = inp.filters
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            review_request, base_path = ctx["review_request"], ctx["base_path"]
            _, _, streaks, det = _review_and_streaks(review_request, None)
            base = load(Path(base_path)).data
            req = external.load(inp.request)[1]
            if user is None and ctx.get("filters"):
                user = CompositeFilters.model_validate(ctx["filters"])
            spec = inp.lens or (LensInput(**ctx["lens"]) if ctx.get("lens") else None)
            sky = _composite_sky(review_request, det, base, spec)
        else:
            if not (inp.review_request and inp.base_path):
                raise ValueError("give a prepared request, or review_request and base_path")
            review_request, base_path = inp.review_request, inp.base_path
            verdicts, _, streaks, det = _review_and_streaks(review_request, inp.review)
            base = load(Path(base_path)).data
            sky = _composite_sky(review_request, det, base, inp.lens)
            req = build_composite_request(
                base, streaks, verdicts, measured=det["measured"],
                locked_filters=user.model_dump(exclude_none=True) if user else None, **sky)
            plan, by = _decide(COMPOSITE_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    filters, locked = effective_filters(plan.filters, user)
    include, dropped, warnings = select_meteors(plan.include, req.candidates, filters,
                                                inp.include_ids, inp.exclude_ids)
    rows: list[dict[str, Any]] = []
    cuts: list[Any] = []

    def keep(name, top, left, pixels, m):
        from lumora.core.psd import PsdLayer

        cuts.append(PsdLayer(name, pixels, m, top, left, group="Meteors"))

    if inp.layers_path and Path(inp.layers_path).suffix.lower() != ".psd":
        return {"rejected": True, "reason": "layers_path must end in .psd"}
    try:
        out, report = composite_meteors_report(
            base, sky["frames"], streaks, sky["sky_mask"], include=include, blend=plan.blend,
            brightness=plan.brightness, overrides=inp.meteor_gains,
            on_layer=keep if inp.layers_path else None,
            registration=plan.registration, lens=sky["lens"], registered=rows)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
    path = write_output(out, Path(inp.output_path), linear=inp.linear, source=base_path)
    result = {"output_path": str(path), "decided_by": by, "plan": plan.model_dump(),
              "included": include, "dropped": dropped, "filters": filters,
              "locked_filters": locked, "warnings": warnings,
              "meteor_gains": dict(inp.meteor_gains or {}),
              "meteors": [m.to_dict() for m in report]}
    if rows:
        from lumora.multi.skywarp import summary

        result["registration"] = summary(rows)
    if inp.layers_path:
        from lumora.core.psd import PsdLayer, write_layered_psd

        dst = Path(inp.layers_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            result["layers_path"] = str(write_layered_psd(
                [PsdLayer("Base", base), *cuts], dst, out, source=base_path))
        except (RuntimeError, ValueError) as e:
            warnings.append(f"no layered file: {e}")
    return _with_preview(result, "composite_meteors", out, path, inp.preview,
                         {"review_request": str(review_request),
                          "base_path": str(base_path)},
                         {"meteor_gains": dict(inp.meteor_gains or {}),
                          "filters": user.model_dump(exclude_none=True) if user else {},
                          "include_ids": inp.include_ids, "exclude_ids": inp.exclude_ids},
                         stretch_default=True)


class PrepareTimelapseInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str]
    exposures_ev: list[float] | None = None
    prompt: str | None = None


def _sequence_ev(frames, given: list[float] | None) -> list[float] | None:
    if given is not None:
        return given
    evs = [f.exposure_value() for f in frames]
    return [float(e) for e in evs] if all(e is not None for e in evs) else None


def _small_sequence(files: list[str], max_side: int = 512):
    """Downscaled frames plus metadata-only Frame objects (pixels dropped) for EXIF."""
    from lumora.ai.frames import downscale
    from lumora.core.image import Frame
    from lumora.core.raw import load

    small, meta = [], []
    for f in files:
        fr = load(Path(f), half_size=True)
        small.append(downscale(fr.data, max_side))
        meta.append(Frame(data=small[-1], path=fr.path, exif=fr.exif))
    return small, meta


@tool("prepare_timelapse", "Start an AI plan for a timelapse sequence. Returns spec_id, "
      "measurements (exposure steps, EV range, camera jitter, brightness curves), a "
      "contact sheet of sampled frames and a brightness/exposure chart. Decide, "
      "then call plan_timelapse with the request and plan.", PrepareTimelapseInput,
      category="timelapse",
      decision=Decision("Keyframes and range prompts, how much of the day-to-night change "
                        "to keep, deflicker window, stabilisation.", "timelapse_plan",
                        "even keyframes; keep half of a holy-grail ramp; stabilise on "
                        "jitter"))
def prepare_timelapse_tool(inp: PrepareTimelapseInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.frames import requests_root
    from lumora.ai.timelapse import TIMELAPSE_TASK, build_timelapse_request
    from lumora.timelapse.exposure import as_shot_whites

    small, meta = _small_sequence(inp.files)
    ev = _sequence_ev(meta, inp.exposures_ev)
    req = build_timelapse_request(small, ev, inp.prompt,
                                  whites=as_shot_whites([m.exif for m in meta]))
    d = external.prepare(TIMELAPSE_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "ev": ev})
    return external.describe(d, include_spec=inp.include_spec)


class PlanTimelapseInput(BaseModel):
    request: str
    plan: dict[str, Any]


@tool("plan_timelapse", "Submit the plan for a prepare_timelapse request. Lumora validates "
      "and stores it, and returns the keyframe files with their grading prompts: grade each "
      "with prepare_edit/submit_edit (prompt null = base grade), then call render_timelapse "
      "with the same request.", PlanTimelapseInput, category="timelapse")
def plan_timelapse_tool(inp: PlanTimelapseInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.task import TaskError
    from lumora.ai.timelapse import keyframe_prompts

    try:
        _, _, plan, ctx = external.submit(inp.request, inp.plan)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    files = ctx["files"]
    return {"plan": plan.model_dump(), "keyframes": [
        {"index": k, "file": files[k], "prompt": p} for k, p in keyframe_prompts(plan).items()]}


class RenderTimelapseInput(BaseModel):
    device: str | None = None
    output_dir: str
    files: list[str] | None = None
    request: str | None = None
    plan: dict[str, Any] | None = None
    exposures_ev: list[float] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    format: str = "tif"
    max_side: int | None = None
    video_path: str | None = None
    preset: str = "h265-4k"
    fps: float = 25
    preview: PreviewOpts | None = PreviewOpts()


@tool("render_timelapse", "Render every frame of a timelapse: keyframe grades from each "
      "keyframe's edit history interpolated in between, exposure smoothing (deflicker / "
      "holy grail) and optional stabilisation, written as numbered .tif (16-bit) or .jpg "
      "frames; video_path also encodes them with ffmpeg. Plan from a prepare_timelapse "
      "request (its stored answer, or plan), given directly, a built-in provider, or the "
      "rule fallback.", RenderTimelapseInput, category="timelapse",
      decision=Decision("Keyframes, brightness ramp, deflicker window, stabilisation.",
                        "timelapse_plan", "rule plan"))
def render_timelapse_tool(inp: RenderTimelapseInput) -> dict[str, Any]:
    import json

    import numpy as np

    from lumora.accel.render_context import RenderContext
    from lumora.ai import external
    from lumora.ai.frames import downscale
    from lumora.ai.session import EditSession
    from lumora.ai.task import TaskError
    from lumora.ai.timelapse import (
        TIMELAPSE_TASK,
        TimelapsePlan,
        build_timelapse_request,
        check_chart_jpeg,
    )
    from lumora.core.io import to_display, write_output
    from lumora.core.raw import load
    from lumora.single.render import render
    from lumora.timelapse import exposure as ex
    from lumora.timelapse.deflicker import frame_brightness
    from lumora.timelapse.holygrail import exposure_gains
    from lumora.timelapse.keyframes import Keyframe, propagate
    from lumora.timelapse.stabilise import corrections, estimate_shifts

    ctx_render = RenderContext(inp.device)
    if inp.format not in ("tif", "jpg"):
        return {"rejected": True, "reason": "format must be tif or jpg"}
    try:
        if inp.request:
            answer = Path(inp.request) / "answer.json"
            if inp.plan is None and answer.exists():
                _, _, ctx = external.load(inp.request)
                plan = TimelapsePlan.model_validate_json(answer.read_text(encoding="utf-8"))
                by = inp.decided_by
            else:
                plan, by, ctx = _from_request(inp.request, inp.plan)
                by = by or inp.decided_by
            files, ev = inp.files or ctx["files"], inp.exposures_ev or ctx.get("ev")
            small, meta = _small_sequence(files)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            files = inp.files
            small, meta = _small_sequence(files)
            ev = _sequence_ev(meta, inp.exposures_ev)
            req = build_timelapse_request(small, ev, device=ctx_render,
                                          whites=ex.as_shot_whites([m.exif for m in meta]))
            plan, by = _decide(TIMELAPSE_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    n = len(files)
    area = ex.reference_mask(small[0].shape[:2], plan.reference_area) \
        if plan.reference_area else None
    bright = ex.steady_brightness(small, area) if plan.ignore_passing_lights \
        else frame_brightness(small, area, device=ctx_render)
    gains = exposure_gains(bright, None if ev is None else ex.checked_ev(bright, ev)[0],
                           plan.deflicker_window, plan.keep_brightness_change,
                           ex.highlight_level(small) if plan.limit_corrections else None)
    edits = {k: EditSession.open(Path(files[k])).current() for k in plan.keyframes}
    if plan.smooth_white_balance:
        whites = ex.as_shot_whites([m.exif for m in meta])
        edits = {k: ex.with_white(p, whites[k]) for k, p in edits.items()}
    params = propagate([Keyframe(k, p) for k, p in edits.items()], n)
    shifts = None
    if plan.stabilise:
        shifts = corrections(estimate_shifts(small), plan.deflicker_window)
    out_dir = Path(inp.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(set(plan.keyframes))
    key_views: list = []
    looks: list = []
    burnt, black, brightest = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, f in enumerate(files):
        fr = load(Path(f))
        img = downscale(fr.data, inp.max_side) if inp.max_side else fr.data
        shift = shifts[i] * (img.shape[1] / small[i].shape[1]) if shifts is not None else None
        p = params[i]
        p = p.model_copy(update={"tone": p.tone.model_copy(
            update={"exposure_ev": p.tone.exposure_ev + float(gains[i])})})
        rendered = render(img, p, meta=fr.exif, device=ctx_render, shift=shift)
        write_output(rendered, out_dir / f"{i:05d}.{inp.format}", linear=False, source=f)
        look = downscale(rendered, 512)
        looks.append(downscale(look, 256))  # long sequences: keep little per frame
        shown = to_display(look)
        burnt[i], black[i] = ex.burnt_share(shown, 0.996), ex.black_share(shown)
        brightest[i] = np.percentile(shown.max(axis=2), 99.9)
        if inp.preview is not None and i in keys:
            key_views.append(downscale(rendered, inp.preview.max_side))
    result: dict[str, Any] = {"frames": n, "output_dir": str(out_dir), "decided_by": by,
                              "device": ctx_render.device if ctx_render.backend else "cpu",
                              "plan": json.loads(plan.model_dump_json())}
    before = ex.steady_brightness(small, area)
    after = ex.steady_brightness(looks, None if area is None else ex.reference_mask(
        looks[0].shape[:2], plan.reference_area))
    check = ex.exposure_check(before, after, np.array([ex.burnt_share(s) for s in small]),
                              burnt, black, brightest)
    chart, data = out_dir / "exposure_check.jpg", out_dir / "exposure_check.json"
    chart.write_bytes(check_chart_jpeg(before, after))
    data.write_text(json.dumps({
        "before_log2": before.round(4).tolist(), "after_log2": after.round(4).tolist(),
        "gain_ev": np.round(gains, 4).tolist(), "burnt_out": burnt.round(5).tolist(),
        "black": black.round(5).tolist()}), encoding="utf-8")
    result["exposure"] = {**check, "chart_path": str(chart), "data_path": str(data)}
    if key_views:
        from lumora.ai.frames import contact_sheet

        cols = int(np.ceil(np.sqrt(len(key_views))))
        jpg, _ = contact_sheet(key_views, [f"key {k}" for k in keys],
                               tile=max(64, inp.preview.max_side // cols))
        pv = out_dir / "preview.jpg"
        pv.write_bytes(jpg)
        result["preview_path"] = str(pv)
        result["images"] = [str(pv)]
    result["state"] = _state("render_timelapse",
                             {"files": [str(f) for f in files], "exposures_ev": ev},
                             {"format": inp.format, "max_side": inp.max_side}, by,
                             result["plan"], {"output_dir": str(out_dir)})
    if inp.video_path:
        from lumora.timelapse.render import encode, probe

        try:
            result["video_path"] = str(encode(str(out_dir / f"%05d.{inp.format}"),
                                              Path(inp.video_path), inp.fps, inp.preset))
            result["video"] = probe(Path(result["video_path"]))
        except (RuntimeError, ValueError, OSError) as e:
            result["video_error"] = str(e)
    return result


# ---- tools kept in their own modules ---------------------------------------------------------
from lumora.agent import (  # noqa: E402, F401
    tools_blend,
    tools_cull,
    tools_export,
    tools_lens,
    tools_masks,
    tools_pipeline,
    tools_review,
    tools_sky_join,
)
