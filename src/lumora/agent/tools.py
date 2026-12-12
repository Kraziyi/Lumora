"""Tool registry: every Lumora capability as one JSON-in / JSON-out tool.

Tools take and return JSON-serialisable values only (paths, params, scores, stats), so the
same registry serves Python callers, the `lumora tool` CLI (Claude in a chat drives Lumora
through it) and MCP clients (`lumora mcp`).

Each tool states its category and, when the tool involves a judgement call, its AI decision
point: what has to be decided, which AI task (lumora.ai.task) answers it if there is one,
and the deterministic rule used when no model is involved. Tools themselves never call a
model; the brain lives outside (see docs/orchestration.md and docs/tools.md).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

CATEGORIES = {
    "meta": "Discover tools and AI tasks",
    "project": "Projects and groups of files",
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

    def __call__(self, raw: dict[str, Any]) -> Any:
        return self.fn(self.input_model.model_validate(raw))


REGISTRY: dict[str, Tool] = {}


def tool(name: str, description: str, input_model: type[BaseModel], *,
         category: str = "single", decision: Decision | None = None,
         destructive: bool = False):
    if category not in CATEGORIES:
        raise ValueError(f"unknown tool category {category!r}")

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
    try:
        inp = REGISTRY[name].input_model.model_validate(args)
    except ValidationError as e:
        raise ValueError(f"invalid arguments for {name}: {e}") from e
    return REGISTRY[name].fn(inp)


# ---- built-in tools -------------------------------------------------------------------
from lumora.core.params import EditParams  # noqa: E402


class AdjustInput(BaseModel):
    group_id: str
    params: EditParams
    reason: str


@tool("adjust_group", "Replace the edit parameters of a group (undoable). "
      "Use for any tonal, color, local-mask or film-look change.", AdjustInput,
      category="project",
      decision=Decision("The edit parameters of the group.", "grading", "auto_tone"))
def adjust_group(inp: AdjustInput) -> dict[str, Any]:
    raise NotImplementedError("phase 3: load project, push EditStep, re-render preview")


class ListInput(BaseModel):
    project_root: str


@tool("list_groups", "List groups in a project with kind, file count and current params.",
      ListInput, category="project")
def list_groups(inp: ListInput) -> list[dict[str, Any]]:
    from pathlib import Path

    from lumora.core.project import Project

    proj = Project.open(Path(inp.project_root))
    return [{"id": g.id, "kind": g.kind, "files": len(g.files),
             "params": g.current().model_dump()} for g in proj.groups]


class RenderInput(BaseModel):
    input_path: str
    params: EditParams
    output_path: str
    max_side: int | None = None


@tool("render_image", "Render edit parameters onto a RAW/TIFF/JPEG and write a new file "
      "(.tif = 16-bit, .jpg/.png = 8-bit preview). Never overwrites the source.", RenderInput)
def render_image(inp: RenderInput) -> dict[str, Any]:
    from lumora.single.pipeline import render_file

    out = render_file(inp.input_path, inp.params, inp.output_path, max_side=inp.max_side)
    return {"output_path": str(out)}


class BakeLutInput(BaseModel):
    params: EditParams
    output_path: str
    size: int = 33


@tool("export_look_lut", "Bake the pointwise colour part of edit parameters (white balance, "
      "tone, curve, HSL, grading, film/LUT) into a .cube LUT for other apps.", BakeLutInput,
      category="export")
def export_look_lut(inp: BakeLutInput) -> dict[str, Any]:
    from lumora.single.pipeline import bake_look

    return {"output_path": str(bake_look(inp.params, inp.output_path, inp.size))}


class NoInput(BaseModel):
    pass


@tool("list_film_stocks", "List built-in film simulation ids for FilmParams.stock.", NoInput,
      category="meta")
def list_film_stocks(inp: NoInput) -> list[str]:
    from lumora.single.film import STOCKS

    return sorted(STOCKS)


class PrepareEditInput(BaseModel):
    input_path: str
    prompt: str | None = None
    genre_hint: str | None = None
    from_node: str | None = Field(None, description="Continue from this state, not HEAD")
    kind: Literal["edit", "variants"] = "edit"
    n_variants: int = Field(3, ge=2, le=4)


@tool("prepare_edit", "Start one turn of an AI edit of a photo. Returns the instructions, "
      "the edit path so far (including the photographer's own changes and locked fields), "
      "the answer schema and previews (current state, starting point). Look, decide (scene, "
      "issues, look; follow the prompt), then call submit_edit with a lumora.answer/2 "
      "envelope (a plan, optionally in stages; 2-4 variants; or one clarifying question) or "
      "a bare plan. Without a prompt on a fresh photo this asks for a base grade. from_node "
      "branches from an earlier state.", PrepareEditInput,
      category="ai",
      decision=Decision("How to edit this photo (scene, issues, look, prompt).", "grading",
                        "auto_tone + rule-based grade"))
def prepare_edit_tool(inp: PrepareEditInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.edit import prepare_edit
    from lumora.ai.session import EditSession

    if inp.from_node is None and inp.kind == "edit":
        return external.describe(prepare_edit(inp.input_path, inp.prompt, inp.genre_hint))
    s = EditSession.open(inp.input_path)
    return external.describe(s.prepare(inp.prompt, inp.kind, inp.from_node, inp.n_variants,
                                       inp.genre_hint))


class SubmitEditInput(BaseModel):
    request: str
    plan: dict[str, Any]
    output_path: str | None = None
    decided_by: str = "external-agent"
    strength: float = 1.0


@tool("submit_edit", "Submit the answer for a prepare_edit request. Lumora validates it "
      "(rejected answers return the reason, so fix and resubmit), adds the new states to the "
      "photo's edit tree (one per stage or variant), returns their previews and a before/"
      "after image, and renders output_path if given.", SubmitEditInput,
      category="ai")
def submit_edit_tool(inp: SubmitEditInput) -> dict[str, Any]:
    from lumora.ai.edit import submit_edit
    from lumora.ai.task import TaskError

    try:
        return submit_edit(inp.request, inp.plan, inp.decided_by, inp.output_path, inp.strength)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


class AutoEditInput(BaseModel):
    input_path: str
    prompt: str | None = None
    provider: str | None = None
    output_path: str | None = None
    strength: float = 1.0


@tool("auto_edit", "Let Lumora's built-in model provider chain (rule-based grade as fallback) "
      "edit a photo without you deciding. Records the step in the edit history.",
      AutoEditInput, category="ai",
      decision=Decision("How to edit this photo, by a built-in provider.", "grading",
                        "auto_tone + rule-based grade"))
def auto_edit_tool(inp: AutoEditInput) -> dict[str, Any]:
    from lumora.ai.edit import edit_with_providers

    return edit_with_providers(inp.input_path, inp.prompt, inp.provider, inp.output_path,
                               inp.strength)


class ImageInput(BaseModel):
    input_path: str


@tool("edit_history", "The states from the start of a photo's edit to HEAD: who made each "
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


@tool("taste_notes", "Read the photographer's taste notes for a photo folder, or add one. Every "
      "AI edit turn in that folder sees the newest notes; ratings add to them automatically.",
      TasteInput, category="ai")
def taste_notes_tool(inp: TasteInput) -> dict[str, Any]:
    from lumora.ai.session import add_taste, read_taste

    if inp.add:
        add_taste(inp.folder, inp.add, source="by hand")
    return {"notes": read_taste(inp.folder)}


class PreviewInput(BaseModel):
    input_path: str
    node: str | None = Field(None, description="State to show (default HEAD)")
    max_side: int = Field(1024, ge=128, le=4096)


@tool("edit_preview", "Show a state of a photo's edit (default HEAD) as an image.",
      PreviewInput, category="ai")
def edit_preview_tool(inp: PreviewInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        return {"node": inp.node or s.state.head,
                "images": [str(s.preview(inp.node, inp.max_side))]}
    except KeyError as e:
        return {"rejected": True, "reason": str(e)}


class RenderEditInput(BaseModel):
    input_path: str
    output_path: str
    node: str | None = Field(None, description="State to render (default HEAD)")
    max_side: int | None = None


@tool("edit_render", "Render a state of a photo's edit (default HEAD) at full size: 16-bit "
      ".tif, or .jpg/.png.", RenderEditInput, category="export")
def edit_render_tool(inp: RenderEditInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        return {"output": str(s.render(inp.output_path, inp.node, inp.max_side))}
    except (KeyError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}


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


@tool("edit_strength", "Re-apply the plan that made a state at another strength (0..1), as a "
      "new sibling state. No AI call.", StrengthInput, category="ai")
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


@tool("edit_rate", "Record the photographer's rating or comment on a state (default HEAD); "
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
                                     build_chain(inp.provider))
    return {"verdicts": [v.model_dump() for v in review.verdicts],
            "providers": sorted({r.provider for r in results})}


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
    category: str | None = None


@tool("list_tools", "List Lumora's tools with their input schema, category and AI decision "
      "point (what must be decided, by which AI task, and the rule fallback).",
      ListToolsInput, category="meta")
def list_tools_tool(inp: ListToolsInput) -> list[dict[str, Any]]:
    return catalog(inp.category)


# ---- multi-image tools ----------------------------------------------------------------
# Pattern shared by every multi-image tool: `prepare_<x>` writes a request folder for an
# external AI (thumbnails + measurements + answer schema); `<x>` executes with a plan that
# comes from that request, from the caller directly, from a built-in provider, or from the
# task's rule fallback. Rejected plans come back as {"rejected": True, "reason": ...}.

def _decide(task, req, plan: dict[str, Any] | None, provider: str | None,
            decided_by: str) -> tuple[Any, str]:
    import json

    from lumora.ai.task import run_task

    if plan is not None:
        return task.parse(req, json.dumps(plan)), decided_by
    if provider is not None:
        from lumora.ai.providers import build_chain

        res = run_task(task, req, build_chain(provider))
        return res.output, res.provider
    return task.fallback(req), "rule"


def _from_request(request: str, plan: dict[str, Any] | None) -> tuple[Any, Any, dict]:
    """Load a prepared request; validate `plan` against it if given (None: rule)."""
    from lumora.ai import external

    task, req, ctx = external.load(request)
    if plan is None:
        return task.fallback(req), "rule", ctx
    _, _, out, ctx = external.submit(request, plan)
    return out, None, ctx


class PrepareHDRInput(BaseModel):
    files: list[str]
    exposures: list[float] | None = None
    prompt: str | None = None


@tool("prepare_hdr", "Start an AI decision on how to merge a bracketed exposure set. "
      "Returns instructions, per-frame measurements, the answer schema and thumbnails (one "
      "per frame plus a motion map). Decide, then call merge_hdr with the request and plan.",
      PrepareHDRInput, category="multi",
      decision=Decision("Merge mode, reference frame, deghosting and frames to exclude.",
                        "hdr_merge", "radiance if EXIF exposures, middle exposure as "
                                     "reference, deghost when motion is found"))
def prepare_hdr_tool(inp: PrepareHDRInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.frames import exif_exposures, load_frames, requests_root
    from lumora.ai.hdr import HDR_TASK, build_hdr_request

    frames = load_frames(inp.files, half_size=True)
    exposures = inp.exposures or exif_exposures(frames)
    req = build_hdr_request([f.data for f in frames], exposures, inp.prompt)
    d = external.prepare(HDR_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "exposures": exposures})
    return external.describe(d)


class MergeHDRInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    exposures: list[float] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    align: bool = True
    linear: bool = True


@tool("merge_hdr", "Merge a bracketed exposure set into one image. Plan from a prepare_hdr "
      "request, given directly, from a built-in provider, or the rule fallback when none. "
      "Writes a linear float TIFF (.tif, keeps highlight headroom for grading; "
      "linear=false: 16-bit sRGB) or a .jpg preview.", MergeHDRInput, category="multi",
      decision=Decision("Merge mode, reference frame, deghosting and frames to exclude.",
                        "hdr_merge", "rule plan"))
def merge_hdr_tool(inp: MergeHDRInput) -> dict[str, Any]:
    from lumora.ai.frames import exif_exposures, load_frames
    from lumora.ai.hdr import HDR_TASK, build_hdr_request, execute_hdr
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output

    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            files = inp.files or ctx["files"]
            exposures = inp.exposures or ctx.get("exposures")
            frames = load_frames(files)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            frames = load_frames(inp.files)
            exposures = inp.exposures or exif_exposures(frames)
            req = build_hdr_request([f.data for f in frames], exposures)
            plan, by = _decide(HDR_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    out = execute_hdr([f.data for f in frames], exposures, plan, align=inp.align)
    path = write_output(out, Path(inp.output_path), linear=inp.linear)
    return {"output_path": str(path), "decided_by": by, "plan": plan.model_dump()}


class PrepareFramesInput(BaseModel):
    files: list[str]
    prompt: str | None = None


@tool("prepare_focus", "Start an AI decision on how to focus-stack frames shot at different "
      "focus distances. Returns instructions, per-frame coverage/sharpness/magnification/"
      "alignment, the answer schema and thumbnails (frames plus a focus map). Decide, then "
      "call stack_focus with the request and plan.", PrepareFramesInput, category="multi",
      decision=Decision("Reference frame, frames to exclude, whether to align.", "focus_stack",
                        "drop frames soft everywhere or misaligned; most magnified frame "
                        "as reference"))
def prepare_focus_tool(inp: PrepareFramesInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.focus import FOCUS_TASK, build_focus_request
    from lumora.ai.frames import load_frames, requests_root

    frames = load_frames(inp.files, half_size=True)
    req = build_focus_request([f.data for f in frames], inp.prompt)
    d = external.prepare(FOCUS_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files]})
    return external.describe(d)


class StackFocusInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    align: bool = True
    linear: bool = True


@tool("stack_focus", "Focus-stack frames into one image sharp front to back (affine "
      "alignment for focus breathing, pyramid blending). Plan from a prepare_focus request, "
      "given directly, from a built-in provider, or the rule fallback. align=false skips "
      "alignment regardless of the plan.", StackFocusInput, category="multi",
      decision=Decision("Reference frame, frames to exclude, whether to align.", "focus_stack",
                        "rule plan"))
def stack_focus_tool(inp: StackFocusInput) -> dict[str, Any]:
    from lumora.ai.focus import FOCUS_TASK, build_focus_request, execute_focus
    from lumora.ai.frames import load_frames
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output

    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            frames = load_frames(inp.files or ctx["files"])
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            frames = load_frames(inp.files)
            req = build_focus_request([f.data for f in frames])
            plan, by = _decide(FOCUS_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    out = execute_focus([f.data for f in frames], plan, align=inp.align)
    path = write_output(out, Path(inp.output_path), linear=inp.linear)
    return {"output_path": str(path), "decided_by": by, "plan": plan.model_dump()}


@tool("prepare_astro_stack", "Start an AI decision on how to stack night-sky sub-exposures. "
      "Returns instructions, per-frame star count/FWHM/elongation/background, the answer "
      "schema, a contact sheet of stretched frames and the reference frame with the detected "
      "sky tinted. Decide, then call stack_astro with the request and plan.",
      PrepareFramesInput, category="astro",
      decision=Decision("Frames to reject, reference, rejection method, sky/ground split and "
                        "horizon.", "astro_stack",
                        "reject outlier frames; sigma clip; automatic sky mask"))
def prepare_astro_stack_tool(inp: PrepareFramesInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.astro import ASTRO_TASK, build_astro_request
    from lumora.ai.frames import load_frames, requests_root

    frames = load_frames(inp.files, half_size=True)
    req = build_astro_request([f.data for f in frames], inp.prompt)
    d = external.prepare(ASTRO_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files]})
    return external.describe(d)


class StackAstroInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    save_layers: bool = False
    linear: bool = True


@tool("stack_astro", "Stack night-sky sub-exposures: register the sky on stars, reject "
      "outliers (planes, satellites, noise), stack the foreground separately and blend. "
      "Plan from a prepare_astro_stack request, given directly, from a built-in provider, "
      "or the rule fallback. save_layers also writes <out>_sky and <out>_ground.",
      StackAstroInput, category="astro",
      decision=Decision("Frames to reject, reference, rejection method, sky/ground split and "
                        "horizon.", "astro_stack", "rule plan"))
def stack_astro_tool(inp: StackAstroInput) -> dict[str, Any]:
    from lumora.ai.astro import ASTRO_TASK, build_astro_request, execute_astro
    from lumora.ai.frames import load_frames
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output

    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            frames = load_frames(inp.files or ctx["files"])
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            frames = load_frames(inp.files)
            req = build_astro_request([f.data for f in frames])
            plan, by = _decide(ASTRO_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    layers = execute_astro([f.data for f in frames], plan)
    out = Path(inp.output_path)
    result = {"output_path": str(write_output(layers["composite"], out, linear=inp.linear)),
              "decided_by": by, "plan": plan.model_dump()}
    if inp.save_layers:
        for name in ("sky", "ground"):
            p = out.with_name(f"{out.stem}_{name}{out.suffix}")
            result[f"{name}_path"] = str(write_output(layers[name], p, linear=inp.linear))
    return result


class DetectMeteorsInput(BaseModel):
    files: list[str]
    shower: str | None = None
    max_side: int = 2400
    sensitivity: float = 5.0


@tool("detect_meteors", "Find streaks (meteors, planes, satellites, noise) in a night-sky "
      "sequence and prepare a review: returns the candidates with their measurements, "
      "instructions, the answer schema and one stretched crop per candidate. Label each "
      "candidate, then call prepare_meteor_composite (or composite_meteors) with this "
      "request and your review.", DetectMeteorsInput, category="astro",
      decision=Decision("What each streak is: meteor, plane, satellite or noise.",
                        "meteor_review", "length/straightness/frames/blink rules"))
def detect_meteors_tool(inp: DetectMeteorsInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.frames import downscale, load_frames, requests_root, save_mask
    from lumora.ai.meteor import MAX_PER_REQUEST, METEOR_REVIEW, MeteorReviewRequest
    from lumora.multi.astro_stack import sky_mask_from_motion
    from lumora.multi.meteors import detect_streaks, to_candidates

    small, scale = [], 1.0
    for f in inp.files:
        full = load_frames([f])[0].data
        scale = min(1.0, inp.max_side / max(full.shape[:2]))
        small.append(downscale(full, inp.max_side))
    mask = sky_mask_from_motion(small)
    streaks = detect_streaks(small, mask, k=inp.sensitivity)
    total = len(streaks)
    streaks = sorted(streaks, key=lambda s: -(s.peak * s.length_px))[:MAX_PER_REQUEST]
    streaks.sort(key=lambda s: (s.frame, s.x0))
    req = MeteorReviewRequest(candidates=to_candidates(streaks, small), shower=inp.shower)
    full_streaks = [s.scaled(1 / scale).to_dict() for s in streaks]
    d = external.prepare(METEOR_REVIEW, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "streaks": full_streaks,
        "sky_mask": "sky_mask.png"})
    save_mask(mask, d / "sky_mask.png")
    info = external.describe(d)
    info["candidates"] = [{k: s[k] for k in ("id", "frame", "length_px", "frames_present",
                                             "straightness")} for s in full_streaks]
    info["detected"] = total
    return info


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
    return verdicts, by, streaks, ctx


class PrepareCompositeInput(BaseModel):
    review_request: str
    review: dict[str, Any] | None = None
    base_path: str
    prompt: str | None = None


@tool("prepare_meteor_composite", "After reviewing a detect_meteors request: validate the "
      "review and prepare the composite decision. Returns instructions, the reviewed "
      "candidates and an overview of the base image with every streak numbered. Decide, "
      "then call composite_meteors with this request and plan.", PrepareCompositeInput,
      category="astro",
      decision=Decision("Which meteors to composite, blend mode and brightness.",
                        "meteor_composite_plan", "all meteors reviewed with confidence >= "
                                                 "0.5, lighten, brightness 1"))
def prepare_meteor_composite_tool(inp: PrepareCompositeInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.meteor_composite import COMPOSITE_TASK, build_composite_request
    from lumora.core.raw import load

    verdicts, by, streaks, ctx = _review_and_streaks(inp.review_request, inp.review)
    base = load(Path(inp.base_path)).data
    req = build_composite_request(base, streaks, verdicts, inp.prompt)
    d = external.prepare(COMPOSITE_TASK, req, Path(inp.review_request).parent, context={
        "review_request": str(Path(inp.review_request).resolve()),
        "base_path": str(Path(inp.base_path).resolve()), "review_by": by or "external"})
    return external.describe(d)


class CompositeMeteorsInput(BaseModel):
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    review_request: str | None = None
    review: dict[str, Any] | None = None
    base_path: str | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    linear: bool = True


@tool("composite_meteors", "Blend the chosen meteors onto a base image (usually the "
      "stack_astro result), each registered to it on the stars. Plan from a "
      "prepare_meteor_composite request, or from review_request (+ review, else rules) and "
      "base_path with a direct plan, a built-in provider or the rule fallback.",
      CompositeMeteorsInput, category="astro",
      decision=Decision("Which meteors to composite, blend mode and brightness.",
                        "meteor_composite_plan", "rule plan"))
def composite_meteors_tool(inp: CompositeMeteorsInput) -> dict[str, Any]:
    from lumora.ai.frames import LazyFrames, read_mask
    from lumora.ai.meteor_composite import COMPOSITE_TASK, build_composite_request
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output
    from lumora.core.raw import load
    from lumora.multi.meteors import composite_meteors

    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            review_request, base_path = ctx["review_request"], ctx["base_path"]
            _, _, streaks, det = _review_and_streaks(review_request, None)
            base = load(Path(base_path)).data
        else:
            if not (inp.review_request and inp.base_path):
                raise ValueError("give a prepared request, or review_request and base_path")
            review_request = inp.review_request
            verdicts, _, streaks, det = _review_and_streaks(review_request, inp.review)
            base = load(Path(inp.base_path)).data
            req = build_composite_request(base, streaks, verdicts)
            plan, by = _decide(COMPOSITE_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    frames = LazyFrames(det["files"])
    mask = read_mask(Path(review_request) / det["sky_mask"], base.shape[:2])
    out = composite_meteors(base, frames, streaks, mask, include=plan.include,
                            blend=plan.blend, brightness=plan.brightness)
    path = write_output(out, Path(inp.output_path), linear=inp.linear)
    return {"output_path": str(path), "decided_by": by, "plan": plan.model_dump(),
            "included": list(plan.include)}


class PrepareTimelapseInput(BaseModel):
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


@tool("prepare_timelapse", "Start an AI plan for a timelapse sequence. Returns instructions, "
      "measurements (exposure steps, EV range, camera jitter, brightness curves), the answer "
      "schema, a contact sheet of sampled frames and a brightness/exposure chart. Decide, "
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

    small, meta = _small_sequence(inp.files)
    ev = _sequence_ev(meta, inp.exposures_ev)
    req = build_timelapse_request(small, ev, inp.prompt)
    d = external.prepare(TIMELAPSE_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "ev": ev})
    return external.describe(d)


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

    from lumora.ai import external
    from lumora.ai.frames import downscale
    from lumora.ai.session import EditSession
    from lumora.ai.task import TaskError
    from lumora.ai.timelapse import TIMELAPSE_TASK, TimelapsePlan, build_timelapse_request
    from lumora.core.io import write_output
    from lumora.core.raw import load
    from lumora.single.render import render
    from lumora.timelapse.deflicker import frame_brightness
    from lumora.timelapse.holygrail import exposure_gains
    from lumora.timelapse.keyframes import Keyframe, propagate
    from lumora.timelapse.stabilise import corrections, estimate_shifts, shift_frame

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
            small, _ = _small_sequence(files)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            files = inp.files
            small, meta = _small_sequence(files)
            ev = _sequence_ev(meta, inp.exposures_ev)
            req = build_timelapse_request(small, ev)
            plan, by = _decide(TIMELAPSE_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    n = len(files)
    gains = exposure_gains(frame_brightness(small), None if ev is None else np.asarray(ev),
                           plan.deflicker_window, plan.keep_brightness_change)
    params = propagate([Keyframe(k, EditSession.open(Path(files[k])).current())
                        for k in plan.keyframes], n)
    shifts = None
    if plan.stabilise:
        shifts = corrections(estimate_shifts(small), plan.deflicker_window)
    out_dir = Path(inp.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        fr = load(Path(f))
        img = downscale(fr.data, inp.max_side) if inp.max_side else fr.data
        if shifts is not None:
            img = shift_frame(img, shifts[i] * (img.shape[1] / small[i].shape[1]))
        p = params[i]
        p = p.model_copy(update={"tone": p.tone.model_copy(
            update={"exposure_ev": p.tone.exposure_ev + float(gains[i])})})
        write_output(render(img, p, meta=fr.exif), out_dir / f"{i:05d}.{inp.format}",
                     linear=False)
    result = {"frames": n, "output_dir": str(out_dir), "decided_by": by,
              "plan": json.loads(plan.model_dump_json())}
    if inp.video_path:
        from lumora.timelapse.render import encode

        try:
            result["video_path"] = str(encode(str(out_dir / f"%05d.{inp.format}"),
                                              Path(inp.video_path), inp.fps, inp.preset))
        except (RuntimeError, ValueError, OSError) as e:
            result["video_error"] = str(e)
    return result
