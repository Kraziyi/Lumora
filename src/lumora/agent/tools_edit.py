"""The AI edit loop: requests, answers, history, looks, batches, taste and export of edits."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import ImageInput
from lumora.ai.looks import LookSpec
from lumora.core.export import ExportOptions
from lumora.core.names import Renamed


class PrepareEditInput(Renamed):
    OLD_NAMES = {"image_side": "max_side"}

    input_path: str
    prompt: str | None = None
    genre_hint: str | None = None
    from_node: str | None = Field(None, description="Continue from this state, not HEAD")
    finish: Literal["natural", "crafted"] | None = Field(None, description=(
        "natural (default) or crafted: heavy finish, light rebuilt"))
    kind: Literal["edit", "variants"] = Field("edit", description=(
        "variants = several looks to choose from"))
    n_variants: int = Field(3, ge=2, le=4)
    include_spec: bool = Field(False, description="Also return instructions + schema")
    guide: list[str] | None = Field(None, description="Guide fragment ids (guide tool); "
                                    "remembered for later turns")
    max_side: int | None = Field(None, ge=256, le=2048, description=(
        "Preview pixels; default 1024 for the first look, then 512 (as submit_edit returns)"))


@tool("prepare_edit", "Start one turn of an AI edit of a photo. Returns the spec_id of the "
      "task's instructions + answer schema (call get_task_spec once per spec_id), the edit "
      "path so far (with the photographer's own changes and locked fields) and previews "
      "(current state, starting point). Look, decide (scene, issues, look; follow the "
      "prompt), then call submit_edit with a lumora.answer/2 envelope (a plan, optionally in "
      "stages; 2-4 variants; or one clarifying question) or a bare plan. Without a prompt a "
      "fresh photo gets a base grade.", PrepareEditInput,
      category="ai",
      decision=Decision("How to edit this photo (scene, issues, look, prompt).", "edit",
                        "rule-based grade"))
def prepare_edit_tool(inp: PrepareEditInput) -> dict[str, Any]:
    """Prepare an AI grading turn: instructions, edit path (manual changes, locks, feedback),
    previews of the current state and the base, answer schema; `from_node` branches from an
    older state, `kind: variants` asks for directions; `finish: natural / crafted` chooses how
    far to go (see Two finishes)"""
    from lumora.ai import external
    from lumora.ai.edit import prepare_edit
    from lumora.ai.session import EditSession

    if inp.guide is not None:
        EditSession.open(inp.input_path).set_guide(inp.guide)
    if inp.from_node is None and inp.kind == "edit" and inp.max_side is None:
        return external.describe(prepare_edit(inp.input_path, inp.prompt, inp.genre_hint,
                                              inp.finish),
                                 inp.include_spec)
    s = EditSession.open(inp.input_path)
    return external.describe(s.prepare(inp.prompt, inp.kind, inp.from_node, inp.n_variants,
                                       inp.genre_hint, inp.max_side, inp.finish),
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
    """Submit an answer: validate (including locks), one node per stage or variant, previews
    and before/after. Saturation guard (#63): if the plan raised saturation and clipping per
    channel > 0.1 % or gamut-edge pixels > 1 % got worse, raised saturation fields are scaled
    back into range, reported in `clamped` with a warning; locked fields are untouched. HSL hue
    shifts (global + local) total at most 20° per band (or the largest single source, up to
    ±30°)"""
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
    guide: list[str] | None = Field(None, description="Guide fragment ids to follow")
    finish: Literal["natural", "crafted"] | None = Field(None, description=(
        "natural keeps the photo's own character; crafted is a strong, elaborate finish"))


@tool("auto_edit", "Edit by Lumora's built-in models (or its rule) without you deciding. "
      "Records the step in the edit history.",
      AutoEditInput, category="ai",
      decision=Decision("How to edit this photo, by a built-in provider.", "edit",
                        "rule-based grade"))
def auto_edit_tool(inp: AutoEditInput) -> dict[str, Any]:
    """Grade with the built-in provider chain."""
    from lumora.ai.edit import edit_with_providers
    from lumora.ai.session import EditSession

    if inp.guide is not None:
        EditSession.open(inp.input_path).set_guide(inp.guide)
    return edit_with_providers(inp.input_path, inp.prompt, inp.provider, inp.output_path,
                               inp.strength, finish=inp.finish)


@tool("edit_history", "States from start to HEAD: who made each "
      "one (AI, rules or the photographer by hand), prompt, intent, changed fields.",
      ImageInput, category="ai")
def edit_history_tool(inp: ImageInput) -> list[dict[str, Any]]:
    """Each state from root to HEAD: who, prompt, intent, changed fields."""
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return [{**n.summary(), "decided_by": n.by} for n in s.path()[1:]] if s.state.head else []


@tool("edit_undo", "Move HEAD back to the parent state (nothing is deleted).", ImageInput,
      old_names=("undo_edit",),
      category="ai")
def edit_undo_tool(inp: ImageInput) -> dict[str, Any]:
    """Move HEAD to the parent (nothing is deleted)"""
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
    """Read or add the folder's taste notes; ratings add to them automatically and every later
    turn sees them. `learn_from` a folder of finished versions: pairs them with the originals
    in `folder` by name, lays each over the camera's picture (crops and straightening included)
    and measures light, deep tones, highlights, contrast, colour, warmth and tint (a cast is
    what darkening, contrast and colour strength do not explain), the last two also for light
    and dark areas apart; what at least 75 % of 5 or more occasions share (photos taken
    together count once) guides natural edits in every folder. `scenes` names the kind of scene
    of the originals (`{"IMG_1": "snow peak, blue hour"}`; the person or the AI looks and
    decides, Lumora does not guess; one photo names the others taken with it): each kind is
    then learned apart, and an edit follows the kind its `genre_hint` or plan `scene.genre`
    names. Landscapes and portraits apart (`kind`); numbers, capture times and scene names
    only, in the user configuration folder; `forget_learned` deletes them."""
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
    """Preview of a state (default HEAD)"""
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
    """Render a state (default HEAD) as a full-size 16-bit TIFF or JPG/PNG. Options of the
    file, never of the edit: `color_space` (srgb, display-p3, adobe-rgb, rec2020; matching ICC
    profile, gamut mapped), `max_side`, `upscale` 2/4 (Lanczos held within its neighbours,
    marked in the file), `sharpen` for screen / glossy / matte, `hdr` (JPEG with an Ultra HDR /
    ISO 21496-1 gain map; the normal picture is unchanged), `strip_gps`. The position is kept
    unless the words of the photo name a nest, a den, an endangered species, ... or it lies in
    a private area of the config; `notes` says so."""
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
    answers: list[SceneAnswer] | None = Field(None, description=(
        "One answer per scene; leave out in the first call"))


@tool("edit_batch", "Edit many photos, one plan per scene. The first call returns an `edit` "
      "request for the middle photo of each scene (spec: get_task_spec edit). Call again with "
      "the same files and answers [{request, answer}] in order: each plan is applied, the rest "
      "of its scene follows (the same picture also in brightness), and one numbered sheet "
      "shows all. `review` lists the photos that need a look of their own.",
      BatchEditInput, category="ai",
      decision=Decision("Grade each representative.", "edit", "External plans required"))
def edit_batch_tool(inp: BatchEditInput) -> dict[str, Any]:
    """One plan per scene for many photos. First call: `files` and an optional `prompt`; photos
    taken within a minute of each other that show about the same picture are one scene (or name
    the `scenes` yourself, as lists of indices), and each scene's middle photo gets an `edit`
    request. Second call: the same `files` with `answers: [{request, answer}]`; nothing is
    written when a photo changed in between. The rest of a scene takes the look and the local
    edits that find their place by themselves (sky, foreground, brightness ranges, gradients);
    photos that show the same picture also get their exposure and white balance fitted to it by
    measurement (at most 2 EV and 0.25), other views keep their own light. Drawn, circled or
    cut-out areas stay behind and are listed in `local_left_out`. Returns one numbered sheet,
    checks per photo and `review`: the photos that need a look of their own."""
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
    """Sync settings: copy one photo's current grade (by group) to others, each gets a `sync`
    state; framing, lens and local masks are not synced by default; heal spots are added to the
    target's own: sensor dust always, spots on the scene (wires, clutter) only with `only:
    [heal]` and only to photos of the same view, moved to match; locked fields on the targets
    are kept; `match_skin` then fine-tunes each target's white balance shifts so the skin
    matches the source's colour (same person across a set)"""
    from lumora.ai.batch import sync

    try:
        return {"synced": sync(inp.source, inp.targets, inp.only, inp.exclude,
                               match_skin=inp.match_skin)}
    except (KeyError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}


class LooksInput(Renamed):
    OLD_NAMES = {"images": "files"}

    files: list[str] = Field(description="One photo, or several that become one set")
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
    """Colour looks for landscapes and cities (`violet_gold`, `rose_blue`, `gold_teal`,
    `coral_blue` or two hues of your own) in up to four strengths, one state each beside the
    current edit (or `from_node`), on one labelled sheet; HEAD stays; several photos are fitted
    to each other so that they read as one evening."""
    from lumora.ai.looks import try_looks

    try:
        return try_looks(inp.files, inp.looks, inp.strengths, inp.match_set,
                         inp.from_node)
    except (KeyError, OSError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}


class ExportManyInput(ExportOptions, Renamed):
    OLD_NAMES = {"images": "files", "out_dir": "output_dir"}

    device: str | None = None
    files: list[str]
    output_dir: str
    format: Literal["jpg", "png", "tif"] = Field("jpg", description="tif = 16-bit")
    recipes: list[str] | None = Field(None, description=(
        "Write one file per named recipe instead: web (2048 px, sharpened), wide (Display P3), "
        "print (16-bit Adobe RGB TIFF), or one from config.toml"))


@tool("edit_export_many", "Export the current edit of many photos. Into one folder as "
      "<name>.<format>, or as several versions with recipes; a file that fails is reported and "
      "the rest still export.", ExportManyInput, category="export")
def edit_export_many_tool(inp: ExportManyInput) -> dict[str, Any]:
    """Export the current edit of many photos into a folder (`<name>.<format>`); one failure
    does not stop the rest. Same options as `edit_render`; `recipes` writes several versions at
    once (`<name>_<recipe>`): built-in `web`, `wide`, `print`, or `[export.recipes.*]` in
    `config.toml`. The whole batch reuses one render context (`device` overrides
    `LUMORA_DEVICE`, default auto)"""
    from lumora.ai.batch import export

    try:
        res = export(inp.files, inp.output_dir, inp.format, opts=inp, recipes=inp.recipes,
                     device=inp.device)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
    return {"exported": [r for r in res if "output" in r],
            "failed": [r for r in res if "error" in r]}


@tool("ai_config", "AI model settings: which models Lumora would ask (in order), whether "
      "previews may leave this machine, and which config files set that. Calls no model.",
      FolderInput, category="meta")
def ai_config_tool(inp: FolderInput) -> dict[str, Any]:
    """Built-in model chain in order, whether previews may leave the machine, which config
    files apply; calls no model."""
    from lumora.ai.providers import describe_chain
    from lumora.core.config import ConfigError

    try:
        return describe_chain(inp.folder)
    except ConfigError as e:
        return {"rejected": True, "reason": str(e)}


@tool("edit_log", "The whole edit tree of a photo: every state with parent, author, prompt, "
      "label, rating, HEAD and locked fields.", ImageInput, category="ai")
def edit_log_tool(inp: ImageInput) -> dict[str, Any]:
    """The whole tree: all states, HEAD, locks, pending question."""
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
    """Move HEAD to any state; the next prompt continues from there."""
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return _node_result(s, s.checkout(inp.node))


@tool("edit_select", "Pick one of the variants an AI offered; the others are recorded as not "
      "chosen and the AI sees that in later turns.", NodeInput, category="ai")
def edit_select_tool(inp: NodeInput) -> dict[str, Any]:
    """Pick one of the AI's variants; the others are recorded as feedback."""
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return _node_result(s, s.select(inp.node))


@tool("edit_redo", "Move HEAD to its newest child state.", ImageInput, category="ai")
def edit_redo_tool(inp: ImageInput) -> dict[str, Any]:
    """Move HEAD to the newest child."""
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
    """Manual parameter change (`'+0.3'` is relative), new state, auto-locked; a `film.lut`
    that cannot be read is rejected and nothing is saved."""
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        n = s.tweak(inp.changes, lock=inp.lock, note=inp.note)
    except (KeyError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}
    return {**_node_result(s, n), "locks": s.state.locks}


class LockInput(Renamed):
    OLD_NAMES = {"paths": "fields"}

    input_path: str
    fields: list[str] = Field(description="Sections or fields, e.g. white_balance, "
                                          "tone.exposure_ev, local")
    unlock: bool = False


@tool("edit_lock", "Lock (or unlock) fields: AI answers that change locked fields are "
      "rejected.", LockInput, category="ai")
def edit_lock_tool(inp: LockInput) -> dict[str, Any]:
    """Lock/unlock fields or groups; the AI is refused if it changes them."""
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    return {"locks": s.unlock(*inp.fields) if inp.unlock else s.lock(*inp.fields)}


class StrengthInput(BaseModel):
    input_path: str
    node: str
    strength: float = Field(ge=0, le=1)


@tool("edit_strength", "Re-apply a state's plan at another strength. 0..1, as a "
      "new sibling state; no AI call.", StrengthInput, category="ai")
def edit_strength_tool(inp: StrengthInput) -> dict[str, Any]:
    """Re-apply a state's plan at 0–1 strength as a sibling."""
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        return _node_result(s, s.strength(inp.node, inp.strength))
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}


class RateInput(BaseModel):
    input_path: str
    node: str | None = None
    good: bool | None = Field(None, description="true liked, false disliked, null only a comment")
    note: str = ""


@tool("edit_rate", "Record the photographer's rating or comment on a state. Default HEAD; "
      "later AI turns see it as feedback.", RateInput, category="ai")
def edit_rate_tool(inp: RateInput) -> dict[str, Any]:
    """Rate or comment on a state; later turns see it as feedback."""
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
    """Side-by-side of two states (default HEAD vs parent)"""
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    a = inp.a or s.state.head
    if a is None:
        return {"rejected": True, "reason": "this photo has no edit yet"}
    return {"images": [str(s.compare(a, inp.b, inp.max_side))]}
