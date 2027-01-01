"""Portrait measurements, looks, blemishes, stray hairs and close-ups."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import ImageInput, NoInput


@tool("measure_portrait_tone", "Tonal numbers of a portrait: skin zone "
      "(p5/p50/p95, zone V = 18% grey), lighting ratio and key-light side, shine (clipped "
      "share, largest hotspot), skin unevenness vs. texture, subject/background separation, "
      "and warnings. Null when no face is found (needs the face detector, see "
      "compute_masks; `reason` says why). Measurement only.", ImageInput, category="single")
def measure_portrait_tone_tool(inp: ImageInput) -> dict[str, Any]:
    """Portrait tone numbers: skin zone p5/p50/p95, lighting ratio and key side, shine (clipped
    %, largest hotspot), skin unevenness vs. texture (scaled to the face), subject/background
    separation, skin colour (CIELAB hue, chroma, green/magenta lean), warnings; `null` without
    a face, with `reason`. The same block goes into AI requests as `stats.portrait` when the
    photo has portrait masks."""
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
    """Editorial portrait recipes (high-key beauty, low-key dramatic, matte editorial, clean
    commercial, B&W editorial; cleanup natural / commercial / refined): partial plan
    adjustments plus target ranges for `measure_portrait_tone`; starting points, never renderer
    defaults."""
    from lumora.ai.portrait_looks import describe

    return {"recipes": describe()}


class BlemishInput(BaseModel):
    input_path: str
    sensitivity: float = Field(0.5, ge=0, le=1, description="Higher finds fainter spots")
    keep_moles: bool = Field(True, description="List moles apart instead of healing them")
    body: bool = Field(False, description="Also the skin away from the faces")
    freckles: float = Field(0.4, ge=0, le=1, description="How far freckles fade (0 keeps)")
    models: bool = Field(False, description="Download the face detector on first use")


@tool("detect_blemishes", "Measure blemishes of each face: acne, red marks, small dark spots, at "
      "the face's own scale; moles are listed apart and kept. Returns the "
      "spots and the heal entries that would remove them, and the doubtful spots left "
      "alone with why (look at them; heal those that are acne with plan heal points). "
      "To remove them in an edit, pick with prepare_blemishes or list spots in a plan's "
      "heal. Measurement only.",
      BlemishInput, category="single",
      decision=Decision("Which spots to heal: the AI's pick or the photographer.",
                        "blemishes", "nothing is removed unless someone asks"))
def detect_blemishes_tool(inp: BlemishInput) -> dict[str, Any]:
    """Blemishes (acne, red marks, small dark spots) on each face (and, with `body`, the other
    skin), found at the face's scale (round, 2-12 % of the eye distance, darker or redder than
    the skin around) on the edit's own frame and masks; moles listed apart and kept. Also finds
    raised skin-coloured bumps (a highlight beside a shadow) and patches of dense acne. Blemish
    heals rebuild the mark in place from the skin round it (its light fall-off and colour),
    keeping the skin's own pores; nothing is pasted. A doubtful spot (rim not plain skin of the
    colour round it, on a shadow's edge, near an inner eye corner) is left alone and listed
    under `doubtful` with why, for the AI to look at and heal with plan `heal` points: each
    mark once, re-centred and sized on the full-resolution image (`heal_radius` takes in a
    bright head's glow and a closed red halo, but not a cheek's broad flush, and stays within
    twice the detected size and 8 % of the eye distance; `contrast`), bumps of a dense patch
    listed one by one, strongest contrast first. A heal across a hard edge of light rebuilds
    each side from its own side of the ring and keeps the edge; an AI `heal` spot by an edge of
    light on a small, round, dark dot is cut down to the dot's own size (what a closing of its
    radius takes away; a glint with its glow, a strand or a faint stain keeps the AI's reach)
    and copied from further along the edge where the edge runs on straight enough to match its
    ring, else rebuilt in place, so no disc evens out the edge round a small mole; an AI `heal`
    spot on the skin whose patch reaches the hair mask is dropped with a warning, and one by an
    edge of light or hair that would darken its patch out to the rim (lit skin rebuilt at the
    shade's level, hair pulled in) is left undone, with a warning. Returns the spots and the
    heal entries `retouch.blemish_removal` at this sensitivity would add."""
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


class PrepareBlemishesInput(BaseModel):
    input_path: str
    prompt: str | None = None
    sensitivity: float | None = Field(None, ge=0, le=1, description=(
        "Higher finds fainter spots; default as retouch.blemish_removal, else 0.5"))
    body: bool | None = Field(None, description="Also the skin away from the faces")
    include_spec: bool = Field(False, description="Also return instructions + schema")


@tool("prepare_blemishes", "Look at every spot on the faces before any is healed: numbered, "
      "enlarged pictures of each, with kind, contrast and why the rules doubt it. Name the "
      "ones to heal in submit_blemishes. A plan's retouch.blemish_removal heals nothing new "
      "until this is answered.", PrepareBlemishesInput, category="ai",
      decision=Decision("Which spots to heal and which belong to the person.", "blemishes",
                        "heal what the detector is sure of; keep moles and doubtful spots"))
def prepare_blemishes_tool(inp: PrepareBlemishesInput) -> dict[str, Any]:
    """Show every spot found on the faces (acne, marks, bumps, freckles, moles), enlarged and
    numbered on sheets, as the photo has it before healing; `sure: false` marks those the rules
    would leave alone, with why. At most 216 at a time, the rest in the next round. A person's
    own `retouch.blemish_removal` (edit_tweak) still heals all sure spots at once."""
    from lumora.ai import external
    from lumora.ai.blemishes import prepare_blemishes
    from lumora.ai.task import TaskError

    try:
        return external.describe(prepare_blemishes(inp.input_path, inp.prompt, inp.sensitivity,
                                                   inp.body), include_spec=inp.include_spec)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


class SubmitBlemishesInput(BaseModel):
    request: str
    plan: dict[str, Any] = Field(description='{"heal": [numbers], "reason": str}')
    decided_by: str = "external-agent"


@tool("submit_blemishes", "Heal the spots picked from a prepare_blemishes request; the others "
      "are remembered as left alone.", SubmitBlemishesInput, category="ai")
def submit_blemishes_tool(inp: SubmitBlemishesInput) -> dict[str, Any]:
    """Heal the picked spots as a state of the edit (a branch if the edit moved on). Spots not
    picked stay, also when they are found again at another strength; a picked mole goes in
    `retouch.mole_heal`, a picked doubtful spot becomes an AI heal point."""
    from lumora.ai.blemishes import submit_blemishes
    from lumora.ai.task import TaskError

    try:
        return submit_blemishes(inp.request, inp.plan, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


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
    """Stray hairs (flyaways): thin strands over a plain backdrop around each head and across
    the skin, found with a fine-scale ridge filter (thinner than creases, standing out from a
    median-filtered copy); hair masses, brows and lashes left alone. Returns strands and heal
    strokes."""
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
    view: Literal["color", "light", "uneven", "heals", "masks"] = Field("color", description=(
        "light = lightness only, to judge where the light falls; uneven = blotches and hard "
        "shadow edges exaggerated 4x, to see what to dodge and burn (even skin and "
        "everything but skin is flat grey); heals = every heal spot enlarged, before | "
        "after, numbered as in `spots`, tiles about 0.4 x max_side: look for discs, rims, "
        "smears, hair cut through; masks = before any skin step: red = what the skin steps "
        "change, blue = eyes, brows, lips, teeth and hair kept from them"))


MASK_LEGEND = ("red: skin, changed by the skin steps; blue: features and hair kept from them; "
               "grey: neither. Hair, a hand, glasses or clothes in red would be smoothed: "
               "outline them in retouch.not_face, or cut the right area with segment_object "
               "(name 'skin'). Skin left grey is not retouched")


def heal_tile(max_side: int) -> int:
    """Side of one before/after tile of the heals sheet: 320 px at the default 768."""
    return max(128, min(512, round(max_side * 5 / 12)))


@tool("edit_face_closeups", "Close-up of each face in a state of a photo's edit (default "
      "HEAD) at up to max_side px, to check skin, blemishes, eyes and teeth at a resolution "
      "the whole-frame preview lacks (geometry and vignette left out). Empty when no face "
      "was found.", CloseupInput, category="ai")
def edit_face_closeups_tool(inp: CloseupInput) -> dict[str, Any]:
    """Close-up of each face of a state (default HEAD) at up to `max_side` px, to check skin,
    blemishes, eyes and teeth; `mark` circles every heal spot; `view: light` shows lightness
    only, `view: uneven` exaggerates blotches and hard shadow edges; `view: heals` is one sheet
    of every heal spot enlarged, before / after, numbered as in the returned `spots`, 24 to a
    sheet (tiles about 0.4 x `max_side`, 320 px by default), to find discs, rims and smears and
    put them in `retouch.heal_skip`; `view: masks` is the look before any skin step: red is the
    skin mask those steps follow (after `retouch.not_face`), blue the eyes, brows, lips, teeth
    and hair outside it, on the state without its retouching, made anew each time; hair or a
    hand in red would be smoothed."""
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
    if inp.view == "masks" and paths:
        out["legend"] = MASK_LEGEND
    if not paths:
        out["notes"] = ["no face found (the face detector's model is downloaded by "
                        "compute_masks with models: true)"]
    return out
