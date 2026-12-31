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
