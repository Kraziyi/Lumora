"""Tools that find and cut out things in a photo (#118, #124)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.tools import tool

Point = tuple[float, float]


class DetectInput(BaseModel):
    input_path: str
    models: bool = Field(False, description="Download the detector (36 MB) when it is missing")


@tool("detect_objects", "Find people, birds, animals, vehicles and everyday objects in a photo: "
      "label, score and box (x, y, w, h in 0..1), largest first, and which one is the main "
      "subject; for birds also the eye, head and gaze.", DetectInput, category="single")
def detect_objects_tool(inp: DetectInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession
    from lumora.masks.bird import detect_birds
    from lumora.masks.objects import detect_objects, main_subject

    img = EditSession.open(inp.input_path).frame().data
    objs, by = detect_objects(img, "model" if inp.models else "auto")
    best = main_subject(objs)
    out: dict[str, Any] = {"objects": [o.to_json() for o in objs[:30]], "decided_by": by,
                           "main": objs.index(best) if best else None}
    if by == "model" and any(o.label == "bird" for o in objs):
        birds, _ = detect_birds(img, found=(objs, by))
        out["birds"] = [b.to_json() for b in birds[:4]]
    if by == "none":
        out["reason"] = ("the detector is not downloaded; call detect_objects once with "
                         "models: true to fetch it (36 MB)")
    return out


class SegmentInput(BaseModel):
    input_path: str
    name: str = Field(..., description="Name for the mask, e.g. lake, ridge, left_tower; then "
                                       "usable as a local target of this photo")
    points: list[Point] = Field([], description="1-8 points (x, y in 0..1 of the photo as "
                                                "prepare_edit / edit_preview show it) on the "
                                                "thing")
    exclude: list[Point] = Field([], description="Points that must stay out")
    box: tuple[float, float, float, float] | None = Field(
        None, description="Or a box x, y, w, h around one thing")
    remove: bool = Field(False, description="Delete the mask of this name instead")
    models: bool = Field(False, description="Download the model (41 MB) when it is missing")


@tool("segment_object", "Cut out what you point at (a lake, a ridge, a building, one bird) as a "
      "named mask for local adjustments. Returns the photo with everything else darkened: "
      "check it, and call again with more points or exclude points if the edge is wrong. Use "
      "the same name to replace a mask, also a built-in one such as sky.", SegmentInput,
      category="single")
def segment_object_tool(inp: SegmentInput) -> dict[str, Any]:
    from lumora.ai.session import EditSession

    try:
        return EditSession.open(inp.input_path).add_mask(
            inp.name, inp.points, inp.exclude, inp.box, remove=inp.remove, download=inp.models)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
