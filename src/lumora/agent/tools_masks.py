"""Tools that find and cut out things in a photo (#118, #124)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import tool

Point = tuple[float, float]


class MasksInput(BaseModel):
    input_path: str
    output_dir: str = Field(..., description="Folder for one 16-bit PNG per mask")
    names: list[str] | None = Field(None, description="Default: every mask available")
    models: bool = Field(False, description="Use (and on first use download) the mask "
                                            "models of lumora[masks] and the face detector; "
                                            "default rules or already-downloaded models")


@tool("compute_masks", "Semantic masks of a photo (sky, water, vegetation, mountain, "
      "foreground, subject), depth (0 near, 1 far) and, when it has faces, portrait masks "
      "(face, skin, eyes, brows, under_eyes, nose, lips, teeth, cheekbones, jaw, forehead), "
      "as PNGs, with what decided each and the faces found. Plans use them as local targets "
      "or {type: named|depth}. Look at a mask before an edit depends on it; for a face, "
      "edit_face_closeups {view: 'masks'}.",
      MasksInput, category="single")
def compute_masks_tool(inp: MasksInput) -> dict[str, Any]:
    """Semantic masks (sky, water, vegetation, mountains, foreground, subject) and depth (0
    near, 1 far), one 16-bit PNG each, marked as model or rule; without downloaded models,
    rules give sky, foreground and depth; a photo without sky has neither sky nor foreground. A
    starry sky with the Milky Way also gets `milky_way` (rule, `lumora.masks.milky_way`): 1 in
    its star clouds, little in dust lanes, about 0 in plain sky, so a local edit can lift the
    band and leave the lanes dark. Photos with faces also get portrait masks (face, skin, eyes,
    brows, under_eyes, smile_lines (nasolabial folds), nose, lips, teeth, cheekbones, jaw,
    forehead, and person / background / hair / clothes, `lumora.masks.person`: the detected
    person holding the face cut out by EfficientSAM when `detect_objects` and `segment_object`
    weights are cached, otherwise a face-seeded GrabCut split) built from YuNet's five
    landmarks and the face's own skin colour (the brows follow the dark band the photo shows,
    out to the tail; the face reaches over the temples) (`lumora.masks.portrait`; round the
    face, skin in hard sun that runs toward white counts too); `faces` lists the boxes and
    `face_detection` says whether detection ran and why there are no faces. On profiles the
    face-shaped masks are kept on the head (skin colour plus features). YuNet (230 KB, MIT) is
    downloaded with `models: true` and used whenever cached; without it there are no portrait
    masks."""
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


class DetectInput(BaseModel):
    input_path: str
    models: bool = Field(False, description="Download the detector (36 MB) when it is missing")


@tool("detect_objects", "Find people, birds, animals, vehicles and everyday objects in a photo: "
      "label, score and box (x, y, w, h in 0..1), largest first, and which one is the main "
      "subject; for birds also the eye, head and gaze.", DetectInput, category="single")
def detect_objects_tool(inp: DetectInput) -> dict[str, Any]:
    """People, birds, animals, vehicles and everyday objects with label, score, box and the
    main subject; `birds` adds the eye, head and which way each bird looks. YOLOX-s, 36 MB,
    downloaded with `models: true`."""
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
    """Cut out whatever the AI points at (a lake, a ridge, one building) as a named mask of
    this photo, then usable as a local target. `points` are joined, `exclude` points left out,
    or a `box`; coordinates are those of the picture `prepare_edit` shows, also after
    straightening and cropping. Returns the photo with the rest darkened, and a warning when
    the points took in more than 80 % of it (often what lies around the thing). EfficientSAM,
    41 MB, downloaded with `models: true`."""
    from lumora.ai.session import EditSession

    try:
        return EditSession.open(inp.input_path).add_mask(
            inp.name, inp.points, inp.exclude, inp.box, remove=inp.remove, download=inp.models)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
