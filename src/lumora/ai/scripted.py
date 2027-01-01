"""Let an AI repair a photo with its own script, and keep the result as a step of the edit.

Lumora's tools are general; a script written for one photo can do what they cannot (rebuild
what a large thing hid, clean one odd pattern). `hand_out` writes the photo as it stands
before the grade, at full size, for a script on the same computer. `take_in` adopts what the
script changed, inside a mask, as `EditParams.scripted`: the grade goes on top of it, and it
can be faded, masked, undone and exported as a layer like every other step.

Lumora never runs the script; it keeps the text beside the result, as a record. The pictures
stay on this computer: only small previews reach a model, like everywhere else.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from lumora.ai.session import EditSession, Node, side_by_side
from lumora.core.frames import downscale
from lumora.core.params import EditParams, ScriptedStep
from lumora.core.raw import load
from lumora.masks.render import rasterize
from lumora.masks.spec import MaskSpec
from lumora.single.scripted import Change, measure_change, read_picture

LOOK_SIDE = 768  # each half of the before/after pair
LOOK_LEAST = 0.12  # of the frame: a tiny change is shown with what is around it
SCRIPT_MOST = 200_000  # characters kept of a script
CONTRACT = ("16-bit sRGB TIFF, full size, before the grade (a RAW looks flat and dark here). "
            "Read it, change only what the photo needs, save the result as a new 16-bit TIFF "
            "or PNG of the same size and framing. Leave colour and brightness of the whole "
            "photo to the grade. Never rebuild or reshape a person.")


def folder(s: EditSession) -> Path:
    return s.dir_for(s.image) / "scripted"


def repairs_mark(p: EditParams, step_id: str | None = None) -> str:
    """Names the repairs of `p` that come before step `step_id` (all of them when None)."""
    r = p.retouch
    before = []
    for st in p.scripted:
        if st.id == step_id:
            break
        before.append([st.file, st.strength, st.mask if isinstance(st.mask, str | None)
                       else st.mask.model_dump(mode="json")])
    # where a file lies says nothing about its pixels
    before = [[Path(f).name, *rest] for f, *rest in before]
    d = {"heal": [h.model_dump(mode="json") for h in p.heal],
         "rebuild": [x.model_dump(mode="json") if hasattr(x, "model_dump") else x
                     for x in r.skin_rebuild],
         "ground": p.ground.model_dump(mode="json"), "deblur": p.deblur.model_dump(mode="json"),
         "scripted": before}
    if r.skin_rebuild:
        d["marks"] = r.model_dump(mode="json", include={"keep_marks", "not_face"})
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _source(s: EditSession, params: EditParams) -> np.ndarray:
    """The photo at full size after the repairs of `params`."""
    from lumora.single.render import repair_source

    data = np.asarray(load(s.image, old_area=s.state.old_raw_area).data, np.float32)
    masks = s.cut_masks(params, s.masks_for(params) or {})
    return repair_source(data, params, masks)


def hand_out(image: Path | str, node_id: str | None = None, step_id: str | None = None
             ) -> dict[str, Any]:
    """Write the picture for a script; `step_id` makes an adopted step anew (the picture then
    lacks it)."""
    from lumora.core.io import write_tiff16

    s = EditSession.open(image)
    s.ensure_root()
    node = s.node(node_id)
    params = node.params
    if step_id is not None:
        ids = [x.id for x in params.scripted]
        if step_id not in ids:
            raise ValueError(f"no scripted step {step_id!r} in {node.id}; there are: "
                             + (", ".join(ids) or "none"))
        params = params.model_copy(update={"scripted": params.scripted[:ids.index(step_id)]})
    d = folder(s)
    d.mkdir(parents=True, exist_ok=True)
    if step_id is None:
        taken = [int(p.name[1:]) for p in d.iterdir() if p.is_dir() and p.name[1:].isdigit()]
        step_id = f"s{max(taken, default=0) + 1}"
    for name in ("picture.tif", "result.tif"):  # one at a time: 100 MP take 600 MB
        for old in d.glob(f"*/{name}"):
            old.unlink()
    out = d / step_id
    out.mkdir(exist_ok=True)
    data = _source(s, params)
    picture = write_tiff16(data, out / "picture.tif")
    h, w = data.shape[:2]
    (out / "handed.json").write_text(json.dumps({
        "id": step_id, "node": node.id, "size": [w, h],
        "made_on": repairs_mark(params)}), encoding="utf-8")
    from lumora.core.io import to_display

    look = s.write_picture(to_display(downscale(data, LOOK_SIDE)).astype(np.float32),
                           out / "look.jpg")
    return {"step": step_id, "node": node.id, "picture": str(picture), "width": w, "height": h,
            "how": CONTRACT, "save_beside": str(out / "result.tif"), "images": [str(look)]}


def _mask(s: EditSession, mask: str | MaskSpec | None, mask_path: str | None,
          handed: np.ndarray) -> np.ndarray | None:
    import cv2

    from lumora.core.color import srgb_to_work
    from lumora.core.image import srgb_to_linear

    h, w = handed.shape[:2]
    out = None
    if mask_path is not None:
        m = read_picture(mask_path)
        if m.shape[:2] != (h, w):
            raise ValueError(f"the mask is {m.shape[1]} x {m.shape[0]}, the picture {w} x {h}")
        m = m[..., 0]
        out = m.astype(np.float32) / (1.0 if m.dtype.kind == "f" else np.iinfo(m.dtype).max)
    if mask is not None:
        named = s.masks()
        side = min(1.0, 2048 / max(h, w))  # a mask is smooth: no need for every pixel
        small = cv2.resize(handed, (max(1, round(w * side)), max(1, round(h * side))),
                           interpolation=cv2.INTER_AREA).astype(np.float32) / 65535
        drawn = rasterize(mask, srgb_to_work(srgb_to_linear(small)), named)
        drawn = cv2.resize(drawn, (w, h), interpolation=cv2.INTER_LINEAR)
        out = drawn if out is None else out * drawn
    return out


def take_in(image: Path | str, step_id: str, result_path: Path | str | None = None, *,
            mask: str | MaskSpec | None = None, mask_path: str | None = None, note: str = "",
            script: str | None = None, strength: float | None = None, by: str = "script"
            ) -> dict[str, Any]:
    """Adopt a script's result as step `step_id` on HEAD, replacing an earlier try. Without
    `result_path`: only change the strength (0 takes the step out) or where it shows."""
    s = EditSession.open(image)
    head = s.node()
    have = {x.id: x for x in head.params.scripted}
    out = folder(s) / step_id
    info: dict[str, Any] = {}
    warnings: list[str] = []
    if result_path is None:
        if step_id not in have:
            raise ValueError(f"no scripted step {step_id!r} in {head.id}; give result_path to "
                             "take one in")
        if strength is None and mask is None:
            raise ValueError("give result_path, or a strength or mask for the adopted step")
        old = have[step_id]
        step = old.model_copy(update={
            **({} if strength is None else {"strength": strength}),
            **({} if mask is None else {"mask": mask}), **({"note": note} if note else {})})
        if mask is not None:
            rasterize(mask, np.zeros((8, 8, 3), np.float32), s.masks())  # a wrong name fails
        label = f"{step_id} at strength {step.strength:g}" if strength is not None else \
            f"{step_id} shown in a mask"
        info = head_info(s, step_id)
    else:
        handed_json = out / "handed.json"
        if not handed_json.is_file() or not (out / "picture.tif").is_file():
            raise ValueError(f"no picture was handed out as {step_id!r} (or a newer one took "
                             "its place): prepare_script again")
        handed = json.loads(handed_json.read_text(encoding="utf-8"))
        if repairs_mark(head.params, step_id) != handed["made_on"]:
            raise ValueError("the repairs of this photo changed after the picture was handed "
                             "out: prepare_script again and run the script on the new picture")
        picture = read_picture(out / "picture.tif")
        change, info, warnings = measure_change(picture, read_picture(result_path),
                                                _mask(s, mask, mask_path, picture))
        step = ScriptedStep(id=step_id, file=str(_store(change, out)), note=note,
                            strength=1.0 if strength is None else strength,
                            made_on=handed["made_on"])
        if script:
            (out / "script.txt").write_text(script[:SCRIPT_MOST], encoding="utf-8")
        (out / "checks.json").write_text(json.dumps(info), encoding="utf-8")
        label = f"{step_id}: {note}" if note else f"{step_id}: result of a script"
        warnings.append("pixels made by a script: tell the photographer what was changed "
                        "(contests may forbid it)")
    steps = [step if x.id == step_id else x for x in head.params.scripted]
    if step_id not in have:
        steps.append(step)
    with s.transaction():
        if s.state.head != head.id:
            raise ValueError("this photo was edited meanwhile: try again")
        node = s.add_node("script", head.params.model_copy(update={"scripted": steps}), by=by,
                          label=label, extra={"scripted": {"step": step_id, **info}})
        node.warnings = [*node.warnings, *warnings]
    return {"node": node.id, "step": step_id, "strength": step.strength, "checks": info,
            "warnings": node.warnings, "images": [str(p) for p in _looks(
                s, _without(s, head, step_id), node, info)]}


def head_info(s: EditSession, step_id: str) -> dict[str, Any]:
    p = folder(s) / step_id / "checks.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _store(change: Change, out: Path) -> Path:
    """Write under a name of its own content: earlier states keep what they show."""
    tmp = out / f"new-{datetime.now():%H%M%S%f}.npz"
    change.save(tmp)
    name = hashlib.sha256(tmp.read_bytes()).hexdigest()[:12]
    return tmp.replace(out / f"{name}.npz")


def _without(s: EditSession, node: Node, step_id: str) -> Node:
    """What a new try is compared with: the state before the first one, when nothing else
    changed since."""
    def rest(p: EditParams) -> dict[str, Any]:
        return p.model_dump(exclude={"scripted"})

    if any(x.id == step_id for x in node.params.scripted):
        for n in reversed(s.path(node.id)):
            if rest(n.params) != rest(node.params):
                break
            if all(x.id != step_id for x in n.params.scripted):
                return n
    return node


def _looks(s: EditSession, before: Node, after: Node, info: dict[str, Any]) -> list[Path]:
    """The changed place before and after, through the grade as it is now, and the photo."""
    import cv2

    whole = s.compare(after.id, before.id)
    x, y, w, h = info.get("box", (0, 0, 1, 1))
    w1, h1 = max(LOOK_LEAST, w * 1.3), max(LOOK_LEAST, h * 1.3)
    if w1 > 0.7 and h1 > 0.7:
        return [whole]
    x = min(max(0.0, x + w / 2 - w1 / 2), max(0.0, 1 - w1))
    y = min(max(0.0, y + h / 2 - h1 / 2), max(0.0, 1 - h1))
    crop = (x, y, min(w1, 1 - x), min(h1, 1 - y))
    pair = [cv2.imdecode(np.fromfile(s.preview_crop(n.id, crop, LOOK_SIDE), np.uint8),
                         cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
            for n in (before, after)]
    if max(pair[0].shape) < LOOK_SIDE / 1.5:  # few pixels: enlarged, so that they can be judged
        pair = [np.clip(cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 0, 1)
                for a in pair]
    p = s.dir_for(s.image) / "compare" / f"{before.id}_vs_{after.id}_script.jpg"
    return [s.write_picture(side_by_side(pair), p), whole]
