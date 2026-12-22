"""The framing decision: straighten, correct perspective and crop (owner decision 2026-12-12:
the AI proposes geometry; values the user set by hand are locked and never overwritten).

Lumora measures the tilt from the horizon and from vertical lines (lumora.single.level).
The model sees the photo with the detected lines drawn, and the photo levelled by that
measurement with a rule-of-thirds grid. It decides the rotation (or keeps the current one),
the crop (aspect ratio and box in the levelled frame) and says why. Rule fallback: apply the
measured correction when it is confident and within 10 degrees; no crop. Converging verticals
(a camera tilted up at a building) are measured too; the rule corrects them only when asked
(`upright`), because leaning trees and mountains look the same to a measurement (#131).

Photos with faces also carry where the people are; a crop through a face is refused and the
result lists headroom, joints and looking room (lumora.ai.people_framing, #139).
"""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.bird_framing import bird_advice, locate_bird, suggest
from lumora.ai.people_framing import advice, cut_faces, locate
from lumora.ai.task import AITask, TaskError, register_task
from lumora.core.params import EditParams, GeometryParams

MAX_ROTATE = 15.0
RULE_MIN_CONFIDENCE = 0.5
RULE_MAX_ROTATE = 10.0
MIN_CROP_SIDE = 0.3
ASPECTS = {"3:2": 1.5, "2:3": 2 / 3, "4:3": 4 / 3, "3:4": 0.75, "1:1": 1.0, "16:9": 16 / 9,
           "9:16": 9 / 16, "4:5": 0.8, "5:4": 1.25, "65:24": 65 / 24}
LOCKABLE = ("rotate_deg", "perspective_v", "perspective_h", "crop")


class FramingRequest(BaseModel):
    width: int
    height: int
    level: dict[str, Any] = Field(..., description="Tilt measurement (lumora.single.level)")
    upright: dict[str, Any] = Field({}, description="Converging verticals (estimate_upright)")
    correct_perspective: bool = Field(False, description="The person asked for upright verticals")
    current: GeometryParams = GeometryParams()
    locked: list[str] = Field([], description="Geometry fields the user set by hand")
    faces: list[dict[str, tuple[float, float]]] = Field(
        [], description="Landmarks of each face, 0..1 of the photo as shot")
    bird: dict[str, Any] | None = Field(
        None, description="The main bird: box, eye and gaze, 0..1 of the photo as shot")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class CropBox(BaseModel):
    x: float = Field(..., ge=0, le=1)
    y: float = Field(..., ge=0, le=1)
    w: float = Field(..., gt=0, le=1)
    h: float = Field(..., gt=0, le=1)
    aspect: str | None = Field(None, description='e.g. "3:2", "1:1", "16:9"; null = free')


class FramingPlan(BaseModel):
    rotate_deg: float | None = Field(None, ge=-MAX_ROTATE, le=MAX_ROTATE,
                                     description="null = keep the current rotation")
    perspective_v: float | None = Field(None, ge=-1, le=1, description="null = keep")
    perspective_h: float | None = Field(None, ge=-1, le=1, description="null = keep")
    crop: CropBox | Literal["none"] | None = Field(
        None, description='Box in the levelled frame, "none" to remove a crop, null = keep')
    reason: str = ""


SYSTEM = """You decide how to straighten and crop a photo.
Image 0 is the photo with the lines Lumora measured: the horizon candidates in yellow,
near-vertical lines in cyan. Image 1 is the photo rotated by the measured correction
(level.rotate_deg; with correct_perspective upright's rotate_deg and perspective_v) with a
rule-of-thirds grid.
level: rotate_deg (counter-clockwise degrees that level the photo), source ("horizon" or
"verticals"), confidence 0..1, horizon_deg, verticals_deg, horizon_y (0..1 from the top).
upright: rotate_deg and perspective_v that make converging vertical lines parallel, with
confidence, lines (how many agree) and convergence_deg (angle between the outermost).
correct_perspective: true when the photographer asked for upright verticals.
current: the geometry now. locked: fields the user set by hand; leave them null.
Decide:
- rotate_deg: the correction to apply, or null to keep the current rotation. Trust the
  measurement for a sea or lake horizon; for sloping land, a tilted horizon on purpose or
  a wrong line, use your own estimate from image 0 or keep it. Within +-15.
- perspective_v (+ opens the top: camera was tilted up; - the bottom) and perspective_h
  (+ opens the left side, - the right), -1..1, applied after rotation, or null to keep.
  For architecture and streets whose verticals should be parallel use upright (its
  rotate_deg goes with it); a little less than the full value looks natural on tall
  buildings. Leave leaning trees, mountains, portraits and strong looking-up views alone:
  the correction stretches one end of the picture and costs its edges.
- crop: {x, y, w, h, aspect} in 0..1 of the levelled frame (image 1), or "none", or null to
  keep. Crop to strengthen the composition (horizon off-centre, distractions at the
  edges out); keep at least 30 % of each side. aspect: "3:2", "4:3", "1:1", "16:9", "4:5",
  ... must match w/h in pixels, or null for free.
people (when there are faces), in 0..1 of image 1: head = [left, crown, right, chin], which
way the face is turned, and where joints would be if the person stands upright (an estimate
from the head size: check it on the picture). For people:
- never cut a face; keep a little space above the head, or go in close on purpose;
- lower edge between joints (chest, waist, mid-thigh, mid-shin), never at the neck, elbows,
  wrists, knees or ankles; hands and feet whole or clearly out;
- more space in front of the face than behind it when it is turned; for a group, even
  margins on both sides.
Answer with one JSON object only:
{"rotate_deg": float | null, "perspective_v": float | null, "perspective_h": float | null,
 "crop": {"x": f, "y": f, "w": f, "h": f, "aspect": str | null}
 | "none" | null, "reason": str}"""


class FramingTask(AITask[FramingRequest, FramingPlan]):
    name = "framing"
    output = FramingPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: FramingRequest) -> tuple[str, list[bytes]]:
        data = req.model_dump(mode="json", exclude={"thumbnails", "prompt", "faces", "bird"})
        if req.faces:
            shown = _shown(req.level, req.upright, req.correct_perspective)
            data["people"] = [p.row() for p in locate(req.faces, req.width, req.height, shown)]
        if req.bird:
            shown = _shown(req.level, req.upright, req.correct_perspective)
            data["bird"] = locate_bird(req.bird, req.width, req.height, shown)
        lines = [json.dumps(data)]
        if req.bird:
            lines.append(
                "bird (0..1 of image 1): keep it whole or go in close on purpose; the eye near "
                "a third, more room in the direction it looks or flies than behind it.")
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: FramingRequest, out: FramingPlan) -> None:
        if "rotate_deg" in req.locked and out.rotate_deg is not None and \
                abs(out.rotate_deg - req.current.rotate_deg) > 1e-6:
            raise TaskError("rotate_deg is locked by the user; answer null")
        for f in ("perspective_v", "perspective_h"):
            new = getattr(out, f)
            if f in req.locked and new is not None and abs(new - getattr(req.current, f)) > 1e-6:
                raise TaskError(f"{f} is locked by the user; answer null")
        if "crop" in req.locked and out.crop is not None:
            raise TaskError("crop is locked by the user; answer null")
        c = out.crop
        if isinstance(c, CropBox):
            if c.x + c.w > 1 + 1e-6 or c.y + c.h > 1 + 1e-6:
                raise TaskError("crop box must stay inside the frame (x + w <= 1, y + h <= 1)")
            if c.w < MIN_CROP_SIDE or c.h < MIN_CROP_SIDE:
                raise TaskError(f"crop must keep at least {MIN_CROP_SIDE:.0%} of each side")
            if c.aspect is not None:
                if c.aspect not in ASPECTS:
                    raise TaskError(f"unknown aspect {c.aspect!r}; use one of "
                                    f"{sorted(ASPECTS)} or null")
                px = (c.w * req.width) / (c.h * req.height)
                if abs(px / ASPECTS[c.aspect] - 1) > 0.02:
                    raise TaskError(f"crop is {px:.3f}:1 in pixels, not {c.aspect}")
            geo = _straightened(req.current, out)
            cut = cut_faces(locate(req.faces, req.width, req.height, geo),
                            (c.x, c.y, c.w, c.h))
            if cut:
                raise TaskError("the crop cuts through face "
                                + ", ".join(str(i + 1) for i in cut)
                                + " (order of `people`); keep faces whole")

    def fallback(self, req: FramingRequest) -> FramingPlan:
        lv, up = req.level, req.upright
        if (req.correct_perspective and up.get("confidence", 0.0) >= RULE_MIN_CONFIDENCE
                and "perspective_v" not in req.locked
                and abs(up["rotate_deg"]) <= RULE_MAX_ROTATE):
            return FramingPlan(
                rotate_deg=None if "rotate_deg" in req.locked else round(up["rotate_deg"], 2),
                perspective_v=round(up["perspective_v"], 3),
                reason=f"rule: {up['lines']} vertical lines made parallel "
                       f"(they converged by {up['convergence_deg']:.1f} deg)")
        deg = float(lv.get("rotate_deg") or 0.0)
        ok = (lv.get("confidence", 0.0) >= RULE_MIN_CONFIDENCE and 0.2 <= abs(deg)
              <= RULE_MAX_ROTATE and "rotate_deg" not in req.locked)
        plan = FramingPlan(
            rotate_deg=round(deg, 2),
            reason=f"rule: level by the {lv.get('source')} "
                   f"({deg:+.2f} deg, confidence {lv['confidence']:.2f})") if ok else \
            FramingPlan(reason="rule: no confident tilt measurement; keep as is")
        if req.bird and "crop" not in req.locked and req.current.crop is None:
            geo = _straightened(req.current, plan)
            crop = suggest(locate_bird(req.bird, req.width, req.height, geo))
            if crop:
                plan.crop = CropBox(**dict(zip("xywh", crop, strict=True)))
                plan.reason += "; crop: the bird's eye on a third, room where it looks"
        return plan

    def confidence(self, req: FramingRequest, out: FramingPlan) -> float:
        """How sure the measurement is; a small or missing tilt is safe to leave."""
        if out.perspective_v is not None:
            return min(0.9, float(req.upright["confidence"]))
        tilt = abs(float(req.level.get("rotate_deg") or 0.0))
        if tilt < 0.2 or req.level.get("confidence", 0.0) < 0.2:
            return 0.9
        if tilt > RULE_MAX_ROTATE:
            return 0.4
        return round(min(0.9, 0.3 + 0.6 * float(req.level["confidence"])), 2)

    def dump(self, req: FramingRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> FramingRequest:
        return FramingRequest.model_validate({**data, "thumbnails": images})


FRAMING_TASK = register_task(FramingTask())


def _shown(level: dict, upright: dict, correct_perspective: bool) -> GeometryParams:
    """The correction image 1 is shown with: the measured one."""
    if correct_perspective and upright.get("confidence", 0.0) >= RULE_MIN_CONFIDENCE:
        return GeometryParams(rotate_deg=upright["rotate_deg"],
                              perspective_v=upright["perspective_v"])
    return GeometryParams(rotate_deg=level.get("rotate_deg") or 0.0)


def _straightened(current: GeometryParams, plan: FramingPlan) -> GeometryParams:
    """`current` with the plan's rotation and perspective."""
    return current.model_copy(update={
        f: v for f in ("rotate_deg", "perspective_v", "perspective_h")
        if (v := getattr(plan, f)) is not None})


def _lines_jpeg(img: np.ndarray, max_side: int = 1024) -> bytes:
    import cv2

    from lumora.ai.frames import downscale
    from lumora.ai.request import encode_jpeg
    from lumora.core.io import to_display
    from lumora.single.level import MAX_TILT, _segments

    disp = np.ascontiguousarray(to_display(downscale(img, max_side)), np.float32)
    segs, s, _, _ = _segments(img, max_side)
    k = disp.shape[1] / (img.shape[1] * s)
    for x0, y0, x1, y1 in segs:
        a = np.degrees(np.arctan2(y1 - y0, x1 - x0))
        a = (a + 90) % 180 - 90
        col = (1.0, 0.9, 0.1) if abs(a) <= MAX_TILT else (0.1, 0.9, 1.0) \
            if abs(abs(a) - 90) <= MAX_TILT else None
        if col:
            cv2.line(disp, (int(x0 * k), int(y0 * k)), (int(x1 * k), int(y1 * k)), col, 1,
                     cv2.LINE_AA)
    return encode_jpeg(disp)


def _levelled_jpeg(img: np.ndarray, geometry: GeometryParams, max_side: int = 1024) -> bytes:
    import cv2

    from lumora.ai.frames import downscale
    from lumora.ai.request import encode_jpeg
    from lumora.core.io import to_display
    from lumora.single.lens import apply_geometry

    small = apply_geometry(downscale(img, max_side), geometry)
    disp = np.ascontiguousarray(to_display(small), np.float32)
    h, w = disp.shape[:2]
    for t in (1 / 3, 2 / 3):
        cv2.line(disp, (int(w * t), 0), (int(w * t), h - 1), (1, 1, 1), 1)
        cv2.line(disp, (0, int(h * t)), (w - 1, int(h * t)), (1, 1, 1), 1)
    return encode_jpeg(disp)


def build_framing_request(img: np.ndarray, current: GeometryParams | None = None,
                          locked: list[str] | None = None, prompt: str | None = None,
                          full_size: tuple[int, int] | None = None,
                          faces: list | None = None, upright: bool = False,
                          bird=None) -> FramingRequest:
    from lumora.single.level import estimate_level, estimate_upright, for_portrait

    bad = [f for f in (locked or []) if f not in LOCKABLE]
    if bad:
        raise ValueError(f"unknown lockable fields {bad}; use {LOCKABLE}")
    lv, up = estimate_level(img), estimate_upright(img)
    if faces:
        lv = for_portrait(lv)
    h, w = full_size or img.shape[:2]
    return FramingRequest(width=w, height=h, level=lv, upright=up,
                          correct_perspective=upright, current=current or GeometryParams(),
                          locked=sorted(set(locked or [])), prompt=prompt,
                          faces=[f.landmarks for f in faces or []],
                          bird=bird.to_json() if bird is not None else None,
                          thumbnails=[_lines_jpeg(img),
                                      _levelled_jpeg(img, _shown(lv, up, upright))])


def apply_framing(params: EditParams, plan: FramingPlan, locked: list[str] | None = None
                  ) -> EditParams:
    """New params with the plan's geometry; locked fields and nulls keep their values."""
    locked = set(locked or [])
    g = params.geometry
    upd: dict[str, Any] = {}
    for f in ("rotate_deg", "perspective_v", "perspective_h"):
        if getattr(plan, f) is not None and f not in locked:
            upd[f] = float(getattr(plan, f))
    if plan.crop is not None and "crop" not in locked:
        c = plan.crop
        upd["crop"] = None if c == "none" else (c.x, c.y, c.w, c.h)
    return params.model_copy(update={"geometry": g.model_copy(update=upd)})


# ---- workflow: request folders and the edit session ------------------------------------
# Framing decisions are states in the photo's edit session (lumora.ai.session), like
# grading turns; the user's own geometry is a manual change whose fields are locked there.

def locked_geometry(session) -> list[str]:
    """Geometry fields the user set by hand (session locks `geometry.<field>`)."""
    from lumora.ai.plan import is_locked

    return [f for f in LOCKABLE if is_locked(f"geometry.{f}", session.state.locks)]


def _record(session, base_id: str, plan: FramingPlan, decided_by: str, prompt: str | None,
            locked: list[str]):
    params = apply_framing(session.node(base_id).params, plan, locked)
    return session.add_node("ai", params=params, by=decided_by, parent=base_id,
                            label="framing", prompt=prompt, extra={
                                "task": "framing", "plan": plan.model_dump(mode="json"),
                                "locked": locked})


def _result(session, node, out, branched: bool = False) -> dict[str, Any]:
    res: dict[str, Any] = {"image": str(session.image), "node": node.id,
                           "head": session.state.head, "decided_by": node.by,
                           "geometry": node.params.geometry.model_dump(mode="json"),
                           "branched": branched}
    if session.faces():
        h, w = session.frame().data.shape[:2]
        g = node.params.geometry
        res["checks"] = advice(locate([f.landmarks for f in session.faces()], w, h, g), g.crop)
    elif session.birds():
        h, w = session.frame().data.shape[:2]
        g = node.params.geometry
        res["checks"] = bird_advice(locate_bird(session.birds()[0].to_json(), w, h, g), g.crop)
    if "plan" in node.extra:
        res["plan"] = node.extra["plan"]
    if out:
        res["output"] = str(session.render(out, node.id))
    return res


def _load_preview(image):
    from lumora.core.raw import load

    return load(image, half_size=True)


def _build(session, head, locked: list[str], prompt: str | None, upright: bool
           ) -> FramingRequest:
    from lumora.single.lens import apply_lens

    img = apply_lens(session.frame().data, head.params.lens)  # bent lines are not level lines
    return build_framing_request(img, head.params.geometry, locked, prompt,
                                 faces=session.faces(), upright=upright,
                                 bird=next(iter(session.birds()), None))


def _locks(session, locked: list[str] | None) -> list[str]:
    return sorted(set(locked or []) | set(locked_geometry(session)))


def prepare_framing(image, prompt: str | None = None, locked: list[str] | None = None,
                    upright: bool = False):
    """Write a framing request (from the current state) for an external AI."""
    from lumora.ai import external
    from lumora.ai.session import EditSession

    s = EditSession.open(image)
    head = s._ensure_root() and s.node()
    lk = _locks(s, locked)
    req = _build(s, head, lk, prompt, upright)
    return external.prepare(FRAMING_TASK, req, s.dir_for(s.image) / "requests", context={
        "image": str(s.image), "node": head.id})


def submit_framing(request_dir, answer, decided_by: str = "external", out=None
                   ) -> dict[str, Any]:
    """Validate a framing answer and add it as a state after the request's state.

    If the edit moved on meanwhile, the answer becomes a branch (`branched` is true).
    """
    from pathlib import Path

    from lumora.ai import external
    from lumora.ai.session import EditSession

    task, req, plan, ctx = external.submit(Path(request_dir), answer)
    if task.name != "framing":
        raise TaskError(f"{request_dir} is a '{task.name}' request, not a framing request")
    s = EditSession.open(ctx["image"])
    base = ctx.get("node") or s._ensure_root().id
    branched = s.state.head != base
    node = _record(s, base, plan, decided_by, req.prompt, req.locked)
    return _result(s, node, out, branched)


def auto_framing(image, prompt: str | None = None, locked: list[str] | None = None,
                 provider: str | None = None, plan: dict | None = None,
                 decided_by: str = "external", out=None, upright: bool = False
                 ) -> dict[str, Any]:
    """Decide with a direct plan, a built-in provider chain, or the rule; record the state."""
    from lumora.ai.session import EditSession
    from lumora.ai.task import run_task

    s = EditSession.open(image)
    head = s._ensure_root() and s.node()
    lk = _locks(s, locked)
    req = _build(s, head, lk, prompt, upright)
    if plan is not None:
        p, by = FRAMING_TASK.parse(req, json.dumps(plan)), decided_by
    elif provider is not None:
        from lumora.ai.providers import build_chain

        res = run_task(FRAMING_TASK, req, build_chain(provider, folder=s.image.parent,
                                                         task=FRAMING_TASK.name))
        p, by = res.output, res.provider
    else:
        p, by = FRAMING_TASK.fallback(req), "rule"
    res = _result(s, _record(s, head.id, p, by, prompt, lk), out)
    if by == "rule":
        res["confidence"] = FRAMING_TASK.confidence(req, p)
    return res


def set_geometry(image, rotate_deg: float | None = None,
                 crop: tuple[float, float, float, float] | None = None,
                 clear_crop: bool = False, unlock: list[str] | None = None,
                 out=None, perspective_v: float | None = None,
                 perspective_h: float | None = None) -> dict[str, Any]:
    """The user's own straighten, perspective and crop. Fields set here are locked for the
    AI until unlocked."""
    from lumora.ai.session import EditSession

    bad = [f for f in (unlock or []) if f not in LOCKABLE]
    if bad:
        raise ValueError(f"unknown lockable fields {bad}; use {LOCKABLE}")
    s = EditSession.open(image)
    changes: dict[str, Any] = {}
    for f, v in (("rotate_deg", rotate_deg), ("perspective_v", perspective_v),
                 ("perspective_h", perspective_h)):
        if v is not None:
            changes[f"geometry.{f}"] = float(v)
    if crop is not None or clear_crop:
        changes["geometry.crop"] = None if clear_crop else list(crop)  # type: ignore[arg-type]
    if changes:
        GeometryParams.model_validate({**s.current().geometry.model_dump(), **{
            k.split(".", 1)[1]: v for k, v in changes.items()}})  # clear error before writing
        node = s.tweak(changes, note="geometry: " + ", ".join(
            k.split(".", 1)[1] for k in changes))
    else:
        node = s._ensure_root() and s.node()
    if unlock:
        s.unlock(*(f"geometry.{f}" for f in unlock))
    res = _result(s, node, out)
    res["locked"] = locked_geometry(s)
    measured = s.measure(node.id)
    measured["checks"] = measured["checks"] + res.get("checks", [])
    res.update(measured)
    return res
