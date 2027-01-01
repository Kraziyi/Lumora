"""The edit session itself: its states on disk, the lock, and the turns of an AI."""

from __future__ import annotations

import functools
import json
import os
import re
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, field_validator

from lumora.ai import external
from lumora.ai.answer import EDIT, Answer
from lumora.ai.plan import (
    EditPlan,
    Finish,
    apply_stages,
    changed_paths,
    drop_light,
    flatten,
    is_locked,
    lock_violations,
)
from lumora.ai.request import Turn, build_request
from lumora.ai.session.repair_checks import check_repairs
from lumora.ai.session.views import PREVIEW_SIDE, Views
from lumora.ai.task import TaskError, run_task
from lumora.core.frames import downscale
from lumora.core.names import UnknownName, leaf_paths, unknown
from lumora.core.params import (
    EditParams,
    EffectsParams,
    GeometryParams,
    RetouchParams,
    ToneParams,
    current_path,
)

SESSION_VERSION = "lumora.session/3"
CHECK_SIDE = 512  # "did the change land?" preview after a submitted turn (#72)
CAMERA_SIDE = 512  # the camera's own rendering, kept for "not worse than the camera" checks
MASK_MOST_PCT = 80  # a cut-out thing that fills more of the photo is worth a doubt
IMPROVE_PROMPT = ("Look at the current state critically and improve it (or keep it if it is "
                  "already good).")
NodeKind = Literal["root", "ai", "stage", "variant", "user", "strength", "merge", "sync",
                   "script"]


class Rating(BaseModel):
    good: bool | None = None
    note: str = ""


class Node(BaseModel):
    id: str
    parent: str | None = None
    kind: NodeKind
    by: str
    at: datetime
    params: EditParams
    turn: int | None = None
    prompt: str | None = None
    label: str = ""  # stage name, variant label or a summary of a manual change
    plan: EditPlan | None = None  # the turn's whole plan (variants: that variant's plan)
    stage: int | None = None  # how many stages of `plan` this node includes (1-based)
    base: str | None = None  # the node the turn started from
    message: str = ""
    suggestions: list[str] = []
    warnings: list[str] = []
    changed: list[str] = []  # fields that differ from the parent
    rating: Rating | None = None
    extra: dict[str, Any] = {}  # merge nodes: {tool, inputs, params, plan, outputs}

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "parent": self.parent, "kind": self.kind, "by": self.by,
                "turn": self.turn, "prompt": self.prompt, "label": self.label,
                "intent": self.plan.intent if self.plan else "", "message": self.message,
                "changed": self.changed[:20], "warnings": self.warnings,
                "rating": self.rating.model_dump() if self.rating else None,
                **({"finish": self.extra["finish"]} if "finish" in self.extra else {}),
                # light added or moved: some competitions want to know
                **({} if self.params.light.is_identity() else {"relit": True})}


class SessionState(BaseModel):
    version: str = SESSION_VERSION
    image: str
    nodes: dict[str, Node] = {}
    head: str | None = None
    locks: list[str] = []
    feedback: list[str] = []
    turns: int = 0
    next_id: int = 0
    pending_clarify: dict[str, Any] | None = None
    guide: list[str] = []  # guide fragment ids chosen for this photo (#167)
    caption: dict[str, Any] | None = None  # confirmed by the user; written into exports
    caption_suggestion: dict[str, Any] | None = None  # from the `caption` task; never written
    old_raw_area: bool = False  # masks and spots were placed on the RAW crop of session/2

    @field_validator("locks")
    @classmethod
    def _current_locks(cls, v: list[str]) -> list[str]:
        """A lock saved under a former parameter name still holds."""
        return [current_path(p) for p in v]


def _parse_value(current: Any, value: Any) -> Any:
    """'+0.3' / '-0.2' are relative to the current number; anything else is absolute."""
    if isinstance(value, str) and value[:1] in "+-" and isinstance(current, (int, float)):
        try:
            return current + float(value)
        except ValueError:
            pass
    return value


def _set_path(d: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        if not isinstance(cur.get(k), dict):
            raise KeyError(path)
        cur = cur[k]
    if keys[-1] not in cur:
        raise KeyError(path)
    cur[keys[-1]] = _parse_value(cur[keys[-1]], value)


def _seen_masks(masks: dict[str, np.ndarray], g) -> dict[str, np.ndarray]:
    """`masks` of the photo's own frame without what the framing `g` leaves out."""
    import cv2

    from lumora.single.lens import source_points

    seen: dict[tuple[int, int], np.ndarray] = {}
    out = {}
    for name, m in masks.items():
        h, w = m.shape[:2]
        if (h, w) not in seen:
            corners = source_points([(0, 0), (1, 0), (1, 1), (0, 1)], g, w, h) * (w, h)
            area = np.zeros((h, w), np.float32)
            cv2.fillConvexPoly(area, np.round(corners).astype(np.int32), 1.0)
            seen[h, w] = area
        out[name] = np.asarray(m, np.float32) * seen[h, w]
    return out


def _without_grain(p: EditParams) -> EditParams:
    """`p` without the grain it asks for: a wanted look, not damage to warn about."""
    return p.model_copy(update={"film": p.film.model_copy(update={"grain": 0.0}),
                                "effects": p.effects.model_copy(update={"grain": 0.0})})


LOCK_TIMEOUT = 30.0  # seconds to wait for another process
LOCK_STALE = 120.0  # a lock file older than this is left over from a crashed process


class SessionBusy(RuntimeError):
    """Another process kept the session locked for too long."""


@contextmanager
def _file_lock(path: Path, timeout: float = LOCK_TIMEOUT) -> Iterator[None]:
    """Cross-platform exclusive lock: an O_EXCL lock file next to the session."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > LOCK_STALE:
                    path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise SessionBusy(f"{path.parent} is locked by another process") from None
            time.sleep(0.05)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


TASTE_FILE = "taste.md"
TASTE_PROMPT_CHARS = 2000  # the newest notes are what a model sees


def taste_path(folder: Path | str) -> Path:
    from lumora.core.state import state_dir

    return state_dir(folder) / TASTE_FILE


def read_taste(folder: Path | str) -> str:
    """The photographer's taste notes for a folder (ratings and notes added by hand)."""
    p = taste_path(folder)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def add_taste(folder: Path | str, note: str, source: str = "") -> Path:
    """Append one line to the folder's taste notes; every later AI turn there sees it."""
    p = taste_path(folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = f"- {datetime.now():%Y-%m-%d} {note.strip()}" + (f" [{source}]" if source else "")
    with p.open("a", encoding="utf-8") as f:
        f.write(line.replace("\n", " ") + "\n")
    return p


def _upgrade(state: SessionState) -> SessionState:
    """Version 1 stored white_balance.tint with the opposite sign: + turned the picture
    green. Turn it round so that old edits look the same. Up to version 2 many RAW files were
    cropped a little off the camera's frame: such edits keep that crop, as their spots, masks
    and crops are positions on it."""
    from lumora.core.raw import is_raw

    if state.version == "lumora.session/1":
        for n in state.nodes.values():
            wb = n.params.white_balance
            if wb.tint:
                n.params = n.params.model_copy(update={
                    "white_balance": wb.model_copy(update={"tint": -wb.tint})})
    if state.version in ("lumora.session/1", "lumora.session/2"):
        state.old_raw_area = bool(state.nodes) and is_raw(Path(state.image))
        state.version = SESSION_VERSION
    return state


def _find_scripted(state: SessionState, d: Path) -> SessionState:
    """The stored changes of scripted steps lie beside the session, also after the photo's
    folder was moved."""
    for n in state.nodes.values():
        for st in n.params.scripted:
            if not Path(st.file).is_file():
                st.file = str(d / "scripted" / st.id / re.split(r"[\\/]", st.file)[-1])
    return state


def _read_state(p: Path) -> SessionState:
    for attempt in range(20):  # Windows: the file may be mid-replace for a moment
        try:
            state = SessionState.model_validate_json(p.read_text(encoding="utf-8"))
            return _find_scripted(_upgrade(state), p.parent)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)
    raise AssertionError("unreachable")


def _mutation(fn):
    """Run a state change under the session lock, on the latest state from disk."""

    @functools.wraps(fn)
    def wrapper(self: EditSession, *args, **kwargs):
        with self.transaction():
            return fn(self, *args, **kwargs)

    return wrapper


class EditSession(Views):
    """A person and an AI editing one photo together. See the module docstring.

    Every change runs under a lock file and starts from the state on disk, so several
    processes (an agent, a UI, a batch job) can work on the same photo without losing states.
    """

    def __init__(self, image: Path, state: SessionState):
        self.image = image
        self.state = state
        self._frame = None
        self._camera: np.ndarray | None | bool = False  # False: not looked up yet
        self._level: dict[str, Any] | None = None  # tilt of the photo itself
        self._masks: dict[str, np.ndarray] | None = None
        self._faces: list | None = None
        self._birds: list | None = None
        self._blemish_cache: dict[tuple, Any] = {}
        self._depth = 0

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Lock the session, reload it from disk, and save it at the end (re-entrant)."""
        if self._depth:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        d = self.dir_for(self.image)
        with _file_lock(d / "session.lock"):
            p = d / "session.json"
            if p.exists():
                self.state = _read_state(p)
            self._depth = 1
            try:
                yield
                self._write_state()
            finally:
                self._depth = 0

    # ---- storage ----------------------------------------------------------------------

    @staticmethod
    def dir_for(image: Path | str) -> Path:
        from lumora.core.state import state_dir_for

        image = Path(image).resolve()
        return state_dir_for(image) / "sessions" / image.name

    @classmethod
    def open(cls, image: Path | str) -> EditSession:
        image = Path(image).resolve()
        p = cls.dir_for(image) / "session.json"
        if p.exists():
            return cls(image, _read_state(p))
        s = cls(image, SessionState(image=str(image)))
        s._migrate_v1()
        return s

    def save(self) -> Path:
        """Write the state (inside a transaction this happens when it ends)."""
        if self._depth:
            return self.dir_for(self.image) / "session.json"
        with _file_lock(self.dir_for(self.image) / "session.lock"):
            return self._write_state()

    def _write_state(self) -> Path:
        p = self.dir_for(self.image) / "session.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")
        for attempt in range(20):  # Windows refuses to replace a file a reader has open
            try:
                tmp.replace(p)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)
        return p

    def _migrate_v1(self) -> None:
        from lumora.ai.edit import EditHistory

        legacy = EditHistory.path_for(self.image)
        if not legacy.exists():
            return
        with self.transaction():
            if self.state.nodes:  # another process migrated it meanwhile
                return
            self._migrate_steps(EditHistory.open(self.image))

    def _migrate_steps(self, h) -> None:
        parent = self._add(Node(id="", kind="root", by="migrated", at=datetime.now(),
                                params=EditParams(), label="v1 history start"))
        for step in h.steps:
            by_hand = step.decided_by == "user" and not step.plan
            parent = self._add(Node(
                id="", parent=parent.id, kind="user" if by_hand else "ai",
                by=step.decided_by, at=step.at, params=step.params, prompt=step.prompt,
                plan=step.plan, base=parent.id, warnings=step.warnings,
                label="" if step.task == "grading" else step.task,
                extra={"task": step.task, **(step.detail or {})} if step.detail else {},
                turn=self._next_turn()))
            if step.task == "geometry" and by_hand and step.detail:  # v1 geometry locks
                for f in step.detail.get("set", []):
                    self.lock(f"geometry.{f}")
                if step.detail.get("unlock"):
                    self.unlock(*(f"geometry.{f}" for f in step.detail["unlock"]))
        self.state.head = parent.id

    # ---- tree -------------------------------------------------------------------------

    def node(self, node_id: str | None = None) -> Node:
        node_id = node_id or self.state.head
        if node_id is None:
            raise KeyError("this photo has no edit yet")
        if node_id in self.state.nodes:
            return self.state.nodes[node_id]
        known = list(self.state.nodes)
        if not known:
            raise UnknownName(f"no state '{node_id}': this photo has no edit yet")
        raise UnknownName(f"no state '{node_id}' in this edit; its states are "
                          f"{', '.join(known[-8:])}"
                          + (f" and {len(known) - 8} older ones" if len(known) > 8 else "")
                          + "; edit_log (lumora ai log) describes them")

    @property
    def root(self) -> Node | None:
        """The root of HEAD's tree (a re-run merge starts a new tree in the same session)."""
        if self.state.head in self.state.nodes:
            return self.path()[0]
        return next((n for n in self.state.nodes.values() if n.parent is None), None)

    def roots(self) -> list[Node]:
        return [n for n in self.state.nodes.values() if n.parent is None]

    def current(self) -> EditParams:
        """Parameters of the head state (identity for a photo that was never edited)."""
        return self.node().params if self.state.head else EditParams()

    def path(self, node_id: str | None = None) -> list[Node]:
        out = []
        n: Node | None = self.node(node_id) if self.state.head or node_id else None
        while n is not None:
            out.append(n)
            n = self.state.nodes.get(n.parent) if n.parent else None
        return out[::-1]

    def children(self, node_id: str) -> list[Node]:
        return [n for n in self.state.nodes.values() if n.parent == node_id]

    def _next_turn(self) -> int:
        self.state.turns += 1
        return self.state.turns

    def _add(self, node: Node) -> Node:
        check_repairs(self, node)
        node.id = f"n{self.state.next_id}"
        self.state.next_id += 1
        if node.parent and not node.changed:
            node.changed = changed_paths(self.node(node.parent).params, node.params)
        self.state.nodes[node.id] = node
        return node


    def _ensure_root(self) -> Node:
        if self.root is not None:
            return self.root
        from lumora.core.raw import is_raw
        from lumora.single.grading import auto_tone, face_exposure, face_say, merge_auto_tone

        img = self.frame().data
        skin, say = None, face_say(self.faces(), img.shape)
        if say:  # portraits: expose for the skin (#183)
            from lumora.masks.portrait import portrait_masks

            skin = portrait_masks(img, self.faces(), ("skin",)).get("skin")
        # outside the lock from here on. A finished picture (the camera's JPEG) and a RAW,
        # which gets the look of the camera's JPEG, keep the exposure the photographer
        # chose: a face may lift it, never darken it. Only a file without a look of its own is
        # exposed by its histogram.
        extra: dict[str, Any] = {}
        label = "as the camera rendered it"
        if is_raw(self.image):
            from lumora.single.camera_look import start_look
            from lumora.single.render import render

            look, how = start_look(img, self.camera_view(CAMERA_SIDE))
            extra["base_look"] = how
            params = EditParams(base=look)
            if how["decided_by"] == "general":
                label = "general camera look with half the automatic exposure"
                ev = auto_tone(img).tone.exposure_ev / 2
                params = params.model_copy(update={"tone": ToneParams(exposure_ev=round(ev, 3))})
            shown = render(downscale(img, CAMERA_SIDE), params, meta=self.frame().exif)
        elif self.image.suffix.lower() in (".tif", ".tiff"):
            label = "neutral start with per-image auto exposure"
            params, shown = merge_auto_tone(EditParams(), auto_tone(img, skin=skin, say=say)), None
        else:
            params, shown = EditParams(), img
        if skin is not None and shown is not None:
            own = extra.get("base_look", {}).get("decided_by") != "general"
            ev = face_exposure(shown, skin, say, darken=not own)
            if ev:
                params = params.model_copy(update={"tone": params.tone.model_copy(update={
                    "exposure_ev": round(params.tone.exposure_ev + ev, 3)})})
            else:
                skin = None
        if self.birds():  # a look must not recolour the bird (#121)
            params = params.model_copy(update={
                "protect": params.protect.model_copy(update={"feathers": 1.0})})
        if is_raw(self.image):  # cameras correct the lens in their own JPEGs
            from lumora.single import lens_profile

            profile, note = lens_profile.lookup(self.frame().exif or {}, *img.shape[1::-1])
            params = params.model_copy(update={
                "lens": params.lens.model_copy(update={"profile": profile})})
            extra["lens_profile"] = {"decided_by": "profile" if profile else "none",
                                     "note": note}
        with self.transaction():
            if self.root is not None:
                return self.root
            root = self._add(Node(id="", kind="root", by="rule", at=datetime.now(),
                                  params=params, extra=extra,
                                  label=label
                                  + (" (exposed for the skin)" if skin is not None else "")))
            self.state.head = root.id
        return root

    # ---- images -----------------------------------------------------------------------

    def frame(self):
        if self._frame is None:
            from lumora.core.raw import load

            self._frame = load(self.image, half_size=True,
                               old_area=self.state.old_raw_area)
        return self._frame

    def masks(self) -> dict[str, np.ndarray]:
        """Named semantic masks and depth of the photo (lumora.masks.semantic), cached."""
        if self._masks is None:
            from lumora.masks.semantic import compute_masks

            ms = compute_masks(self.frame().data, faces=self._faces, birds=self.birds())
            self._masks, self._faces = {**ms.masks, **self._own_masks()}, list(ms.faces or [])
        return self._masks

    def birds(self) -> list:
        """Birds found on the photo, the main one first (empty without the detector's
        weights)."""
        if self._birds is None:
            from lumora.masks.bird import detect_birds

            birds, by = detect_birds(self.frame().data)
            self._birds = birds if by == "model" else []
        return list(self._birds)

    def _own_masks(self) -> dict[str, np.ndarray]:
        """Masks cut out for this photo with `add_mask`; they win over computed ones."""
        import cv2

        h, w = self.frame().data.shape[:2]
        out = {}
        for p in sorted((self.dir_for(self.image) / "masks").glob("*.png")):
            m = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
            if m is not None:
                m = m.astype(np.float32) / 65535
                out[p.stem] = m if m.shape == (h, w) else cv2.resize(m, (w, h))
        return out

    def add_mask(self, name: str, points=(), exclude=(), box=None, remove: bool = False,
                 download: bool = False) -> dict[str, Any]:
        """Cut out what lies under `points` (or in `box`) and keep it as named mask `name`.

        Coordinates are 0..1 of the photo as the current state shows it (straightened and
        cropped); the mask itself belongs to the untouched photo."""
        import re

        import cv2

        from lumora.core.frames import thumbnail_jpeg
        from lumora.masks import segment
        from lumora.single.lens import source_points

        if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name):
            raise ValueError(f"mask name {name!r}: use a-z, 0-9 and _, starting with a letter")
        path = self.dir_for(self.image) / "masks" / f"{name}.png"
        if remove:
            if not path.exists():
                raise ValueError(f"no mask {name!r} was cut out for this photo")
            path.unlink()
            self._masks = None
            return {"removed": name}
        if len(points) + len(exclude) > 32:
            raise ValueError("at most 32 points")
        if any(not 0 <= v <= 1 for p in [*points, *exclude, *([box] if box else [])] for v in p):
            raise ValueError("coordinates are 0..1 of the photo")
        if download:
            segment.download()
        if not segment.ready():
            raise ValueError("the segmentation model is not downloaded; call segment_object "
                             "once with models: true to fetch it (41 MB)")
        img = self.frame().data
        h, w = img.shape[:2]
        head = self.node() if self.state.head else None
        geo = head.params.geometry if head else None

        def back(pts):
            return [tuple(np.clip(p, 0, 1).tolist())
                    for p in source_points(np.array(pts, float).reshape(-1, 2), geo, w, h)]

        if box is not None:
            x, y, bw, bh = box
            c = np.array(back([(x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)]))
            box = (*c.min(0).tolist(), *(c.max(0) - c.min(0)).tolist())
        m = segment.segment(img, back(points), back(exclude), box)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", (np.clip(m, 0, 1) * 65535 + 0.5).astype(np.uint16))
        path.write_bytes(buf.tobytes())
        if self._masks is not None:
            self._masks[name] = m
        look = self.dir_for(self.image) / "previews" / f"mask_{name}.jpg"
        look.parent.mkdir(parents=True, exist_ok=True)
        look.write_bytes(thumbnail_jpeg(img * (0.12 + 0.88 * m[..., None]), 768))
        out = {"name": name, "coverage_pct": round(float(m.mean() * 100), 1),
               "use": f"local target '{name}'", "images": [str(look)]}
        if points and out["coverage_pct"] > MASK_MOST_PCT:
            # points on two people came back as everything around them
            out["warnings"] = [f"the mask takes in {out['coverage_pct']:.0f} % of the photo: "
                               "look whether it is the thing you pointed at or what lies "
                               "around it. For several things, one point on each or one "
                               "mask each often works better"]
        return out

    def faces(self) -> list:
        """Faces found on the photo (empty without the face detector's weights)."""
        if self._faces is None:
            from lumora.masks.portrait import detect_faces

            self._faces = list(detect_faces(self.frame().data)[0])
        return list(self._faces)

    def blemishes(self, sensitivity: float, keep_moles: bool = True, body: bool = False,
                  freckles: float = 1.0, mole_heal: Sequence[tuple[float, float]] = ()):
        """Blemishes on the faces (and, with body, the other skin) of the source frame
        (lumora.single.blemish), cached. With keep_moles, the moles at `mole_heal` points
        are healed anyway."""
        from lumora.single import blemish

        heal_moles = tuple((round(float(x), 5), round(float(y), 5)) for x, y in mole_heal)
        key = (round(float(sensitivity), 4), bool(keep_moles), bool(body),
               round(float(freckles), 4), heal_moles if keep_moles else ())
        if key not in self._blemish_cache:
            self._blemish_cache[key] = blemish.detect_blemishes(
                self.frame().data, self.masks(), self.faces(), sensitivity,
                include_moles=list(heal_moles) if keep_moles else True,
                include_body=bool(body),
                freckles=float(freckles))
        return self._blemish_cache[key]

    def stray_hairs(self, sensitivity: float):
        """Stray hairs near the faces of the source frame (lumora.single.stray_hair)."""
        from lumora.single.stray_hair import detect_stray_hairs

        key = ("hair", round(float(sensitivity), 4))
        if key not in self._blemish_cache:
            self._blemish_cache[key] = detect_stray_hairs(
                self.frame().data, self.masks(), self.faces(), sensitivity)
        return self._blemish_cache[key]


    def _masks_for(self, params: EditParams) -> dict[str, np.ndarray] | None:
        from lumora.masks.render import named_in

        if (any(named_in(la.mask) for la in params.local) or params.retouch != RetouchParams()
                or params.protect.skin > 0 or params.protect.feathers > 0
                or params.light.haze > 0
                or any(r.mask is not None and named_in(r.mask) for r in params.light.rays)
                or any(x.mask is not None and named_in(x.mask) for x in params.scripted)
                or params.deblur.amount > 0 or params.lens.defringe_mask
                or ((params.ground.clean > 0 or params.ground.debris > 0)
                    and named_in(params.ground.mask))):
            return self.masks()
        return None


    # ---- what the AI sees -------------------------------------------------------------

    def _describe_step(self, n: Node) -> str:
        who = "photographer (by hand)" if n.kind == "user" else n.by
        head = f"{n.id} [{who}]"
        if n.kind == "user":
            parent = self.node(n.parent).params if n.parent else EditParams()
            a, b = flatten(parent.model_dump(mode="json")), flatten(n.params.model_dump(
                mode="json"))
            diffs = [f"{k} {a.get(k)!r} -> {b.get(k)!r}" for k in n.changed[:8]]
            return f"{head} changed " + "; ".join(diffs)
        what = n.label or (n.plan.intent if n.plan else "")
        prompt = f' asked "{n.prompt}"' if n.prompt else ""
        return f"{head}{prompt}: {n.kind} {what}".rstrip(": ")

    def _request(self, node: Node, prompt: str | None, kind: str, n_variants: int,
                 genre_hint: str | None, max_side: int, finish: str | None = None):
        path = [self._describe_step(n) for n in self.path(node.id)[1:]]
        feedback = list(self.state.feedback)
        pc = self.state.pending_clarify
        if pc and prompt:
            feedback.append(f'You asked "{pc["question"]}" (options {pc["options"]}); the '
                            f'photographer answered: "{prompt}"')
        mode = "prompt" if prompt else ("auto" if node.parent is None else "refine")
        if mode == "refine":  # no prompt on an edited state: ask for a critical look
            mode, prompt = "prompt", IMPROVE_PROMPT
        fr = self.frame()
        root = self._ensure_root()
        return build_request(
            fr.data, node.params, mode, prompt, masks=self.masks(), meta=fr.exif,
            taste=self._taste(),
            habits=self.habits(node.id, finish, genre_hint),
            scene_habits=self.scene_habits(node.id, finish, genre_hint),
            history=[Turn(n.prompt, n.plan.intent if n.plan else "")
                     for n in self.path(node.id) if n.kind in ("ai", "variant")],
            genre_hint=genre_hint, guidance=self._guidance(genre_hint), max_side=max_side,
            base=root.params if node.id != root.id else None,
            request_kind=kind, n_variants=n_variants, locks=list(self.state.locks),
            path=path, feedback=feedback, finish=finish or self.finish(node.id),
            light_design=self.light_design(node.id))

    def finish(self, node_id: str | None = None) -> str:
        """How this state is finished: "natural" keeps the photo's own look, "crafted"
        rebuilds its light. Chosen per turn, inherited by later states of the branch."""
        if not (node_id or self.state.head):
            return "natural"
        return next((n.extra["finish"] for n in reversed(self.path(node_id))
                     if "finish" in n.extra), "natural")

    def light_design(self, node_id: str | None = None) -> dict[str, Any] | None:
        """The newest light design on the way to this state."""
        return next((n.plan.light_design.model_dump() for n in reversed(self.path(node_id))
                     if n.plan and n.plan.light_design), None)

    def _scene(self, node_id: str | None, hint: str | None) -> str | None:
        """The learned kind of scene this photo was said to be: by the person's hint, else by
        the newest plan."""
        from lumora.ai import habits

        kind = "portrait" if self.faces() else "landscape"
        path = self.path(node_id) if (node_id or self.state.head) else []
        said = hint or next((n.plan.scene.genre for n in reversed(path) if n.plan), None)
        return said if said and habits.load(kind, said) else None

    def scene_habits(self, node_id: str | None = None, finish: str | None = None,
                     genre_hint: str | None = None) -> str:
        """How the photographer finished each named kind of scene, for the AI to pick the one
        this photo is; "" once it is known, and for a crafted finish."""
        from lumora.ai import habits

        if (not habits.profile_path().exists() or self._scene(node_id, genre_hint)
                or (finish or self.finish(node_id)) == "crafted"):
            return ""
        return habits.describe_scenes("portrait" if self.faces() else "landscape")

    def habits(self, node_id: str | None = None, finish: str | None = None,
               genre_hint: str | None = None) -> list[dict[str, Any]]:
        """What the photographer's finished photos have in common (lumora.ai.habits): those
        of this kind of scene, or all when the scene is not a learned one. Each has `now`, the
        same measure of this state. Empty for a crafted finish, which is meant to leave the
        usual behind."""
        from lumora.ai import habits

        if not habits.profile_path().exists() or (finish or self.finish(node_id)) == "crafted":
            return []
        found = habits.load("portrait" if self.faces() else "landscape",
                            self._scene(node_id, genre_hint))
        if not found:
            return []
        params = self.node(node_id).params if (node_id or self.state.head) \
            else self._ensure_root().params
        now = habits.difference(self.start_view(params, 384), self._display(params, 384))
        return [{**asdict(h), "now": now[h.name]} for h in found]

    def _taste(self) -> str:
        return read_taste(self.image.parent)

    def set_guide(self, ids: list[str]) -> list[str]:
        """Remember the guide fragments chosen for this photo; later turns reuse them."""
        from lumora import playbooks

        frags, _ = playbooks.load(self.image.parent)
        playbooks.compose(frags, ids)  # unknown ids raise here, before anything is saved
        with self.transaction():
            self.state.guide = list(ids)
        return self.state.guide

    def _guidance(self, genre_hint: str | None) -> list[str]:
        """Grading hints and pitfalls of the chosen fragments (or of the fragments a genre
        hint names), capped so they stay a few hundred tokens."""
        from lumora import playbooks

        frags, _ = playbooks.load(self.image.parent)
        ids = self.state.guide or (playbooks.lookup(frags, genre_hint)["ids"]
                                   if genre_hint else [])
        if not ids:
            return []
        return playbooks.grading_hints(playbooks.compose(frags, ids))

    # ---- AI turns ---------------------------------------------------------------------

    def prepare(self, prompt: str | None = None, kind: Literal["edit", "variants"] = "edit",
                from_node: str | None = None, n_variants: int = 3,
                genre_hint: str | None = None, max_side: int | None = None,
                finish: Finish | None = None) -> Path:
        """Write a request folder for an external AI, bound to `from_node` (default: head).

        finish: "natural" or "crafted"; default: as the state it continues from.
        max_side: preview size; default PREVIEW_SIDE for the first look at a photo and
        CHECK_SIDE after that. The request's images are the state's cached previews, byte
        for byte, so a client that already showed one (e.g. after submit_edit) can skip it
        (issue #72)."""
        root = self._ensure_root()
        node = self.node(from_node)
        side = max_side or (PREVIEW_SIDE if node.id == root.id else CHECK_SIDE)
        req = self._request(node, prompt, kind, n_variants, genre_hint, side, finish)
        d = external.prepare(EDIT, req, self.dir_for(self.image) / "requests", context={
            "image": str(self.image), "node": node.id, "head": self.state.head})
        # the starting point at full preview size: the same file as the first look
        for name, nid, sz in (("image_0.jpg", node.id, side),
                              ("image_1.jpg", root.id, PREVIEW_SIDE)):
            if (d / name).is_file():
                (d / name).write_bytes(self.preview(nid, sz).read_bytes())
        return d

    def submit(self, request_dir: Path | str, answer: str | dict, by: str = "external",
               strength: float = 1.0, previews: bool = True) -> dict[str, Any]:
        """Validate an AI's answer for a request and add its states to the tree.

        The new states are children of the node the request was prepared from. If the
        photographer changed the edit after the request was prepared (HEAD moved), the
        answer still lands there as a branch (`branched` true, with a warning), the locks as
        they are now apply, and HEAD stays on the photographer's state. A request is answered
        once: a second answer to the same request is refused (prepare a new one).
        """
        name = Path(request_dir).name
        done = [n.id for n in self.state.nodes.values() if n.extra.get("request") == name]
        if done:
            raise TaskError(f"request {name} was already answered (state {done[0]}); "
                            "prepare a new request for another turn")
        task, req, ans, ctx = external.submit(Path(request_dir), answer)
        if task.name == "grading":  # a v1 request folder: bare plan
            ans = Answer(plan=ans)
        elif task.name != "edit":
            raise TaskError(f"{request_dir} is a '{task.name}' request, not an edit request")
        if Path(ctx["image"]).resolve() != self.image:
            raise TaskError(f"{request_dir} belongs to {ctx['image']}, not {self.image}")
        base = ctx.get("node") or self._ensure_root().id
        prompt = req.prompt if req.mode == "prompt" and req.prompt != IMPROVE_PROMPT else None
        stale = ctx.get("head") is not None and ctx["head"] != self.state.head
        res = self._apply_answer(ans, base, by, prompt, strength, extra={"request": name},
                                 keep_head=stale, finish=getattr(req, "finish", None))
        if stale and res["nodes"]:
            res["warnings"].insert(0, (
                f"the edit changed after this request was prepared (HEAD is now "
                f"{self.state.head}); the answer was added as a branch from {base} and HEAD "
                f"stays where it is. `checkout {res['nodes'][-1]['id']}` to switch to it."))
        return self._with_previews(res, previews)

    def run(self, prompt: str | None = None, kind: Literal["edit", "variants"] = "edit",
            providers=None, allow_remote: bool | None = None, from_node: str | None = None,
            strength: float = 1.0, previews: bool = True,
            finish: Finish | None = None) -> dict[str, Any]:
        """Headless turn: ask the built-in provider chain (rules as fallback).

        providers=None uses the configured chain for this photo's folder (lumora.ai.config);
        allow_remote=None follows the configuration.
        """
        from lumora.ai.providers import build_chain

        self._ensure_root()
        node = self.node(from_node)
        req = self._request(node, prompt, kind, 3, None, 1024, finish)
        r = run_task(EDIT, req, build_chain(providers, allow_remote, folder=self.image.parent,
                                            task=EDIT.name))
        attempts = [a.__dict__ for a in r.attempts]
        res = self._apply_answer(r.output, node.id, r.provider, prompt, strength,
                                 extra={"attempts": attempts}, skip_noop=r.provider == "rule",
                                 finish=req.finish)
        res["attempts"] = attempts
        res["warnings"] = [f"{a['provider']} failed ({a['error']}); used {r.provider}"
                           for a in attempts if not a["ok"]] + res.get("warnings", [])
        return self._with_previews(res, previews)

    @_mutation
    def _apply_answer(self, ans: Answer, base_id: str, by: str, prompt: str | None,
                      strength: float, extra: dict[str, Any] | None = None,
                      keep_head: bool = False, skip_noop: bool = False,
                      finish: str | None = None) -> dict[str, Any]:
        """Add an answer's states under `base_id`. Refuses changes to fields locked now
        (a request may predate a lock). keep_head leaves HEAD where it is (a stale request);
        skip_noop adds no state for an answer that changes nothing (the rule fallback)."""
        base = self.node(base_id)
        res: dict[str, Any] = {"kind": ans.kind, "message": ans.message,
                               "suggestions": ans.suggestions,
                               "branched": self.state.head != base_id, "nodes": [],
                               "images": [], "warnings": []}
        extra = dict(extra or {})
        if strength != 1.0:
            extra["strength"] = strength
        if ans.kind == "clarify":
            self.state.pending_clarify = {**ans.clarify.model_dump(), "node": base_id}
            res["clarify"] = ans.clarify.model_dump()
            res["head"] = self.state.head
            return res
        finish = finish or self.finish(base.id)
        mark = {"finish": finish} if finish != self.finish(base.id) else {}
        planned = []
        for label, plan in ans.plans():
            plan, notes = drop_light(plan) if finish != "crafted" else (plan, [])
            stages = apply_stages(base.params, plan, set(self.masks()), strength)
            stages[-1][2].extend(notes)
            planned.append((label, plan, stages))
        for _, _, stages in planned:
            bad = lock_violations(base.params, stages[-1][1], self.state.locks)
            if bad:
                raise TaskError("the plan changes locked fields " + ", ".join(bad) + "; the "
                                "photographer locked " + ", ".join(self.state.locks) + ". "
                                "Leave them as they are.")
        planned, clamped = self._guard_colour(base.params, planned)
        planned, light = self._guard_light(base.params, planned)
        clamped = clamped + light + self._luminance_reports(base.params, planned)
        if clamped:
            res["clamped"] = clamped
        self.state.pending_clarify = None
        if skip_noop and not mark and all(not changed_paths(base.params, st[-1][1])
                             for _, _, st in planned):
            res["head"] = self.state.head
            res["warnings"] = ["the answer changes nothing; no new state was added"] + [
                w for _, _, st in planned for _, _, ws in st for w in ws]
            return res
        self.state.pending_clarify = None
        turn = self._next_turn()
        new: list[Node] = []
        for label, plan, stages in planned:
            parent = base
            staged = len(stages) > 1
            for i, (name, params, warnings) in enumerate(stages):
                last = i == len(stages) - 1
                kind: NodeKind = "variant" if label else ("ai" if last else "stage")
                node = self._add(Node(
                    id="", parent=parent.id, kind=kind, by=by, at=datetime.now(),
                    params=params, turn=turn, prompt=prompt, plan=plan, base=base.id,
                    stage=i + 1 if staged else None,
                    label=label if (label and last) else (name or label),
                    message=ans.message if last else "",
                    suggestions=ans.suggestions if last else [], warnings=warnings,
                    extra={**(extra if last else {}), **mark}))
                new.append(node)
                parent = node
        finals = [n for n in new if n.kind in ("ai", "variant")]
        if not keep_head:
            self.state.head = finals[0].id
        res["nodes"] = [n.summary() for n in new]
        res["head"] = self.state.head
        res["warnings"] = [w for n in new for w in n.warnings]
        res["_previews"] = (ans.kind, [n.id for n in new], [n.id for n in finals], base.id)
        return res

    def _guard_light(self, before: EditParams, planned: list) -> tuple[list, list]:
        """Drop dodges on the shadow side of a face (lumora.ai.light_guard, #154)."""
        from lumora.ai.color_guard import GUARD_SIDE
        from lumora.ai.light_guard import guard_dodge_burn

        if not any(d.side != "both" and d.ev > 0 for _, _, st in planned
                   for d in st[-1][1].retouch.dodge_burn):
            return planned, []
        from lumora.core.color import srgb_to_work
        from lumora.core.image import srgb_to_linear
        from lumora.single.portrait_tone import measure_portrait_tone

        lin = srgb_to_work(srgb_to_linear(self._display(before, GUARD_SIDE)))
        metrics = measure_portrait_tone(lin, self.masks())
        out, reports = [], []
        for label, plan, stages in planned:
            name, params, warnings = stages[-1]
            kept, rep = guard_dodge_burn(params, metrics, self.state.locks)
            if rep is not None:
                warnings = [*warnings, "clamped " + ", ".join(rep["fields"]) + ": "
                            + rep["reason"]]
                stages = [*stages[:-1], (name, kept, warnings)]
                reports.append({"variant": label or None, **rep})
            out.append((label, plan, stages))
        return out, reports

    def _luminance_reports(self, before: EditParams, planned: list) -> list:
        """Highlight clipping caused by tone changes, reported apart from colour (#182)."""
        from lumora.ai.color_guard import GUARD_SIDE, luminance_clipping, tone_changes

        reports = []
        for label, _plan, stages in planned:
            name, params, warnings = stages[-1]
            if not tone_changes(before, params):
                continue
            rep = luminance_clipping(before, params, lambda p: self._display(p, GUARD_SIDE))
            if rep is not None:
                warnings.append(rep["reason"])
                reports.append({"variant": label or None, **rep})
        return reports

    def _guard_colour(self, before: EditParams, planned: list) -> tuple[list, list]:
        """Scale back raised saturation that clips colours (lumora.ai.color_guard)."""
        from lumora.ai.color_guard import GUARD_SIDE, guard_saturation, raised_saturation

        if not any(raised_saturation(before, st[-1][1], self.state.locks)
                   for _, _, st in planned):
            return planned, []
        out, reports = [], []
        for label, plan, stages in planned:
            name, params, warnings = stages[-1]
            kept, rep = guard_saturation(before, params,
                                         lambda p: self._display(p, GUARD_SIDE),
                                         self.state.locks)
            if rep is not None:
                warnings = [*warnings, "clamped " + ", ".join(rep["fields"]) + ": "
                            + rep["reason"]]
                stages = [*stages[:-1], (name, kept, warnings)]
                reports.append({"variant": label or None, **rep})
            out.append((label, plan, stages))
        return out, reports

    def _with_previews(self, res: dict[str, Any], previews: bool) -> dict[str, Any]:
        """Render previews after the state is saved (outside the lock)."""
        info = res.pop("_previews", None)
        if previews and info:
            kind, new, finals, base = info
            if kind == "variants":
                res["images"] = [str(self.contact_sheet(finals))]
            else:
                # a small look at each new state (#72); full-size previews stay paths
                res["preview_paths"] = [str(self.preview(n)) for n in new]
                res["images"] = [str(self.preview(n, CHECK_SIDE)) for n in new]
                res["compare"] = str(self.compare(finals[0], base))
            res.update(self.measure(finals[0], base))
        return res

    def measure(self, node_id: str | None = None, against: str | None = None
                ) -> dict[str, Any]:
        """{"metrics", "checks"} of a state (lumora.ai.checks): tone (with the change from
        `against`, default its parent), remaining horizon tilt and frame lost to geometry.
        Measured on a small render; what it misses shows in the close looks of the review."""
        from lumora.ai.artifacts import SIDE, artifact_metrics
        from lumora.ai.checks import (
            ANALYSIS_SIDE,
            LOOK_CHECKS,
            bird_checks,
            blown_patch_metrics,
            camera_metrics,
            geometry_metrics,
            measure,
            tone_metrics,
        )
        from lumora.ai.speckle import speckle_metrics
        from lumora.core.raw import is_raw

        n = self.node(node_id)
        ref = against or n.parent
        disp = self._display(n.params, ANALYSIS_SIDE)
        parent = self._display(self.node(ref).params, ANALYSIS_SIDE) if ref else None
        g = n.params.geometry
        fr = self.frame().data
        cam = self.camera_view(ANALYSIS_SIDE)
        bird = bird_checks(disp, self.masks(), g) if self.birds() else {}
        colour: dict[str, Any] = {}
        damage = {} if n.parent is None else artifact_metrics(
            self.start_view(n.params, SIDE), self._display(_without_grain(n.params), SIDE))
        if n.parent is not None:
            start = self.start_view(n.params, ANALYSIS_SIDE)
            damage = {**damage, **blown_patch_metrics(disp, start)}
            colour = self._colour(n.params, disp, start)
        portrait: dict[str, Any] = {}
        masks = self.masks()
        if n.parent is not None and masks and "face" in masks:
            from lumora.single.portrait_tone import portrait_kept

            # what the edit keeps of the features and the face's modelling against the
            # photo (yi 2026-12-28): the pair of every "smoother" number
            # masks and places are in the photo's own frame, so a cropped or turned state
            # is measured there too, on the part of the face its frame shows
            own = n.params
            if g != GeometryParams():
                masks = _seen_masks(masks, g)
                own = own.model_copy(update={"geometry": GeometryParams(),
                                             "effects": EffectsParams()})
            portrait = portrait_kept(self.start_view(own, SIDE),
                                     self._display(own, SIDE), masks,
                                     [(a.x, a.y, a.radius)
                                      for a in n.params.retouch.skin_rebuild])
        if n.params.local:
            damage = {**damage, **speckle_metrics(fr, n.params, self._masks_for(n.params),
                                                  self.frame().exif)}
        skip = LOOK_CHECKS if self.finish(n.id) == "crafted" else frozenset()
        light = next((h for h in self.habits(n.id) if h["name"] == "light"), None)
        if light and light["value"] < 0 and light["now"] > light["low"] - 0.3:
            skip = skip | {"darker_by"}  # as dark as this photographer's photos usually are
        return measure(skip, tone=tone_metrics(disp, parent),
                       geometry=geometry_metrics(disp, g.rotate_deg, g.crop, fr.shape[:2],
                                                 (g.perspective_v, g.perspective_h),
                                                 self._photo_level()),
                       camera=camera_metrics(disp, cam, raw=is_raw(self.image),
                                             subject=self._subject(g))
                       if cam is not None else {},
                       artifacts=damage, colour=colour, bird=bird, portrait=portrait)

    def _colour(self, params: EditParams, display: np.ndarray, start: np.ndarray
                ) -> dict[str, Any]:
        """How far the colour went from the photo, and which sections pushed it when far."""
        from lumora.ai.checks import run_checks
        from lumora.ai.colour_checks import SIDE, colour_causes, colour_metrics
        from lumora.core.params import GeometryParams
        from lumora.single.lens import apply_geometry

        sky = self.masks().get("sky")
        if sky is not None:
            sky = downscale(np.repeat(np.asarray(sky, np.float32)[..., None], 3, 2), SIDE)
            if params.geometry != GeometryParams():
                sky = apply_geometry(sky, params.geometry)
            sky = sky[..., 0]
        m = colour_metrics(display, start, sky)
        if run_checks(m):
            m["pushed_by"] = colour_causes(lambda p: self._display(p, SIDE), params, start)
        return m

    def _subject(self, g) -> np.ndarray | None:
        """The person mask of the source frame when the photo has a face and the edit
        keeps the frame as it is (no crop or turn), else None."""
        if (not self.faces() or g.crop is not None or g.rotate_deg or g.perspective_v
                or g.perspective_h):
            return None
        return self.masks().get("person")

    def _photo_level(self) -> dict[str, Any]:
        if self._level is None:
            from lumora.single.level import estimate_level, for_portrait

            level = estimate_level(self.frame().data)
            self._level = for_portrait(level) if self.faces() else level
        return self._level


    def start_view(self, params: EditParams, max_side: int) -> np.ndarray:
        """Where the edit started (the root state), in the framing of `params`: what damage
        is measured against."""
        root = self._ensure_root().params
        return self._display(root.model_copy(update={
            "geometry": params.geometry, "lens": params.lens, "heal": params.heal,
            "scripted": params.scripted}), max_side)

    def apply_plan_answer(self, answer: Answer, node_id: str, by: str, prompt: str | None,
                          extra: dict[str, Any]) -> dict[str, Any]:
        """Add the states of a plan another task decided, with every guard and lock."""
        stale = self.state.head != node_id
        res = self._apply_answer(answer, node_id, by, prompt, 1.0, extra=extra, keep_head=stale,
                                 skip_noop=True)
        return self._with_previews(res, True)

    @_mutation
    def note_review(self, node_id: str, report: dict[str, Any]) -> None:
        """Keep the final check's verdict with the state it judged."""
        node = self.node(node_id)
        node.extra = {**node.extra, "review": report}

    def camera_view(self, max_side: int) -> np.ndarray | None:
        """The camera's own rendering as sRGB display values: the photo itself for
        JPEG/PNG/TIFF/HEIC, the embedded JPEG preview for a RAW (None without one). Edits
        are checked against it so they do not end flatter or greyer than the camera."""
        if self._camera is False:
            from lumora.core.io import to_display
            from lumora.core.raw import embedded_preview, is_raw

            if is_raw(self.image):
                cam = embedded_preview(self.image)
            else:
                small = downscale(np.asarray(self.frame().data, np.float32), CAMERA_SIDE)
                cam = to_display(small).astype(np.float32)
            self._camera = None if cam is None else downscale(cam, CAMERA_SIDE)
        if self._camera is None:
            return None
        return downscale(self._camera, max_side)

    # ---- the person's actions ---------------------------------------------------------

    @_mutation
    def checkout(self, node_id: str) -> Node:
        n = self.node(node_id)
        self.state.head = n.id
        return n

    @_mutation
    def select(self, node_id: str) -> Node:
        """Pick one of several variants; the others are remembered as not chosen."""
        n = self.checkout(node_id)
        others = [s for s in self.children(n.parent) if s.turn == n.turn and s.id != n.id
                  and s.kind == "variant"] if n.parent else []
        if others:
            self.state.feedback.append(
                f'picked "{n.label}" over ' + ", ".join(f'"{o.label}"' for o in others))
        return n

    @_mutation
    def undo(self) -> Node:
        n = self.node()
        return self.checkout(n.parent) if n.parent else n

    @_mutation
    def redo(self) -> Node:
        kids = sorted(self.children(self.node().id), key=lambda k: int(k.id[1:]))
        return self.checkout(kids[-1].id) if kids else self.node()

    @_mutation
    def tweak(self, changes: dict[str, Any], by: str = "user", lock: bool = True,
              note: str = "") -> Node:
        """A person's own change ('tone.exposure_ev': '+0.3' is relative). Auto-locks it."""
        self._ensure_root()
        head = self.node()
        d = head.params.model_dump(mode="json")
        changes = {current_path(p): v for p, v in changes.items()}
        for path, value in changes.items():
            try:
                _set_path(d, path, value)
            except KeyError as e:
                raise unknown("parameter", path, leaf_paths(d)) from e
        params = EditParams.model_validate(d)
        if params.film.lut and params.film.lut != head.params.film.lut:
            from lumora.single.lut import load_lut

            try:  # a state that cannot render would fail every change made after it
                load_lut(params.film.lut)
            except Exception as e:
                raise ValueError(f"film.lut {params.film.lut}: cannot be read ({e})") from e
        node = self._add(Node(id="", parent=head.id, kind="user", by=by, at=datetime.now(),
                              params=params, label=note or ", ".join(
                                  f"{k}={v}" for k, v in changes.items())))
        if lock:
            self.lock(*changes)
        self.state.head = node.id
        return node

    @_mutation
    def lock(self, *paths: str) -> list[str]:
        for p in map(current_path, paths):
            if not is_locked(p, self.state.locks):
                self.state.locks = [lk for lk in self.state.locks
                                    if not lk.startswith(p + ".")] + [p]
        return self.state.locks

    @_mutation
    def unlock(self, *paths: str) -> list[str]:
        paths = tuple(map(current_path, paths))
        self.state.locks = [lk for lk in self.state.locks
                            if not any(lk == p or lk.startswith(p + ".") for p in paths)]
        return self.state.locks

    @_mutation
    def strength(self, node_id: str, value: float) -> Node:
        """Re-apply the plan that made `node_id` at another strength, as a sibling state."""
        n = self.node(node_id)
        if n.plan is None or n.base is None:
            raise ValueError(f"{n.id} was not made by a plan")
        stages = apply_stages(self.node(n.base).params, n.plan, set(self.masks()), value)
        params = stages[(n.stage or len(stages)) - 1][1]
        node = self._add(Node(id="", parent=n.base, kind="strength", by="user",
                              at=datetime.now(), params=params, turn=n.turn, plan=n.plan,
                              stage=n.stage, base=n.base, prompt=n.prompt,
                              label=f"{n.id} at strength {value:g}",
                              extra={"of": n.id, "strength": value,
                                     **({"finish": n.extra["finish"]}
                                        if "finish" in n.extra else {})}))
        self.state.head = node.id
        return node

    @_mutation
    def rate(self, node_id: str | None, good: bool | None = None, note: str = "") -> Node:
        n = self.node(node_id)
        n.rating = Rating(good=good, note=note)
        verdict = {True: "liked", False: "disliked", None: "commented on"}[good]
        desc = n.label or (n.plan.intent if n.plan else n.kind)
        self.state.feedback.append(f"{verdict} {n.id} ({desc})" + (f": {note}" if note else ""))
        if good is not None or note:  # remembered across photos in this folder
            genre = n.plan.scene.genre if n.plan else ""
            look = n.plan.intent if n.plan and n.plan.intent else desc
            add_taste(self.image.parent, f'{verdict} "{look}"' + (f" ({genre})" if genre and
                      genre != "other" else "") + (f": {note}" if note else ""),
                      source=self.image.name)
        return n

    @_mutation
    def add_node(self, kind: NodeKind, params: EditParams | None = None, by: str = "tool",
                 plan: EditPlan | None = None, label: str = "",
                 extra: dict[str, Any] | None = None, parent: str | None = None,
                 prompt: str | None = None) -> Node:
        """Record a state made by a tool.

        A `merge` (new pixels from a multi-image tool) starts a new tree with identity
        parameters, because earlier edits were made for other pixels; other kinds become a
        child of `parent` (default HEAD) and inherit its parameters.
        """
        if kind == "merge":
            parent_id = parent
        else:
            parent_id = parent if parent is not None else self.state.head
        node = self._add(Node(id="", parent=parent_id, kind=kind, by=by, at=datetime.now(),
                              params=params or (self.node(parent_id).params if parent_id
                                                else EditParams()),
                              plan=plan, label=label, extra=extra or {}, prompt=prompt,
                              base=parent_id, turn=self._next_turn()))
        self.state.head = node.id
        return node

    @_mutation
    def add_variants(self, parent: str, variants: list[tuple[str, dict[str, Any], dict[str, Any]]],
                     by: str = "tool") -> list[Node]:
        """States beside each other on `parent`, from (label, adjustments, extra), with a plan
        each so that `strength` works on them. HEAD stays where it is; `select` picks one."""
        base = self.node(parent)
        turn = self._next_turn()
        out = []
        for label, adjustments, extra in variants:
            plan = EditPlan(intent=label, adjustments=adjustments)
            params = apply_stages(base.params, plan, set(self.masks()), 1.0)[-1][1]
            out.append(self._add(Node(
                id="", parent=base.id, kind="variant", by=by, at=datetime.now(), params=params,
                turn=turn, label=label, plan=plan, base=base.id, extra=extra)))
        return out

    # ---- overview ---------------------------------------------------------------------

    def log(self) -> dict[str, Any]:
        """The whole tree, for an agent or a UI history panel."""
        on_path = {n.id for n in self.path()} if self.state.head else set()
        return {"image": str(self.image), "head": self.state.head, "locks": self.state.locks,
                "pending_clarify": self.state.pending_clarify,
                "nodes": [{**n.summary(), "on_head_path": n.id in on_path}
                          for n in self.state.nodes.values()]}

    def tree_text(self) -> str:
        lines: list[str] = []

        def walk(n: Node, depth: int) -> None:
            mark = " <- HEAD" if n.id == self.state.head else ""
            what = n.label or (n.plan.intent if n.plan else "")
            prompt = f' "{n.prompt}"' if n.prompt and n.kind != "stage" else ""
            lines.append(f"{'  ' * depth}{n.id} [{n.kind} {n.by}]{prompt} {what}{mark}")
            for c in sorted(self.children(n.id), key=lambda k: int(k.id[1:])):
                walk(c, depth + 1)

        for r in sorted(self.roots(), key=lambda k: int(k.id[1:])):
            walk(r, 0)
        return "\n".join(lines)


def record_tool_result(output: Path | str, state: dict[str, Any]) -> Node:
    """Record a multi-image tool's result (its `state` record) as a merge node of the output.

    Grading turns on the output file then continue from this node, and the log shows which
    tool, inputs, plan and decider produced the pixels.
    """
    s = EditSession.open(output)
    return s.add_node("merge", by=str(state.get("decided_by") or state.get("tool") or "tool"),
                      label=str(state.get("tool", "")), extra=state)


def session_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


