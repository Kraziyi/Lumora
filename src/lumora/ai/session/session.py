"""The edit session itself: opening, saving, locking and migrating it, and its first state."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from lumora.ai.session.history import SESSION_VERSION, History, Node, SessionState
from lumora.ai.session.photo import CAMERA_SIDE, Photo
from lumora.ai.session.turn import Turns
from lumora.ai.session.views import Views
from lumora.core.frames import downscale
from lumora.core.params import (
    EditParams,
    ToneParams,
)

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




class EditSession(History, Turns, Views, Photo):
    """A person and an AI editing one photo together. See the module docstring.

    Every change runs under a lock file and starts from the state on disk, so several
    processes (an agent, a UI, a batch job) can work on the same photo without losing states.
    """

    def __init__(self, image: Path, state: SessionState):
        super().__init__(image)
        self.state = state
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











    def ensure_root(self) -> Node:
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


