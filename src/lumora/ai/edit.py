"""Single-call helpers over `EditSession` (kept for v1 callers), and the v1 history format.

    req = prepare_edit("IMG_001.ARW", prompt="cooler, Nordic winter")
    ... the AI reads the request folder and writes an answer ...
    submit_edit(req, answer, decided_by="claude-chat", out="IMG_001.jpg")
    edit_with_providers("IMG_001.ARW", providers=["claude"])   # headless

Every call works on the photo's edit session (lumora.ai.session): each answer becomes a new
state, undo moves back to the parent state, and nothing is deleted. `EditHistory` is the v1
linear history, read only to migrate old edits into a session.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from lumora.ai import external
from lumora.ai.plan import EditPlan
from lumora.ai.session import EditSession
from lumora.core.params import EditParams


class EditStep(BaseModel):
    """v1 history entry (legacy, migrated into a session on first open)."""

    at: datetime
    task: str = "grading"
    mode: str
    decided_by: str
    prompt: str | None = None
    plan: EditPlan | None = None
    params: EditParams
    warnings: list[str] = []
    detail: dict[str, Any] | None = None  # task-specific record (e.g. framing plan, fields set)


class EditHistory(BaseModel):
    """v1 linear history at `<photo folder>/.lumora/edits/<file name>.json` (legacy)."""

    image: str
    steps: list[EditStep] = []

    @staticmethod
    def path_for(image: Path) -> Path:
        image = Path(image).resolve()
        return image.parent / ".lumora" / "edits" / f"{image.name}.json"

    @classmethod
    def open(cls, image: Path) -> EditHistory:
        p = cls.path_for(image)
        if p.exists():
            return cls.model_validate_json(p.read_text(encoding="utf-8"))
        return cls(image=str(Path(image).resolve()))

    def save(self) -> Path:
        p = self.path_for(Path(self.image))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return p

    def current(self) -> EditParams:
        return self.steps[-1].params if self.steps else EditParams()


def prepare_edit(image: Path | str, prompt: str | None = None,
                 genre_hint: str | None = None, finish: str | None = None) -> Path:
    """Write an edit request (from the current state) for an external AI."""
    return EditSession.open(image).prepare(prompt=prompt, genre_hint=genre_hint,
                                            finish=finish)


def _image_of(request_dir: Path | str) -> Path:
    meta = external.read_meta(request_dir)
    return Path(meta["context"]["image"])


def submit_edit(request_dir: Path | str, answer: str | dict, decided_by: str = "external",
                out: Path | str | None = None, strength: float = 1.0,
                max_side: int | None = None) -> dict[str, Any]:
    """Validate an external AI's answer, add it to the session and optionally render.

    max_side (e.g. 1024) renders `out` small for a fast check of a large RAW.
    """
    s = EditSession.open(_image_of(request_dir))
    res = s.submit(request_dir, answer, by=decided_by, strength=strength)
    return _result(s, res, out, max_side)


def edit_with_providers(image: Path | str, prompt: str | None = None, providers=None,
                        out: Path | str | None = None, strength: float = 1.0,
                        allow_remote: bool | None = None,
                        finish: str | None = None) -> dict[str, Any]:
    """Headless: ask the configured provider chain (rules as fallback) and record the turn."""
    s = EditSession.open(image)
    res = s.run(prompt, providers=providers, allow_remote=allow_remote, strength=strength,
                finish=finish)
    return _result(s, res, out)


def _result(s: EditSession, res: dict[str, Any], out: Path | str | None,
            max_side: int | None = None) -> dict[str, Any]:
    """What a caller (often an AI with a limited context) needs to see after a turn.

    `params` holds only the non-default values; the full parameters are in the session.
    """
    head = s.node()
    # picking blemishes after a plan is a state of its own; the plan is the one before it
    planned = s.node(head.parent) if head.extra.get("task") == "blemishes" else head
    res.update({
        "image": str(s.image), "step": len(s.path()) - 1, "decided_by": head.by,
        "intent": planned.plan.intent if planned.plan else "",
        "scene": planned.plan.scene.model_dump() if planned.plan else None,
        "params": json.loads(head.params.model_dump_json(exclude_defaults=True,
                                                          exclude={"version"})),
    })
    if "next" not in res:
        framed = head.params.geometry != type(head.params.geometry)()
        seen = any(n.extra.get("review") for n in s.path())
        waiting = head.extra.get("blemishes_waiting")
        res["next"] = ([f"prepare_blemishes: {waiting} spots are not healed yet; look at each "
                        "and pick"] if waiting else []) + (
            [] if framed or seen else [
            "prepare_framing: would a crop or straightening make it stronger?"]) + [
            "prepare_review: look closely at what this turn did, find what is wrong and "
            "improve it, again until nothing is left. Do it before showing or exporting."]
    if out:
        res["output"] = str(s.render(out, max_side=max_side))
    return res


def render_current(image: Path | str, out: Path | str, max_side: int | None = None) -> Path:
    return EditSession.open(image).render(out, max_side=max_side)


def undo_edit(image: Path | str) -> EditParams:
    s = EditSession.open(image)
    if s.state.head:
        s.undo()
    return s.current()
