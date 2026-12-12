"""A project = a set of source frames + groups + an edit history + user preferences.

Stored as JSON next to the photos (`.lumora/project.json`) so it is diffable and
agent-readable. Preferences learned from prompts live in `.lumora/taste.md`.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from lumora.core.params import EditParams


class EditStep(BaseModel):
    at: datetime
    source: str  # "preset", "ai-base", "prompt", "user"
    prompt: str | None = None
    params: EditParams


class Group(BaseModel):
    id: str
    kind: str  # single | bracket | focus | astro_stack | panorama | timelapse
    files: list[str]
    history: list[EditStep] = []

    def current(self) -> EditParams:
        return self.history[-1].params if self.history else EditParams()

    def push(self, params: EditParams, source: str, prompt: str | None = None) -> None:
        step = EditStep(at=datetime.now(), source=source, prompt=prompt, params=params)
        self.history.append(step)

    def undo(self) -> None:
        if self.history:
            self.history.pop()


class Project(BaseModel):
    root: str
    groups: list[Group] = []

    @property
    def dir(self) -> Path:
        from lumora.core.state import state_dir

        return state_dir(self.root)

    def save(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / "project.json"
        p.write_text(self.model_dump_json(indent=2))
        return p

    @classmethod
    def open(cls, root: Path) -> Project:
        from lumora.core.state import state_dir

        p = state_dir(root) / "project.json"
        if p.exists():
            return cls.model_validate(json.loads(p.read_text()))
        return cls(root=str(root))

    def taste(self) -> str:
        p = self.dir / "taste.md"
        return p.read_text() if p.exists() else ""

    def remember(self, note: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / "taste.md", "a") as fh:
            fh.write(f"- {datetime.now():%Y-%m-%d} {note}\n")
