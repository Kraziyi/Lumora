"""Editing a photo with an AI as the decision maker, with a per-image edit history.

Two ways to get a decision, same validation and history:

    # an external AI (Claude in a chat, Claude Code, an app calling a cloud model)
    req = prepare_edit("IMG_001.ARW", prompt="cooler, Nordic winter")
    ... the AI reads req/instructions.md, message.md, looks at image_0.jpg, writes a plan ...
    submit_edit(req, plan_json, decided_by="claude-chat", out="IMG_001.jpg")

    # a built-in provider chain (headless / batch), falling back to rules
    edit_with_providers("IMG_001.ARW", providers=["claude"])

History lives in `<photo folder>/.lumora/edits/<file name>.json`; originals are never touched.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from lumora.ai import external
from lumora.ai.grading import GRADING
from lumora.ai.plan import EditPlan, apply_plan
from lumora.ai.request import Turn, build_request
from lumora.ai.task import TaskError, run_task
from lumora.core.params import EditParams


class EditStep(BaseModel):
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

    def turns(self) -> list[Turn]:
        return [Turn(s.prompt, s.plan.intent if s.plan else "", s.plan.rationale if s.plan else "")
                for s in self.steps]

    def locked_geometry(self) -> list[str]:
        """Geometry fields the user set by hand (set_geometry steps); the AI keeps them."""
        out: set[str] = set()
        for st in self.steps:
            if st.task == "geometry" and st.decided_by == "user" and st.detail:
                out |= set(st.detail.get("set", []))
                out -= set(st.detail.get("unlock", []))
        return sorted(out)

    def undo(self) -> EditParams:
        if self.steps:
            self.steps.pop()
        return self.current()


def _load(image: Path):
    from lumora.core.raw import load

    return load(image, half_size=True)


def _start(image: Path, frame, prompt: str | None, history: EditHistory) -> tuple[str, EditParams]:
    """Auto mode on a fresh image starts from per-image auto exposure."""
    if prompt or history.steps:
        return "prompt" if prompt else "auto", history.current()
    from lumora.single.grading import auto_tone, merge_auto_tone

    return "auto", merge_auto_tone(EditParams(), auto_tone(frame.data))


def _taste(image: Path) -> str:
    p = Path(image).resolve().parent / ".lumora" / "taste.md"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def prepare_edit(image: Path | str, prompt: str | None = None,
                 genre_hint: str | None = None) -> Path:
    """Write a grading request for an external AI. Returns the request folder."""
    image = Path(image)
    frame = _load(image)
    history = EditHistory.open(image)
    mode, current = _start(image, frame, prompt, history)
    req = build_request(frame.data, current, mode, prompt, meta=frame.exif,
                        history=history.turns(), taste=_taste(image), genre_hint=genre_hint)
    root = EditHistory.path_for(image).parent.parent / "requests"
    return external.prepare(GRADING, req, root, context={
        "image": str(image.resolve()), "history_len": len(history.steps)})


def _record(image: Path, history: EditHistory, req, plan: EditPlan, decided_by: str,
            strength: float) -> EditStep:
    params, warnings = apply_plan(req.current, plan, set(req.available_masks), strength)
    step = EditStep(at=datetime.now(), mode=req.mode, decided_by=decided_by, prompt=req.prompt,
                    plan=plan, params=params, warnings=warnings)
    history.steps.append(step)
    history.save()
    return step


def submit_edit(request_dir: Path | str, answer: str | dict, decided_by: str = "external",
                out: Path | str | None = None, strength: float = 1.0,
                max_side: int | None = None) -> dict[str, Any]:
    """Validate an external AI's plan, record it in the history and optionally render."""
    task, req, plan, ctx = external.submit(Path(request_dir), answer)
    if task.name != "grading":
        raise TaskError(f"{request_dir} is a '{task.name}' request, not a grading request")
    image = Path(ctx["image"])
    history = EditHistory.open(image)
    if len(history.steps) != ctx["history_len"]:
        raise TaskError("the edit changed after this request was prepared; prepare it again")
    step = _record(image, history, req, plan, decided_by, strength)
    return _result(image, step, out, max_side)


def edit_with_providers(image: Path | str, prompt: str | None = None, providers=None,
                        out: Path | str | None = None, strength: float = 1.0,
                        allow_remote: bool = True) -> dict[str, Any]:
    """Headless: ask the configured provider chain (rules as fallback) and record the step."""
    from lumora.ai.providers import build_chain

    image = Path(image)
    frame = _load(image)
    history = EditHistory.open(image)
    mode, current = _start(image, frame, prompt, history)
    req = build_request(frame.data, current, mode, prompt, meta=frame.exif,
                        history=history.turns(), taste=_taste(image))
    r = run_task(GRADING, req, build_chain(providers, allow_remote))
    step = _record(image, history, req, r.output, r.provider, strength)
    res = _result(image, step, out)
    res["attempts"] = [a.__dict__ for a in r.attempts]
    return res


def _result(image: Path, step: EditStep, out: Path | str | None,
            max_side: int | None = None) -> dict[str, Any]:
    """What a caller (often an AI with a limited context) needs to see after a step.

    `params` holds only the non-default values; the full parameters are in the history.
    """
    res: dict[str, Any] = {
        "image": str(image), "step": len(EditHistory.open(image).steps),
        "decided_by": step.decided_by, "intent": step.plan.intent if step.plan else "",
        "scene": step.plan.scene.model_dump() if step.plan else None,
        "warnings": step.warnings,
        "params": json.loads(step.params.model_dump_json(exclude_defaults=True,
                                                          exclude={"version"})),
    }
    if out:
        res["output"] = str(render_current(image, out, max_side=max_side))
    return res


def render_current(image: Path | str, out: Path | str, max_side: int | None = None) -> Path:
    from lumora.single.pipeline import render_file

    return render_file(image, EditHistory.open(image).current(), out, max_side=max_side)


def undo_edit(image: Path | str) -> EditParams:
    h = EditHistory.open(Path(image))
    params = h.undo()
    h.save()
    return params
