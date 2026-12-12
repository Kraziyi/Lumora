"""Let any AI outside Lumora answer an AI task: prepare -> (the AI looks and decides) -> submit.

This is how an agent such as Claude in a chat, Claude Code, or a future app that calls a
cloud model uses Lumora. `prepare` writes everything the AI needs into a request folder:

    instructions.md   the task instructions (identical to what built-in providers get)
    message.md        this request: statistics, current parameters, photographer's prompt
    schema.json       JSON schema of the answer
    image_0.jpg ...   the downscaled preview(s) to look at
    request.json      serialised request (for validation on submit)

`submit` parses and validates the answer with the task's own `parse`/`check`, exactly as for
a built-in model. A rejected answer raises TaskError with a message meant for the AI.
"""

from __future__ import annotations

import json
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from lumora.ai.task import AITask, TaskError, get_task


def _new_id(task: str) -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{task}-{secrets.token_hex(3)}"


def prepare(task: AITask | str, req: Any, root: Path,
            context: dict[str, Any] | None = None) -> Path:
    """Write a request folder under `root` and return its path."""
    task = get_task(task) if isinstance(task, str) else task
    data, images = task.dump(req)
    d = Path(root) / _new_id(task.name)
    d.mkdir(parents=True)
    names = []
    for i, img in enumerate(images):
        name = f"image_{i}.jpg"
        (d / name).write_bytes(img)
        names.append(name)
    text, _ = task.message(req)
    (d / "instructions.md").write_text(task.system(), encoding="utf-8")
    (d / "message.md").write_text(text, encoding="utf-8")
    (d / "schema.json").write_text(json.dumps(task.schema(), indent=2), encoding="utf-8")
    (d / "request.json").write_text(json.dumps({
        "task": task.name, "created": datetime.now().isoformat(timespec="seconds"),
        "images": names, "request": data, "context": context or {},
    }, indent=2, default=str), encoding="utf-8")
    return d


def load(request_dir: Path) -> tuple[AITask, Any, dict[str, Any]]:
    d = Path(request_dir)
    meta = json.loads((d / "request.json").read_text(encoding="utf-8"))
    task = get_task(meta["task"])
    images = [(d / n).read_bytes() for n in meta["images"]]
    return task, task.load(meta["request"], images), meta.get("context", {})


def submit(request_dir: Path, answer: str | dict) -> tuple[AITask, Any, Any, dict[str, Any]]:
    """Validate an answer. Returns (task, request, parsed output, context)."""
    task, req, context = load(request_dir)
    text = answer if isinstance(answer, str) else json.dumps(answer)
    out = task.parse(req, text)  # raises TaskError with a message for the AI
    (Path(request_dir) / "answer.json").write_text(
        out.model_dump_json(indent=2), encoding="utf-8")
    return task, req, out, context


def describe(request_dir: Path) -> dict[str, Any]:
    """Everything an AI needs, as one dict (used by the CLI and MCP tools)."""
    d = Path(request_dir)
    meta = json.loads((d / "request.json").read_text(encoding="utf-8"))
    return {
        "request": str(d), "task": meta["task"],
        "instructions": (d / "instructions.md").read_text(encoding="utf-8"),
        "message": (d / "message.md").read_text(encoding="utf-8"),
        "images": [str(d / n) for n in meta["images"]],
        "schema": json.loads((d / "schema.json").read_text(encoding="utf-8")),
    }


__all__ = ["prepare", "load", "submit", "describe", "TaskError"]
