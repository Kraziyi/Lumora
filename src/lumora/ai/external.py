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

import hashlib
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
    text, visible = task.message(req)
    # Keep lossless access to individual crops for reloading a tiled review,
    # but expose only the same sheets the built-in provider receives.
    archived = {}
    if task.name == "meteor_review" and images != visible:
        crops = []
        for i, crop in enumerate(images):
            name = f"crop_{i}.jpg"
            (d / name).write_bytes(crop)
            crops.append(name)
        archived["original_images"] = crops
        images = visible
    names = []
    for i, img in enumerate(images):
        name = f"image_{i}.jpg"
        (d / name).write_bytes(img)
        names.append(name)
    (d / "instructions.md").write_text(task.system(), encoding="utf-8")
    (d / "message.md").write_text(text, encoding="utf-8")
    (d / "schema.json").write_text(json.dumps(task.schema(), indent=2), encoding="utf-8")
    (d / "request.json").write_text(json.dumps({
        "task": task.name, "created": datetime.now().isoformat(timespec="seconds"),
        **archived, "images": names, "request": data, "context": context or {},
    }, indent=2, default=str), encoding="utf-8")
    return d


def load(request_dir: Path) -> tuple[AITask, Any, dict[str, Any]]:
    d = Path(request_dir)
    meta = json.loads((d / "request.json").read_text(encoding="utf-8"))
    task = get_task(meta["task"])
    images = [(d / n).read_bytes() for n in meta.get("original_images", meta["images"])]
    return task, task.load(meta["request"], images), meta.get("context", {})


def submit(request_dir: Path, answer: str | dict) -> tuple[AITask, Any, Any, dict[str, Any]]:
    """Validate an answer. Returns (task, request, parsed output, context)."""
    task, req, context = load(request_dir)
    text = answer if isinstance(answer, str) else json.dumps(answer)
    out = task.parse(req, text)  # raises TaskError with a message for the AI
    (Path(request_dir) / "answer.json").write_text(
        out.model_dump_json(indent=2), encoding="utf-8")
    return task, req, out, context


def spec_id(task: str, instructions: str, schema: Any) -> str:
    """`<task>@<sha256[:12]>` of a task's instructions and answer schema: an agent that has
    read the spec with this id does not need it again until the id changes."""
    h = hashlib.sha256(instructions.encode("utf-8"))
    h.update(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return f"{task}@{h.hexdigest()[:12]}"


def task_spec(task_name: str) -> dict[str, Any]:
    """A task's full spec (instructions + answer schema) and its spec_id."""
    from lumora.ai.task import get_task

    t = get_task(task_name)
    instructions, schema = t.system(), t.schema()
    return {"task": t.name, "spec_id": spec_id(t.name, instructions, schema),
            "instructions": instructions, "schema": schema}


def describe(request_dir: Path, include_spec: bool = True) -> dict[str, Any]:
    """Everything an AI needs, as one dict (used by the CLI and MCP tools).

    With include_spec=False the instructions and schema are left out and only their spec_id
    is returned (#71): agents fetch the spec once with `get_task_spec` / `lumora ai spec`."""
    d = Path(request_dir)
    meta = json.loads((d / "request.json").read_text(encoding="utf-8"))
    instructions = (d / "instructions.md").read_text(encoding="utf-8")
    schema = json.loads((d / "schema.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "request": str(d), "task": meta["task"],
        "spec_id": spec_id(meta["task"], instructions, schema),
        "message": (d / "message.md").read_text(encoding="utf-8"),
        "images": [str(d / n) for n in meta["images"]],
    }
    if include_spec:
        out["instructions"], out["schema"] = instructions, schema
    return out


__all__ = ["prepare", "load", "submit", "describe", "spec_id", "task_spec", "TaskError"]
