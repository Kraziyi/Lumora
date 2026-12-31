"""Let any AI outside Lumora answer an AI task: prepare -> (the AI looks and decides) -> submit.

This is how an agent such as Claude in a chat, Claude Code, or a future app that calls a
cloud model uses Lumora. `prepare` writes everything the AI needs into a request folder:

    instructions.md   the task instructions (identical to what built-in providers get)
    message.md        this request: statistics, current parameters, photographer's prompt
    schema.json       JSON schema of the answer
    image_0.jpg ...   the downscaled preview(s) to look at
    original_0.jpg .. what they were made from, when the task shows them on a sheet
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


def compact_schema(schema, instructions):
    """Remove display labels and repeated prose, never validation keywords or data."""
    prose = " ".join(instructions.split())

    def visit(node):
        if not isinstance(node, dict):
            return node
        out = {}
        for key, value in node.items():
            if key == "title":
                continue
            if key == "description" and " ".join(value.split()) in prose:
                continue
            if key in ("properties", "$defs", "patternProperties", "dependentSchemas"):
                value = {k: visit(v) for k, v in value.items()}
            elif key in ("anyOf", "oneOf", "allOf", "prefixItems"):
                value = [visit(v) for v in value]
            elif key in ("items", "additionalProperties", "contains", "not", "if", "then", "else"):
                value = visit(value)
            out[key] = value
        return out

    return visit(schema)


def prepare(task: AITask | str, req: Any, root: Path,
            context: dict[str, Any] | None = None) -> Path:
    """Write a request folder under `root` and return its path."""
    task = get_task(task) if isinstance(task, str) else task
    from lumora.ai.privacy import note_once, outgoing

    data, kept = task.dump(req)
    text, images = task.message(req)
    same = kept == images
    images = outgoing(images)  # whoever answers may be anywhere
    note = note_once(images)
    d = Path(root) / _new_id(task.name)
    d.mkdir(parents=True)

    def write(prefix: str, pictures: list[bytes]) -> list[str]:
        for i, img in enumerate(pictures):
            (d / f"{prefix}_{i}.jpg").write_bytes(img)
        return [f"{prefix}_{i}.jpg" for i in range(len(pictures))]

    names = write("image", images)
    # A task may show its pictures in another form than it needs to load the request again
    # (many crops as one sheet): then the originals stay beside it, for `load` only.
    archived = {} if same else {"original_images": write("original", outgoing(kept))}
    (d / "instructions.md").write_text(task.system(), encoding="utf-8")
    # Hash the same newline-normalised snapshot that describe() reads back.
    instructions = (d / "instructions.md").read_text(encoding="utf-8")
    schema = task.schema()
    sid = spec_id(task.name, instructions, schema)
    (d / "message.md").write_text(
        f"Spec: {sid} (unchanged unless this id changes)\n{text}", encoding="utf-8")
    (d / "schema.json").write_text(json.dumps(compact_schema(schema, instructions),
                                              separators=(",", ":")), encoding="utf-8")
    # Keep the original snapshot for include_spec even after a software update.
    (d / "schema.full.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (d / "request.json").write_text(json.dumps({
        "task": task.name, "created": datetime.now().isoformat(timespec="seconds"),
        **archived, "images": names, "request": data, "context": context or {},
        **({"privacy_note": note} if note else {}),
    }, indent=2, default=str), encoding="utf-8")
    return d


def read_meta(request_dir: Path | str) -> dict[str, Any]:
    """request.json of a request folder; says how to get a folder when there is none."""
    p = Path(request_dir) / "request.json"
    if not p.is_file():
        raise FileNotFoundError(f"no request at {request_dir}: pass the `request` path that a "
                                "prepare_ tool returned, or call that tool again")
    return json.loads(p.read_text(encoding="utf-8"))


def load(request_dir: Path) -> tuple[AITask, Any, dict[str, Any]]:
    d = Path(request_dir)
    meta = read_meta(d)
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
    """A task's compact spec (instructions + answer schema) and its spec_id."""
    from lumora.ai.task import get_task

    t = get_task(task_name)
    instructions, schema = t.system(), t.schema()
    return {"task": t.name, "spec_id": spec_id(t.name, instructions, schema),
            "instructions": instructions, "schema": compact_schema(schema, instructions)}


def describe(request_dir: Path, include_spec: bool = True) -> dict[str, Any]:
    """Everything an AI needs, as one dict (used by the CLI and MCP tools).

    With include_spec=False the instructions and schema are left out and only their spec_id
    is returned (#71): agents fetch the spec once with `get_task_spec` / `lumora ai spec`."""
    d = Path(request_dir)
    meta = read_meta(d)
    instructions = (d / "instructions.md").read_text(encoding="utf-8")
    full = d / "schema.full.json"
    schema = json.loads((full if full.exists() else d / "schema.json").read_text(encoding="utf-8"))
    sid = spec_id(meta["task"], instructions, schema)
    message = (d / "message.md").read_text(encoding="utf-8")
    if full.exists():
        message = message.removeprefix(f"Spec: {sid} (unchanged unless this id changes)\n")
    out: dict[str, Any] = {
        "request": str(d), "task": meta["task"],
        "spec_id": sid, "message": message,
        "images": [str(d / n) for n in meta["images"]],
    }
    if meta.get("privacy_note"):
        out["privacy_note"] = meta["privacy_note"]
    if include_spec:
        out["instructions"], out["schema"] = instructions, schema
    return out


__all__ = ["prepare", "load", "submit", "describe", "spec_id", "task_spec", "TaskError"]
