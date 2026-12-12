"""Tool registry. Tools take/return JSON-serialisable values only (paths, params, scores)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: Callable[[BaseModel], Any]
    destructive: bool = False  # requires confirmation in UI / agent

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "input_schema": self.input_model.model_json_schema()}

    def __call__(self, raw: dict[str, Any]) -> Any:
        return self.fn(self.input_model.model_validate(raw))


REGISTRY: dict[str, Tool] = {}


def tool(name: str, description: str, input_model: type[BaseModel], destructive: bool = False):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, input_model, fn, destructive)
        return fn

    return deco


# ---- built-in tools -------------------------------------------------------------------
from lumora.core.params import EditParams  # noqa: E402


class AdjustInput(BaseModel):
    group_id: str
    params: EditParams
    reason: str


@tool("adjust_group", "Replace the edit parameters of a group (undoable). "
      "Use for any tonal, color, local-mask or film-look change.", AdjustInput)
def adjust_group(inp: AdjustInput) -> dict[str, Any]:
    raise NotImplementedError("phase 3: load project, push EditStep, re-render preview")


class ListInput(BaseModel):
    project_root: str


@tool("list_groups", "List groups in a project with kind, file count and current params.",
      ListInput)
def list_groups(inp: ListInput) -> list[dict[str, Any]]:
    from pathlib import Path

    from lumora.core.project import Project

    proj = Project.open(Path(inp.project_root))
    return [{"id": g.id, "kind": g.kind, "files": len(g.files),
             "params": g.current().model_dump()} for g in proj.groups]
