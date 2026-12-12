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


class RenderInput(BaseModel):
    input_path: str
    params: EditParams
    output_path: str
    max_side: int | None = None


@tool("render_image", "Render edit parameters onto a RAW/TIFF/JPEG and write a new file "
      "(.tif = 16-bit, .jpg/.png = 8-bit preview). Never overwrites the source.", RenderInput)
def render_image(inp: RenderInput) -> dict[str, Any]:
    from lumora.single.pipeline import render_file

    out = render_file(inp.input_path, inp.params, inp.output_path, max_side=inp.max_side)
    return {"output_path": str(out)}


class BakeLutInput(BaseModel):
    params: EditParams
    output_path: str
    size: int = 33


@tool("export_look_lut", "Bake the pointwise colour part of edit parameters (white balance, "
      "tone, curve, HSL, grading, film/LUT) into a .cube LUT for other apps.", BakeLutInput)
def export_look_lut(inp: BakeLutInput) -> dict[str, Any]:
    from lumora.single.pipeline import bake_look

    return {"output_path": str(bake_look(inp.params, inp.output_path, inp.size))}


class NoInput(BaseModel):
    pass


@tool("list_film_stocks", "List built-in film simulation ids for FilmParams.stock.", NoInput)
def list_film_stocks(inp: NoInput) -> list[str]:
    from lumora.single.film import STOCKS

    return sorted(STOCKS)


class GradeInput(BaseModel):
    input_path: str
    params: EditParams | None = None
    prompt: str | None = None
    provider: str | None = None
    strength: float = 1.0
    rounds: int = 0


@tool("grade_image", "Let a grading model analyse a photo and propose EditParams: with no "
      "prompt it makes an automatic base grade over `params`; with a prompt it changes "
      "`params` as asked (stylisation, corrections). Falls back to rule-based defaults when no "
      "model is available. Returns the new params, scene analysis, intent and warnings.",
      GradeInput)
def grade_image(inp: GradeInput) -> dict[str, Any]:
    from lumora.ai import Grader, GradingSession
    from lumora.core.raw import load

    frame = load(inp.input_path, half_size=True)
    s = GradingSession(frame.data, Grader(inp.provider), params=inp.params, meta=frame.exif)
    r = (s.ask(inp.prompt, inp.strength, inp.rounds) if inp.prompt
         else s.auto(inp.strength, inp.rounds))
    return {"params": r.params.model_dump(), **r.summary()}


class AutoToneInput(BaseModel):
    input_path: str


@tool("auto_tone", "Suggest per-image exposure, highlights and shadows from the histogram "
      "of a RAW/TIFF/JPEG (returns EditParams.tone; merge it into the group's params).",
      AutoToneInput)
def auto_tone_tool(inp: AutoToneInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.single.grading import auto_tone

    return auto_tone(load(inp.input_path, half_size=True).data).tone.model_dump()
