"""Tools that let an AI use a script of its own on a photo (lumora.ai.scripted)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.masks.spec import MaskSpec


class PrepareScriptInput(BaseModel):
    input_path: str
    node: str | None = Field(None, description="State to start from (default: the current one)")
    step: str | None = Field(None, description=(
        "Make this adopted step anew, e.g. s1: the picture then lacks it"))


@tool("prepare_script", "Hand out the photo for a script you write yourself, when no tool does "
      "what this one photo needs (rebuild what a thing hid, clean an odd pattern). Writes the "
      "full-size picture before the grade on this computer; Lumora never runs the script.",
      PrepareScriptInput, category="ai",
      decision=Decision("whether this photo needs a script, and what the script does", None,
                        "none: without an AI there is no script"))
def prepare_script_tool(inp: PrepareScriptInput) -> dict[str, Any]:
    from lumora.ai.scripted import hand_out

    return hand_out(inp.input_path, inp.node, inp.step)


class SubmitScriptInput(BaseModel):
    input_path: str
    step: str = Field(description="From prepare_script, e.g. s1")
    result_path: str | None = Field(None, description=(
        "The changed picture (16-bit TIFF or PNG, same size). Leave out to change only the "
        "strength or mask of an adopted step"))
    mask: str | MaskSpec | None = Field(None, description=(
        "Adopt the change only here (a named mask or a drawn one); null = everywhere the "
        "script changed something"))
    mask_path: str | None = Field(None, description=(
        "A grey picture of the same size instead, white = adopt"))
    note: str = Field("", max_length=120, description="What was done, in one line")
    script_path: str | None = Field(None, description="The script, kept as a record")
    strength: float | None = Field(None, ge=0, le=1, description="0 takes the step out")


@tool("submit_script", "Take in what your script changed, inside a mask, as a step before the "
      "grade: checked, shown before and after, and it can be faded or undone.",
      SubmitScriptInput, category="ai")
def submit_script_tool(inp: SubmitScriptInput) -> dict[str, Any]:
    from lumora.ai.scripted import take_in

    script = None
    if inp.script_path is not None:
        p = Path(inp.script_path)
        if not p.is_file():
            raise ValueError(f"no file {p}")
        script = p.read_text(encoding="utf-8", errors="replace")
    return take_in(inp.input_path, inp.step, inp.result_path, mask=inp.mask,
                   mask_path=inp.mask_path, note=inp.note, script=script,
                   strength=inp.strength)
