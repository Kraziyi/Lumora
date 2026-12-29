"""Straighten, perspective and crop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import ImageInput

# ---- framing: straighten and crop ----------------------------------------------------------

class PrepareFramingInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    input_path: str
    prompt: str | None = None
    locked: list[str] = []
    upright: bool = Field(False, description="The person wants upright verticals (buildings)")


@tool("prepare_framing", "Start an AI decision on straightening, perspective and cropping. "
      "Returns spec_id, the measured tilt (horizon / vertical lines) and convergence, the current "
      "geometry, fields the user locked, the photo with the measured lines "
      "drawn and the photo levelled with a thirds grid. Decide, then call submit_framing.",
      PrepareFramingInput, category="ai",
      decision=Decision("Rotation and crop (aspect, box); user-set fields stay locked.",
                        "framing", "level by a confident measurement within 10 deg; no crop"))
def prepare_framing_tool(inp: PrepareFramingInput) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.framing import prepare_framing

    try:
        return external.describe(prepare_framing(inp.input_path, inp.prompt, inp.locked,
                                                 inp.upright),
                                 include_spec=inp.include_spec)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}


class SubmitFramingInput(BaseModel):
    request: str
    plan: dict[str, Any]
    output_path: str | None = None
    decided_by: str = "external-agent"


@tool("submit_framing", "Submit the plan for a prepare_framing request. Lumora validates it "
      "(locked fields, crop inside the frame, aspect matches), records it in the edit "
      "history and renders output_path if given.", SubmitFramingInput, category="ai")
def submit_framing_tool(inp: SubmitFramingInput) -> dict[str, Any]:
    from lumora.ai.framing import submit_framing
    from lumora.ai.task import TaskError

    try:
        return submit_framing(inp.request, inp.plan, inp.decided_by, inp.output_path)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


class AutoFramingInput(BaseModel):
    input_path: str
    prompt: str | None = None
    locked: list[str] = []
    provider: str | None = None
    plan: dict[str, Any] | None = None
    decided_by: str = "external-agent"
    output_path: str | None = None
    upright: bool = Field(False, description="Also make converging verticals of buildings "
                                             "parallel (camera tilted up or down)")


@tool("auto_framing", "Straighten, upright, crop in one call: with a direct plan, a built-in "
      "provider chain, or the rule (level by the measured horizon or verticals when confident). "
      "Records the step in the edit history.", AutoFramingInput, category="ai",
      decision=Decision("Rotation and crop (aspect, box); user-set fields stay locked.",
                        "framing", "level by a confident measurement within 10 deg; no crop"))
def auto_framing_tool(inp: AutoFramingInput) -> dict[str, Any]:
    from lumora.ai.framing import auto_framing
    from lumora.ai.task import TaskError

    try:
        return auto_framing(inp.input_path, inp.prompt, inp.locked, inp.provider, inp.plan,
                            inp.decided_by, inp.output_path, inp.upright)
    except (TaskError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}


class SetGeometryInput(BaseModel):
    input_path: str
    rotate_deg: float | None = None
    perspective_v: float | None = Field(None, description="-1..1, + opens the top")
    perspective_h: float | None = Field(None, description="-1..1, + opens the left side")
    crop: tuple[float, float, float, float] | None = None
    clear_crop: bool = False
    unlock: list[str] = []
    output_path: str | None = None


@tool("set_geometry", "Inspect the image only for nonempty checks or final review. "
      "The user's own straighten/perspective/crop: sets rotate_deg, perspective and/or crop (x, y, "
      "w, h in 0..1 after rotation) as an edit step. Fields set here are locked for the AI "
      "(framing keeps them) until listed in unlock.", SetGeometryInput, category="ai")
def set_geometry_tool(inp: SetGeometryInput) -> dict[str, Any]:
    from pydantic import ValidationError as VErr

    from lumora.ai.framing import set_geometry

    try:
        return set_geometry(inp.input_path, inp.rotate_deg, inp.crop, inp.clear_crop,
                            inp.unlock, inp.output_path, inp.perspective_v,
                            inp.perspective_h)
    except (ValueError, VErr) as e:
        return {"rejected": True, "reason": str(e)}


@tool("measure_level", "Measure how far a photo is tilted from its horizon and vertical "
      "lines: the rotate_deg correction, which cue it comes from, confidence and the horizon "
      "height; and `upright`, what makes converging verticals of buildings parallel. "
      "Measurement only.", ImageInput, category="single")
def measure_level_tool(inp: ImageInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.single.level import estimate_level, estimate_upright

    img = load(Path(inp.input_path), half_size=True).data
    return {**estimate_level(img), "upright": estimate_upright(img)}
