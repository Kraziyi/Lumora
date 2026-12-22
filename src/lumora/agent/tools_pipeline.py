"""One call for the technical steps of a multi-image job (#74)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.tools import tool


class RunPipelineInput(BaseModel):
    recipe: Literal["hdr", "focus", "panorama", "milky_way", "night_panorama", "star_trails"]
    files: list[str]
    output_path: str = Field(..., description="Linear .tif, ready for prepare_edit")
    plans: dict[str, dict[str, Any]] | None = Field(
        None, description="Your plan for single steps, by tool name (e.g. stack_astro); the "
                          "other steps run on their rules")
    provider: str | None = None
    keep_steps: bool = Field(False, description="Keep the files of the steps in between")
    decided_by: str = "external-agent"


@tool("run_pipeline", "Merge, stack or stitch and clean in one call, up to the point where "
      "grading starts: hdr, focus, panorama, milky_way (stack, light pollution, sky clean-up), "
      "night_panorama, star_trails. Steps run on their rules and report confidence and checks; "
      "look at the picture only when `warnings` is not empty. In review mode an unsure step "
      "returns status paused with a request for that step.", RunPipelineInput, category="multi")
def run_pipeline_tool(inp: RunPipelineInput) -> dict[str, Any]:
    from lumora.ai.pipeline import run_pipeline
    from lumora.ai.task import TaskError

    try:
        return run_pipeline(inp.recipe, inp.files, inp.output_path, inp.plans, inp.provider,
                            inp.keep_steps, inp.decided_by)
    except (TaskError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}
