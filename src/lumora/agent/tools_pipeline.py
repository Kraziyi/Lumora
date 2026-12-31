"""One call for the technical steps of a multi-image job (#74)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool


class PrepareNightSetsInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str] = Field(..., description="Photos or folders of one evening")
    prompt: str | None = None


@tool("prepare_night_sets", "Start an AI decision on what each frame of an evening is for (sky "
      "stack, foreground by focus position, darks, flats). Returns spec_id, a contact sheet and "
      "one line per frame. Decide, then call run_pipeline night_landscape with "
      "plans.night_sets.", PrepareNightSetsInput, category="multi",
      decision=Decision("Which frames are the sky, the foreground (per focus position), darks "
                        "and flats, and which are left out.", "night_sets",
                        "by settings, brightness, detail, stars and whether the focus moved"))
def prepare_night_sets_tool(inp: PrepareNightSetsInput) -> dict[str, Any]:
    """Prepare sorting an evening's files for `run_pipeline` `night_landscape`: contact sheet
    and per frame time, settings, brightness, detail, stars, whether the focus moved."""
    from lumora.ai import external
    from lumora.ai.night_sets import NIGHT_SETS_TASK, build_night_sets_request, find_files
    from lumora.ai.request import requests_root

    try:
        req, files = build_night_sets_request(find_files(inp.files), inp.prompt)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
    d = external.prepare(NIGHT_SETS_TASK, req, requests_root(files), context={
        "files": [str(f.resolve()) for f in files]})
    return external.describe(d, include_spec=inp.include_spec)


class RunPipelineInput(BaseModel):
    recipe: Literal["hdr", "focus", "panorama", "milky_way", "night_panorama", "star_trails",
                    "night_landscape"] = Field(description=(
        "Which chain of steps"))
    files: list[str] = Field(..., description="night_landscape also takes folders")
    output_path: str = Field(..., description="Linear .tif, ready for prepare_edit")
    plans: dict[str, dict[str, Any]] | None = Field(
        None, description="Your plan for single steps, by tool name (e.g. stack_astro); the "
                          "other steps run on their rules")
    provider: str | None = None
    keep_steps: bool = Field(False, description="Keep the files of the steps in between")
    decided_by: str = "external-agent"


@tool("run_pipeline", "Merge, stack or stitch and clean in one call, up to the point where "
      "grading starts: hdr, focus, panorama, milky_way (stack, light pollution, sky clean-up), "
      "night_panorama, star_trails, night_landscape (all files of an evening: sorts them, applies "
      "darks and flats, merges brackets and focus positions of the land, stacks the sky, joins "
      "both). Steps run on their rules and report confidence and checks; "
      "look at the picture only when `warnings` is not empty. In review mode an unsure step "
      "returns status paused with a request for that step.", RunPipelineInput, category="multi")
def run_pipeline_tool(inp: RunPipelineInput) -> dict[str, Any]:
    """The technical steps of a multi-image job in one call: `hdr`, `focus`, `panorama`,
    `milky_way` (stack, light pollution, sky clean-up), `night_panorama`, `star_trails`,
    `night_landscape` (all files of an evening, see below); writes a linear TIFF ready for
    `prepare_edit`. Reports per step who decided, confidence and checks; an image only when
    something fired. `plans` gives your plan for single steps."""
    from lumora.ai.pipeline import run_pipeline
    from lumora.ai.task import TaskError

    try:
        return run_pipeline(inp.recipe, inp.files, inp.output_path, inp.plans, inp.provider,
                            inp.keep_steps, inp.decided_by)
    except (TaskError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}
