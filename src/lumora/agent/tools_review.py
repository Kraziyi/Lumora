"""Tools for the final check of an edit (#32)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool

_DECISION = Decision("Is the result better than the camera's picture, what is damaged, and "
                     "which small corrections repair it.", "review",
                     "every check that fires is an issue; only rims, grain, banding and "
                     "clipping are repaired")


class PrepareReviewInput(BaseModel):
    input_path: str
    node: str | None = Field(None, description="State to check (default HEAD)")
    prompt: str | None = None
    include_spec: bool = Field(False, description="Also return full instructions and schema")


@tool("prepare_review", "Look closely at an edit, after every turn and before export: the "
      "camera's picture beside the result, enlarged before/after pairs of the places that "
      "changed worst (rims, blotches, colour, shade), and the measurements. Judge it as an "
      "ordinary viewer and as a photographer, then call submit_review; repeat until it is "
      "good.", PrepareReviewInput,
      category="ai", decision=_DECISION)
def prepare_review_tool(inp: PrepareReviewInput) -> dict[str, Any]:
    """The close look after every turn and before export: the camera's picture beside the
    result, enlarged before/after pairs of the places that changed worst (rims, blotches,
    colour), metrics and checks; the sun or moon and up to two faces (healed spots circled)
    always get an enlarged look."""
    from lumora.ai import external
    from lumora.ai.review import prepare_review

    try:
        return external.describe(prepare_review(inp.input_path, inp.prompt, inp.node),
                                 inp.include_spec)
    except KeyError as e:
        return {"rejected": True, "reason": str(e)}


class SubmitReviewInput(BaseModel):
    request: str
    plan: dict[str, Any] = Field(..., description="{verdict, issues, plan, message}")
    decided_by: str = "external-agent"


@tool("submit_review", "Submit the answer for a prepare_review request. The verdict is kept with "
      "the state; a repair plan becomes a new state with its own metrics and checks.",
      SubmitReviewInput, category="ai")
def submit_review_tool(inp: SubmitReviewInput) -> dict[str, Any]:
    """Submit a review: the verdict (`good`, `fix`, `worse_than_start`) is kept with the state,
    a repair plan becomes a new state through the usual guards and locks, with its own metrics.
    """
    from lumora.ai.review import submit_review
    from lumora.ai.task import TaskError

    try:
        return submit_review(inp.request, inp.plan, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


class AutoReviewInput(BaseModel):
    input_path: str
    node: str | None = Field(None, description="State to check (default HEAD)")
    prompt: str | None = None
    provider: str | None = None


@tool("auto_review", "Final check and repair in one call, by a built-in provider chain or the "
      "rule (measured damage only, no judgement of taste).", AutoReviewInput, category="ai",
      decision=_DECISION)
def auto_review_tool(inp: AutoReviewInput) -> dict[str, Any]:
    """Check and repair in one step by a built-in provider or the rule."""
    from lumora.ai.review import auto_review
    from lumora.ai.task import TaskError

    try:
        return auto_review(inp.input_path, inp.prompt, inp.provider, inp.node)
    except (TaskError, KeyError) as e:
        return {"rejected": True, "reason": str(e)}
