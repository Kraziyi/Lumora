"""The multi-turn edit task and its answer envelope (`lumora.answer/2`).

One turn of a human-in-the-loop edit: the AI sees the current state (HEAD), the starting
point, the path of earlier steps (including the photographer's own changes), locked fields
and feedback, and answers with one of

- `plan`: one edit plan, optionally in stages (each stage is a visible intermediate state);
- `variants`: 2-4 alternative plans for the photographer to choose from;
- `clarify`: one question with options, when the request is ambiguous.

`message` and `suggestions` are shown to the photographer. A bare `EditPlan` JSON object is
still accepted and treated as `kind: "plan"`. See docs/ai-contract.md.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from lumora.ai.grading import GradingTask, validate_plan
from lumora.ai.plan import EditPlan, drop_locked
from lumora.ai.request import GradingRequest
from lumora.ai.task import TaskError, extract_json, register_task

ANSWER_VERSION = "lumora.answer/2"
MAX_VARIANTS = 4
MAX_SUGGESTIONS = 5


class Variant(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = Field(description="A few words naming the direction")
    plan: EditPlan


class Clarify(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question: str
    options: list[str] = Field(min_length=2, max_length=4,
                               description="Answers the photographer can pick")


class Answer(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: str = ANSWER_VERSION
    kind: Literal["plan", "variants", "clarify"] = "plan"
    message: str = Field("", description="One or two sentences for the photographer")
    plan: EditPlan | None = None
    variants: list[Variant] = []
    clarify: Clarify | None = None
    suggestions: list[str] = Field([], description="Short next prompts the photographer "
                                                   "might want, at most 5")

    @field_validator("suggestions")
    @classmethod
    def _few(cls, v: list[str]) -> list[str]:
        return [s for s in v if s.strip()][:MAX_SUGGESTIONS]

    @model_validator(mode="after")
    def _matches_kind(self) -> Answer:
        if self.kind == "plan" and self.plan is None:
            raise ValueError("kind 'plan' needs a `plan`")
        if self.kind == "variants" and not 2 <= len(self.variants) <= MAX_VARIANTS:
            raise ValueError(f"kind 'variants' needs 2-{MAX_VARIANTS} variants")
        if self.kind == "clarify" and self.clarify is None:
            raise ValueError("kind 'clarify' needs `clarify` with a question and options")
        return self

    def plans(self) -> list[tuple[str, EditPlan]]:
        if self.kind == "plan":
            return [("", self.plan)]
        if self.kind == "variants":
            return [(v.label, v.plan) for v in self.variants]
        return []


def parse_answer(text: str) -> Answer:
    """Parse an answer envelope, or a bare EditPlan (treated as kind 'plan')."""
    data = extract_json(text)
    try:
        if isinstance(data, dict) and ("kind" in data or str(
                data.get("version", "")).startswith("lumora.answer")):
            return Answer.model_validate(data)
        return Answer(plan=EditPlan.model_validate(data))
    except ValidationError as e:
        raise TaskError(str(e)) from e


ANSWER_GUIDE = f"""

## Answer envelope ({ANSWER_VERSION})

This is a conversation with the photographer, one turn at a time. Wrap your decision in:
{{
  "version": "{ANSWER_VERSION}",
  "kind": "plan" | "variants" | "clarify",
  "message": str (one or two sentences for the photographer: what you saw, what you changed),
  "plan": <edit plan as above> (kind "plan"),
  "variants": [{{"label": str, "plan": <edit plan>}}, ...] (kind "variants", 2-4 directions),
  "clarify": {{"question": str, "options": [str, ...]}} (kind "clarify", 2-4 options),
  "suggestions": [str] (up to 5 short next requests the photographer might make)
}}

Stages: when a change has several distinct steps (for example tone, then colour, then sky, \
then a film look), put them in plan.stages as [{{"name": str, "adjustments": {{...}}, \
"local": [...], "remove_local": [...], "note": str}}]. Each stage is rendered as an \
intermediate state the photographer can look at and continue from. Use stages only when they \
help; a small change is one plan without stages.

Clarify: ask only when the request is genuinely ambiguous and a wrong guess would waste a \
turn. Ask one question and give 2-4 concrete options.

Locked fields must keep their current values. Changes the photographer made by hand appear \
in the edit path; build on them instead of reverting them.
"""


class EditTask(GradingTask):
    """One turn of a multi-turn edit: answers with an `Answer` envelope."""

    name = "edit"
    output = Answer

    def system(self) -> str:
        return super().system() + ANSWER_GUIDE

    def message(self, req: GradingRequest) -> tuple[str, list[bytes]]:
        from lumora.ai.prompts import user_text

        parts = [user_text(req)]
        if req.base_preview_jpeg:
            parts.append("Image 1 is the current state. Image 2 is the starting point of this "
                         "edit, for reference.")
        if req.path:
            parts.append("Edit path so far (oldest first):\n" + "\n".join(
                f"- {p}" for p in req.path[-12:]))
        if req.locks:
            parts.append("Locked fields (keep their current values): " + ", ".join(req.locks))
        if req.feedback:
            parts.append("Photographer feedback:\n" + "\n".join(
                f"- {f}" for f in req.feedback[-10:]))
        if req.request_kind == "variants":
            parts.append(f"Answer with kind \"variants\": {req.n_variants} clearly different "
                         "directions, each a complete plan with a short label.")
        return "\n\n".join(parts), self.images(req)

    @staticmethod
    def images(req: GradingRequest) -> list[bytes]:
        return [req.preview_jpeg] + ([req.base_preview_jpeg] if req.base_preview_jpeg else [])

    def parse(self, req: GradingRequest, text: str) -> Answer:  # type: ignore[override]
        ans = parse_answer(text)
        for label, plan in ans.plans():
            try:
                validate_plan(req, plan)
            except TaskError as e:
                raise TaskError(f"variant '{label}': {e}" if label else str(e)) from e
        return ans

    def fallback(self, req: GradingRequest) -> Answer:  # type: ignore[override]
        plan = drop_locked(super().fallback(req), req.locks)
        return Answer(plan=plan, message="Rule-based adjustment (no AI model was available).")

    def schema(self) -> dict[str, Any]:
        return Answer.model_json_schema()


EDIT = register_task(EditTask())
