"""The grading task: look at a photo and propose an EditPlan."""

from __future__ import annotations

from lumora.ai.plan import EditPlan, apply_plan, parse_plan
from lumora.ai.request import GradingRequest
from lumora.ai.task import AITask, register_task


class GradingTask(AITask[GradingRequest, EditPlan]):
    name = "grading"
    output = EditPlan

    def system(self) -> str:
        from lumora.ai.prompts import system_prompt

        return system_prompt()

    def message(self, req: GradingRequest) -> tuple[str, list[bytes]]:
        from lumora.ai.prompts import user_text

        return user_text(req), [req.preview_jpeg]

    def parse(self, req: GradingRequest, text: str) -> EditPlan:
        plan = parse_plan(text)
        # Validate now so the model can repair errors it caused.
        apply_plan(req.current, plan, set(req.available_masks))
        return plan

    def fallback(self, req: GradingRequest) -> EditPlan:
        from lumora.ai.providers.rule import RuleBasedProvider

        return RuleBasedProvider().propose(req)


GRADING = register_task(GradingTask())
