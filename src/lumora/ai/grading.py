"""The grading task: look at a photo and propose an EditPlan."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from lumora.ai.plan import EditPlan, apply_plan, parse_plan
from lumora.ai.request import GradingRequest, Turn
from lumora.ai.task import AITask, register_task
from lumora.core.params import EditParams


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

    def dump(self, req: GradingRequest) -> tuple[dict[str, Any], list[bytes]]:
        d = asdict(req)
        d.pop("preview_jpeg")
        d["current"] = req.current.model_dump(mode="json")
        return d, [req.preview_jpeg]

    def load(self, data: dict[str, Any], images: list[bytes]) -> GradingRequest:
        d = dict(data)
        d["current"] = EditParams.model_validate(d["current"])
        d["history"] = [Turn(**t) for t in d.get("history", [])]
        return GradingRequest(preview_jpeg=images[0], **d)

    def fallback(self, req: GradingRequest) -> EditPlan:
        from lumora.ai.providers.rule import RuleBasedProvider

        return RuleBasedProvider().propose(req)


GRADING = register_task(GradingTask())
