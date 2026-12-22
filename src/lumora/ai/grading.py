"""The grading task: look at a photo and propose an EditPlan."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from lumora.ai.plan import EditPlan, apply_plan, lock_violations, parse_plan
from lumora.ai.request import GradingRequest, Turn
from lumora.ai.task import AITask, TaskError, register_task
from lumora.core.params import EditParams


def validate_plan(req: GradingRequest, plan: EditPlan) -> EditParams:
    """Apply the plan to the request's state; raise TaskError the model can act on."""
    if (req.finish == "crafted" and req.light_design is None and plan.light_design is None
            and (plan.adjustments or plan.deltas or plan.local or plan.stages)):
        raise TaskError("finish 'crafted' needs `light_design` in the plan: {light, first_look, "
                        "quiet, depth, colour}. Decide it first, then derive the edit from it.")
    params, _ = apply_plan(req.current, plan, set(req.available_masks))
    bad = lock_violations(req.current, params, req.locks)
    if bad:
        raise TaskError("the plan changes locked fields " + ", ".join(bad) + "; the "
                        "photographer locked " + ", ".join(req.locks) + ". Leave them as "
                        "they are.")
    return params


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
        validate_plan(req, plan)
        return plan

    def dump(self, req: GradingRequest) -> tuple[dict[str, Any], list[bytes]]:
        d = asdict(req)
        d.pop("preview_jpeg")
        d.pop("base_preview_jpeg", None)
        d["current"] = req.current.model_dump(mode="json")
        images = [req.preview_jpeg]
        if req.base_preview_jpeg:
            images.append(req.base_preview_jpeg)
        return d, images

    def load(self, data: dict[str, Any], images: list[bytes]) -> GradingRequest:
        d = dict(data)
        d["current"] = EditParams.model_validate(d["current"])
        d["history"] = [Turn(**t) for t in d.get("history", [])]
        base = images[1] if len(images) > 1 else None
        return GradingRequest(preview_jpeg=images[0], base_preview_jpeg=base, **d)

    def fallback(self, req: GradingRequest) -> EditPlan:
        from lumora.ai.providers.rule import RuleBasedProvider

        return RuleBasedProvider().propose(req)


GRADING = register_task(GradingTask())
