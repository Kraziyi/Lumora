"""Lumora's AI layer: any model can make decisions for any module, with rule fallbacks.

- Generic tasks (`AITask`, `run_task`): grading, meteor review, and every future decision.
- Grading (`Grader`, `GradingSession`, `EditPlan`): scene analysis and prompt-driven edits.

See docs/ai-core.md.
"""

from lumora.ai.grader import Grader, GradingResult, GradingSession
from lumora.ai.plan import PLAN_VERSION, EditPlan, LocalEdit, PlanError, SceneAnalysis, apply_plan
from lumora.ai.providers import (
    GradingProvider,
    ModelProvider,
    ProviderError,
    VisionLanguageProvider,
    create_provider,
    register_provider,
)
from lumora.ai.request import GradingRequest, build_request
from lumora.ai.task import AITask, Attempt, TaskError, TaskResult, get_task, list_tasks, run_task

__all__ = [
    "AITask", "TaskError", "TaskResult", "get_task", "list_tasks", "run_task", "ModelProvider",
    "Attempt", "EditPlan", "Grader", "GradingProvider", "GradingRequest", "GradingResult",
    "GradingSession", "LocalEdit", "PLAN_VERSION", "PlanError", "ProviderError", "SceneAnalysis",
    "VisionLanguageProvider", "apply_plan", "build_request", "create_provider",
    "register_provider",
]
