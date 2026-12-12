"""Model-driven grading: any model looks at the photo and proposes how to edit it.

See docs/ai-core.md. Public API:

    from lumora.ai import Grader, GradingSession, EditPlan
"""

from lumora.ai.grader import Attempt, Grader, GradingResult, GradingSession
from lumora.ai.plan import PLAN_VERSION, EditPlan, LocalEdit, PlanError, SceneAnalysis, apply_plan
from lumora.ai.providers import (
    GradingProvider,
    ProviderError,
    VisionLanguageProvider,
    create_provider,
    register_provider,
)
from lumora.ai.request import GradingRequest, build_request

__all__ = [
    "Attempt", "EditPlan", "Grader", "GradingProvider", "GradingRequest", "GradingResult",
    "GradingSession", "LocalEdit", "PLAN_VERSION", "PlanError", "ProviderError", "SceneAnalysis",
    "VisionLanguageProvider", "apply_plan", "build_request", "create_provider",
    "register_provider",
]
