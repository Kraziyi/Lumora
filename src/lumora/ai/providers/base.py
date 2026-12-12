"""The provider interface every grading model implements."""

from __future__ import annotations

from abc import ABC, abstractmethod

from lumora.ai.plan import EditPlan, PlanError, apply_plan, parse_plan
from lumora.ai.request import GradingRequest


class ProviderError(RuntimeError):
    """The provider could not produce a usable plan (missing SDK/key, network, bad output)."""


class GradingProvider(ABC):
    """Looks at a request and proposes an EditPlan.

    Implement `propose` directly for models that output parameters without prompting (a
    trained parameter regressor, an adaptive-LUT model). Vision-language models should
    subclass `VisionLanguageProvider` instead.
    """

    name: str = "provider"
    remote: bool = False  # True if the preview leaves the machine

    @abstractmethod
    def propose(self, request: GradingRequest) -> EditPlan: ...

    def describe(self) -> str:
        return self.name


class VisionLanguageProvider(GradingProvider):
    """A model that takes text + images and returns text.

    Subclasses implement `complete` only. Prompting, JSON parsing, validation and one
    repair round are handled here, identically for every model.
    """

    repair_rounds: int = 1

    @abstractmethod
    def complete(self, system: str, messages: list[dict]) -> str:
        """Run one chat completion.

        messages: [{"role": "user"|"assistant", "text": str, "images": [jpeg bytes]}]
        Returns the assistant's text.
        """

    def propose(self, request: GradingRequest) -> EditPlan:
        from lumora.ai.prompts import repair_text, system_prompt, user_text

        system = system_prompt()
        messages = [{"role": "user", "text": user_text(request),
                     "images": [request.preview_jpeg]}]
        last_error = ""
        for _ in range(self.repair_rounds + 1):
            reply = self.complete(system, messages)
            try:
                plan = parse_plan(reply)
                # Validate now so the model can repair errors it caused.
                apply_plan(request.current, plan, set(request.available_masks))
                return plan
            except PlanError as e:
                last_error = str(e)
                messages += [{"role": "assistant", "text": reply, "images": []},
                             {"role": "user", "text": repair_text(last_error), "images": []}]
        raise ProviderError(f"{self.name}: no valid plan after repair: {last_error[:300]}")
