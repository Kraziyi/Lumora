"""Provider interfaces: any model that can make decisions for Lumora."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from lumora.ai.task import AITask, TaskError

if TYPE_CHECKING:
    from lumora.ai.plan import EditPlan
    from lumora.ai.request import GradingRequest


class ProviderError(RuntimeError):
    """The provider could not produce a usable answer (missing SDK/key, network, bad output)."""


class ModelProvider:
    """A model Lumora can ask for decisions. It declares which tasks it can run."""

    name: str = "provider"
    remote: bool = False  # True if images leave the machine

    def supports(self, task: AITask) -> bool:
        return False

    def run(self, task: AITask, req: Any) -> Any:
        raise ProviderError(f"{self.name} does not support task '{task.name}'")

    def describe(self) -> str:
        return self.name


class GradingProvider(ModelProvider, ABC):
    """A model that proposes EditPlans (the grading task).

    Implement `propose` directly for models that output parameters without prompting (a
    trained parameter regressor, an adaptive-LUT model). Vision-language models should
    subclass `VisionLanguageProvider` instead, which runs every task.
    """

    def supports(self, task: AITask) -> bool:
        return task.name in ("grading", "edit")

    def run(self, task: AITask, req: Any) -> Any:
        if task.name == "edit":  # one plan per turn; the envelope adds nothing to propose()
            from lumora.ai.answer import Answer

            plan = self.propose(req)
            task.parse(req, Answer(plan=plan).model_dump_json())  # same validation and locks
            return Answer(plan=plan)
        if task.name != "grading":
            return super().run(task, req)
        return self.propose(req)

    @abstractmethod
    def propose(self, request: GradingRequest) -> EditPlan: ...


class VisionLanguageProvider(GradingProvider):
    """A model that takes text + images and returns text. Runs any AITask.

    Subclasses implement `complete` only. Prompting, JSON parsing, validation and one
    repair round are handled here, identically for every model and every task.
    """

    repair_rounds: int = 1

    @abstractmethod
    def complete(self, system: str, messages: list[dict]) -> str:
        """Run one chat completion.

        messages: [{"role": "user"|"assistant", "text": str, "images": [jpeg bytes]}]
        Returns the assistant's text.
        """

    def supports(self, task: AITask) -> bool:
        return True

    def run(self, task: AITask, req: Any) -> Any:
        text, images = task.message(req)
        if self.remote:
            from lumora.ai.privacy import outgoing

            images = outgoing(images)  # faces, as the person's privacy setting says
        messages = [{"role": "user", "text": text, "images": list(images)}]
        last_error = ""
        for _ in range(self.repair_rounds + 1):
            reply = self.complete(task.system(), messages)
            try:
                return task.parse(req, reply)
            except TaskError as e:
                last_error = str(e)
                messages += [{"role": "assistant", "text": reply, "images": []},
                             {"role": "user", "images": [], "text": (
                                 "Your previous answer could not be used: " + last_error[:1500]
                                 + "\nAnswer again with one corrected JSON object only.")}]
        raise ProviderError(f"{self.name}: no valid answer for '{task.name}' after repair: "
                            f"{last_error[:300]}")

    def propose(self, request: GradingRequest) -> EditPlan:
        from lumora.ai.grading import GRADING

        return self.run(GRADING, request)
