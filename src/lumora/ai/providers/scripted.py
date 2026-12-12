"""Test doubles: providers that replay fixed answers without any network."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from lumora.ai.plan import EditPlan
from lumora.ai.providers.base import GradingProvider, ProviderError, VisionLanguageProvider
from lumora.ai.request import GradingRequest


class ScriptedProvider(GradingProvider):
    """Returns plans from a list (or a function of the request), in order."""

    name = "scripted"

    def __init__(self, plans: Iterable[EditPlan | dict] | Callable[[GradingRequest], EditPlan]
                 = (), **_: object):
        self._fn = plans if callable(plans) else None
        self._plans = [] if callable(plans) else [
            p if isinstance(p, EditPlan) else EditPlan.model_validate(p) for p in plans]
        self.requests: list[GradingRequest] = []

    def propose(self, request: GradingRequest) -> EditPlan:
        self.requests.append(request)
        if self._fn is not None:
            return self._fn(request)
        if not self._plans:
            raise ProviderError("scripted: no more plans")
        return self._plans.pop(0)


class ScriptedVLM(VisionLanguageProvider):
    """A fake vision-language model that replays raw text replies (to test parsing/repair)."""

    name = "scripted-vlm"

    def __init__(self, replies: Iterable[str] = (), **_: object):
        self.replies = list(replies)
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, system: str, messages: list[dict]) -> str:
        self.calls.append((system, [dict(m) for m in messages]))
        if not self.replies:
            raise ProviderError("scripted-vlm: no more replies")
        return self.replies.pop(0)
