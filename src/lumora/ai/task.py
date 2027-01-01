"""Generic AI tasks: the one interface every module uses to ask a model for a decision.

Grading is one task; reviewing meteor candidates, judging culls, planning a Milky Way
workflow or grading timelapse keyframes are others. Each task defines:

- what the model sees (`message`: text + images) and the instructions (`system`),
- the shape of the answer (`output`, a pydantic model) and extra checks (`check`),
- a deterministic rule-based `fallback`, so the pipeline works with no model at all.

Any `VisionLanguageProvider` can run any task (it only needs `complete`). Specialised
providers (a trained classifier, a parameter regressor) declare the tasks they support.
`run_task` tries the configured providers in order and falls back to the rules.
"""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from lumora.core.names import unknown

if TYPE_CHECKING:
    from lumora.ai.providers.base import ModelProvider

R = TypeVar("R")
Out = TypeVar("Out", bound=BaseModel)

RULE = "rule"


class TaskError(ValueError):
    """A model answer cannot be used for this task (the model may be asked to repair it)."""


def extract_json(text: str) -> Any:
    """Pull one JSON value out of a model reply (bare, fenced, or embedded in prose)."""
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*([\[{].*[\]}])\s*```", s, re.S)
    if fence:
        s = fence.group(1)
    elif not s.startswith(("{", "[")):
        start, end = s.find("{"), s.rfind("}")
        if start < 0 or end <= start:
            raise TaskError("the reply contains no JSON object")
        s = s[start:end + 1]
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise TaskError(f"invalid JSON: {e}") from e


CONFIDENCE_THRESHOLD = 0.6


class AITask(ABC, Generic[R, Out]):
    name: str = "task"  # the word of its tool: prepare_<name>
    old_names: tuple[str, ...] = ()  # still understood in saved requests and config files
    output: type[Out]

    @abstractmethod
    def system(self) -> str:
        """Instructions, including the JSON shape of the answer."""

    @abstractmethod
    def message(self, req: R) -> tuple[str, list[bytes]]:
        """The user message: text and JPEG images."""

    def check(self, req: R, out: Out) -> None:
        """Raise TaskError if `out` is well-formed but unusable for `req`."""

    @abstractmethod
    def fallback(self, req: R) -> Out:
        """Deterministic rule-based answer, used when no model is available."""

    def confidence(self, req: R, out: Out) -> float | None:
        """How sure the rule answer `out` is for `req`, 0..1 (None: not measured).

        Below CONFIDENCE_THRESHOLD the step still runs on the rule answer, but the result
        says so, so an AI looks at that step (issue #74)."""
        return None

    def dump(self, req: R) -> tuple[dict[str, Any], list[bytes]]:
        """Serialise a request (JSON data + images) so an external agent can answer it later."""
        raise NotImplementedError(f"task '{self.name}' cannot be prepared for external agents")

    def load(self, data: dict[str, Any], images: list[bytes]) -> R:
        """Inverse of `dump`."""
        raise NotImplementedError(f"task '{self.name}' cannot be prepared for external agents")

    def schema(self) -> dict[str, Any]:
        return self.output.model_json_schema()

    def parse(self, req: R, text: str) -> Out:
        try:
            out = self.output.model_validate(extract_json(text))
        except ValidationError as e:
            raise TaskError(str(e)) from e
        self.check(req, out)
        return out


_TASKS: dict[str, AITask] = {}


def register_task(task: AITask) -> AITask:
    _TASKS[task.name] = task
    return task


def get_task(name: str) -> AITask:
    _load_builtin()
    for t in _TASKS.values():
        if name in t.old_names:
            return t
    if name not in _TASKS:
        raise unknown("AI task", name, _TASKS, "list_ai_tasks lists them")
    return _TASKS[name]


def old_task_names(name: str) -> tuple[str, ...]:
    return get_task(name).old_names


def list_tasks() -> list[str]:
    _load_builtin()
    return sorted(_TASKS)


def _load_builtin() -> None:
    import lumora.ai.answer  # noqa: F401
    import lumora.ai.astro  # noqa: F401
    import lumora.ai.background  # noqa: F401
    import lumora.ai.blemishes  # noqa: F401
    import lumora.ai.caption  # noqa: F401
    import lumora.ai.cull  # noqa: F401
    import lumora.ai.emission  # noqa: F401
    import lumora.ai.film_areas  # noqa: F401
    import lumora.ai.film_look  # noqa: F401
    import lumora.ai.focus  # noqa: F401
    import lumora.ai.frame_blend  # noqa: F401
    import lumora.ai.framing  # noqa: F401
    import lumora.ai.fringing  # noqa: F401
    import lumora.ai.grading  # noqa: F401
    import lumora.ai.hdr  # noqa: F401
    import lumora.ai.meteor  # noqa: F401
    import lumora.ai.meteor_composite  # noqa: F401
    import lumora.ai.milky_way  # noqa: F401
    import lumora.ai.night_sets  # noqa: F401
    import lumora.ai.panorama  # noqa: F401
    import lumora.ai.review  # noqa: F401
    import lumora.ai.sky_join  # noqa: F401
    import lumora.ai.star_trails  # noqa: F401
    import lumora.ai.timelapse  # noqa: F401


@dataclass
class Attempt:
    provider: str
    ok: bool
    error: str | None = None
    seconds: float = 0.0


@dataclass
class TaskResult(Generic[Out]):
    output: Out
    provider: str
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def fell_back(self) -> bool:
        return self.provider == RULE and len(self.attempts) > 1


def run_task(task: AITask[R, Out], req: R,
             providers: list[ModelProvider | tuple[str, str]] | None = None,
             use_fallback: bool = True) -> TaskResult[Out]:
    """Ask each provider that supports `task` in turn; fall back to the task's rules."""
    from lumora.ai.providers import ProviderError, default_chain
    from lumora.ai.providers.base import ModelProvider

    chain = default_chain() if providers is None else providers
    attempts: list[Attempt] = []
    for p in chain:
        if not isinstance(p, ModelProvider):
            attempts.append(Attempt(p[0], False, p[1]))
            continue
        if not p.supports(task):
            continue
        t0 = time.perf_counter()
        try:
            out = p.run(task, req)
        except (ProviderError, TaskError) as e:
            attempts.append(Attempt(p.name, False, str(e)[:500], time.perf_counter() - t0))
            continue
        attempts.append(Attempt(p.name, True, None, time.perf_counter() - t0))
        return TaskResult(out, p.name, attempts)
    if not use_fallback:
        raise ProviderError(f"no provider completed task '{task.name}': "
                            + "; ".join(f"{a.provider}: {a.error}" for a in attempts))
    attempts.append(Attempt(RULE, True))
    return TaskResult(task.fallback(req), RULE, attempts)
