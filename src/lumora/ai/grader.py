"""Orchestrates grading: baseline -> model plan -> validation -> EditParams, with fallback.

    grader = Grader(["claude", "openai-compat:qwen2.5vl@http://localhost:11434/v1"])
    session = GradingSession(img, grader, meta=frame.exif)
    session.auto()                         # model analyses the scene and proposes a base grade
    session.ask("cooler, Nordic winter")   # stylise on top of the current edit
    session.undo()
    render(img, session.params)

When no provider is configured, or every configured provider fails, the rule-based default
(`RuleBasedProvider`) is used, so grading always produces a result offline.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lumora.ai.plan import EditPlan, PlanError, apply_plan
from lumora.ai.providers import (
    ENV_VAR,
    GradingProvider,
    ProviderError,
    create_provider,
    parse_chain,
)
from lumora.ai.providers.rule import RuleBasedProvider
from lumora.ai.request import Mode, Turn, build_request
from lumora.core.params import EditParams


@dataclass
class Attempt:
    provider: str
    ok: bool
    error: str | None = None
    seconds: float = 0.0


@dataclass
class GradingResult:
    params: EditParams
    plan: EditPlan
    provider: str
    mode: Mode
    prompt: str | None = None
    warnings: list[str] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    refinements: list[EditPlan] = field(default_factory=list)

    @property
    def fell_back(self) -> bool:
        return self.provider == RuleBasedProvider.name and len(self.attempts) > 1

    def summary(self) -> dict[str, Any]:
        return {
            "provider": self.provider, "mode": self.mode, "prompt": self.prompt,
            "fell_back": self.fell_back, "scene": self.plan.scene.model_dump(),
            "intent": self.plan.intent, "rationale": self.plan.rationale,
            "confidence": self.plan.confidence, "warnings": self.warnings,
            "attempts": [a.__dict__ for a in self.attempts],
        }


class Grader:
    def __init__(self, providers: list[GradingProvider | str] | str | None = None, *,
                 allow_remote: bool = True, include_rule: bool = True):
        if providers is None:
            providers = parse_chain(os.environ.get(ENV_VAR))
        elif isinstance(providers, str):
            providers = parse_chain(providers)
        self.chain: list[GradingProvider | tuple[str, str]] = []
        for p in providers:
            if isinstance(p, GradingProvider):
                self.chain.append(p)
                continue
            try:
                self.chain.append(create_provider(p))
            except ProviderError as e:
                self.chain.append((p, str(e)))  # reported as a failed attempt
        if not allow_remote:
            self.chain = [p for p in self.chain
                          if not (isinstance(p, GradingProvider) and p.remote)]
        if include_rule and not any(isinstance(p, RuleBasedProvider) for p in self.chain):
            self.chain.append(RuleBasedProvider())

    def describe(self) -> list[str]:
        return [p.name if isinstance(p, GradingProvider) else f"{p[0]} (unavailable)"
                for p in self.chain]

    def run(self, request_factory, current: EditParams, available_masks: set[str],
            strength: float = 1.0) -> tuple[GradingProvider, EditPlan, EditParams, list[str],
                                            list[Attempt]]:
        attempts: list[Attempt] = []
        for p in self.chain:
            if not isinstance(p, GradingProvider):
                attempts.append(Attempt(p[0], False, p[1]))
                continue
            t0 = time.perf_counter()
            try:
                plan = p.propose(request_factory())
                params, warnings = apply_plan(current, plan, available_masks, strength)
            except (ProviderError, PlanError) as e:
                attempts.append(Attempt(p.name, False, str(e)[:500], time.perf_counter() - t0))
                continue
            attempts.append(Attempt(p.name, True, None, time.perf_counter() - t0))
            return p, plan, params, warnings, attempts
        raise ProviderError("no grading provider produced a plan: "
                            + "; ".join(f"{a.provider}: {a.error}" for a in attempts))


class GradingSession:
    """One image, its current edit and the conversation about it."""

    def __init__(self, img: np.ndarray, grader: Grader | None = None, *,
                 params: EditParams | None = None, masks: dict[str, np.ndarray] | None = None,
                 meta: dict[str, Any] | None = None, taste: str = "",
                 genre_hint: str | None = None):
        self.img = img
        self.grader = grader or Grader()
        self.masks = masks or {}
        self.meta = meta
        self.taste = taste
        self.genre_hint = genre_hint
        self.history: list[EditParams] = [params or EditParams()]
        self.turns: list[Turn] = []
        self.results: list[GradingResult] = []

    @property
    def params(self) -> EditParams:
        return self.history[-1]

    def _request(self, mode: Mode, current: EditParams, prompt: str | None = None,
                 previous_plan: dict | None = None):
        return lambda: build_request(
            self.img, current, mode, prompt, masks=self.masks, meta=self.meta,
            history=self.turns, taste=self.taste, genre_hint=self.genre_hint,
            previous_plan=previous_plan)

    def _grade(self, mode: Mode, current: EditParams, prompt: str | None, strength: float,
               rounds: int) -> GradingResult:
        names = set(self.masks)
        p, plan, params, warnings, attempts = self.grader.run(
            self._request(mode, current, prompt), current, names, strength)
        result = GradingResult(params, plan, p.name, mode, prompt, warnings, attempts)
        for _ in range(rounds):
            if isinstance(p, RuleBasedProvider):
                break
            try:
                fix = p.propose(self._request("refine", result.params, prompt,
                                              plan.model_dump())())
                result.params, w = apply_plan(result.params, fix, names)
            except (ProviderError, PlanError) as e:
                result.warnings.append(f"refine skipped: {str(e)[:200]}")
                break
            result.warnings += [f"refine: {x}" for x in w]
            result.refinements.append(fix)
            if not fix.adjustments and not fix.local and not fix.remove_local:
                break
        self.history.append(result.params)
        self.turns.append(Turn(prompt, plan.intent, plan.rationale))
        self.results.append(result)
        return result

    def auto(self, strength: float = 1.0, rounds: int = 0,
             auto_exposure: bool = True) -> GradingResult:
        """Let the model analyse the scene and propose a base grade over the current edit."""
        current = self.params
        if auto_exposure:
            from lumora.single.grading import auto_tone, merge_auto_tone

            current = merge_auto_tone(current, auto_tone(self.img))
        return self._grade("auto", current, None, strength, rounds)

    def ask(self, prompt: str, strength: float = 1.0, rounds: int = 0) -> GradingResult:
        """Change the current edit as the photographer asks (stylisation, corrections)."""
        return self._grade("prompt", self.params, prompt, strength, rounds)

    def undo(self) -> EditParams:
        if len(self.history) > 1:
            self.history.pop()
            self.turns.pop()
            self.results.pop()
        return self.params
