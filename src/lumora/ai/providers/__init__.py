"""Grading provider registry.

A provider is chosen with a spec string `kind[:model][@base_url]`:

    rule                                         rule-based default (always available)
    claude                                       Claude, default model
    claude:claude-opus-5-5                       Claude, explicit model
    openai:gpt-5                                 OpenAI
    openai-compat:qwen2.5vl@http://localhost:11434/v1   any OpenAI-compatible server

Several specs separated by commas form a fallback chain; `rule` is always appended last.
Third-party packages can register providers through the `lumora.grading_providers` entry
point group (value: a callable taking `model=`, `base_url=` and options as keyword args).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any

from lumora.ai.providers.base import GradingProvider, ProviderError, VisionLanguageProvider

Factory = Callable[..., GradingProvider]
_REGISTRY: dict[str, Factory] = {}
ENV_VAR = "LUMORA_GRADER"


def register_provider(kind: str, factory: Factory) -> None:
    _REGISTRY[kind] = factory


def _claude(**kw):
    from lumora.ai.providers.claude import ClaudeProvider

    return ClaudeProvider(**kw)


def _openai(**kw):
    from lumora.ai.providers.openai_compat import OpenAICompatibleProvider

    return OpenAICompatibleProvider(kind="openai", **kw)


def _openai_compat(**kw):
    from lumora.ai.providers.openai_compat import OpenAICompatibleProvider

    if not kw.get("base_url"):
        raise ProviderError("openai-compat: a base URL is required, e.g. "
                            "openai-compat:<model>@http://localhost:11434/v1")
    return OpenAICompatibleProvider(kind="openai-compat", **kw)


def _rule(**kw):
    from lumora.ai.providers.rule import RuleBasedProvider

    return RuleBasedProvider()


register_provider("rule", _rule)
register_provider("claude", _claude)
register_provider("openai", _openai)
register_provider("openai-compat", _openai_compat)


def _load_entry_points() -> None:
    for ep in entry_points(group="lumora.grading_providers"):
        if ep.name not in _REGISTRY:
            register_provider(ep.name, ep.load())


def available_kinds() -> list[str]:
    _load_entry_points()
    return sorted(_REGISTRY)


@dataclass
class ProviderSpec:
    kind: str
    model: str | None = None
    base_url: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, text: str) -> ProviderSpec:
        text = text.strip()
        base_url = None
        if "@" in text:
            text, base_url = text.split("@", 1)
        kind, _, model = text.partition(":")
        return cls(kind=kind.strip(), model=model.strip() or None, base_url=base_url or None)


def create_provider(spec: str | ProviderSpec, **options: Any) -> GradingProvider:
    if isinstance(spec, str):
        spec = ProviderSpec.parse(spec)
    factory = _REGISTRY.get(spec.kind)
    if factory is None:
        _load_entry_points()
        factory = _REGISTRY.get(spec.kind)
    if factory is None:
        raise ProviderError(f"unknown provider '{spec.kind}'; available: "
                            + ", ".join(available_kinds()))
    kw: dict[str, Any] = {**spec.options, **options}
    if spec.model:
        kw["model"] = spec.model
    if spec.base_url:
        kw["base_url"] = spec.base_url
    return factory(**kw)


def parse_chain(text: str | None) -> list[str]:
    """'claude, openai-compat:x@url' -> ['claude', 'openai-compat:x@url']."""
    return [s.strip() for s in (text or "").split(",") if s.strip()]


__all__ = ["GradingProvider", "VisionLanguageProvider", "ProviderError", "ProviderSpec",
           "register_provider", "create_provider", "available_kinds", "parse_chain", "ENV_VAR"]
