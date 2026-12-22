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

from lumora.ai.providers.base import (
    GradingProvider,
    ModelProvider,
    ProviderError,
    VisionLanguageProvider,
)

Factory = Callable[..., ModelProvider]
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


def create_provider(spec: str | ProviderSpec, **options: Any) -> ModelProvider:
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


def build_chain(specs: list[ModelProvider | str] | str | None = None,
                allow_remote: bool | None = True, config=None,
                folder: Any = None, task: str | None = None
                ) -> list[ModelProvider | tuple[str, str]]:
    """Providers from specs (default: the configured chain, see lumora.ai.config; for
    `task`, that task's own model or chain from `[ai.tasks.<task>]`).

    Options for each provider kind come from the configuration. allow_remote=False, or
    `allow_remote = false` in the configuration, drops providers that would send previews
    off this machine. Specs that cannot be created are kept as (spec, error) pairs so
    callers can report them as failed attempts.
    """
    from lumora.ai.config import load_config

    config = config or load_config(folder)
    if specs is None:
        specs = config.chain_for(task)
    elif isinstance(specs, str):
        specs = parse_chain(specs)
    chain: list[ModelProvider | tuple[str, str]] = []
    for s in specs:
        if isinstance(s, ModelProvider):
            chain.append(s)
            continue
        try:
            spec = ProviderSpec.parse(s)
            chain.append(create_provider(spec, **config.options_for(spec.kind)))
        except ProviderError as e:
            chain.append((s, str(e)))
        except TypeError as e:  # an option the provider does not take
            chain.append((s, f"bad option in the configuration: {e}"))
    if config.mode == "off":  # rules only: no model is asked, nothing leaves the machine
        return []
    if allow_remote is False or not config.allow_remote:
        chain = [p for p in chain if not (isinstance(p, ModelProvider) and p.remote)]
    return chain


def describe_chain(folder: Any = None) -> dict[str, Any]:
    """The effective chain without calling any model: what would be asked, in which order."""
    from lumora.ai.config import load_config, sources
    from lumora.ai.privacy import face_policy

    config = load_config(folder)
    rows = []
    for item in build_chain(None, True, config.model_copy(update={"allow_remote": True})):
        if isinstance(item, ModelProvider):
            row = {"provider": item.name, "ok": True, "remote": item.remote}
            if item.remote and not config.allow_remote:
                row.update(ok=False, error="skipped: allow_remote = false")
            rows.append(row)
        else:
            rows.append({"provider": item[0], "ok": False, "error": item[1]})
    rows.append({"provider": "rule", "ok": True, "remote": False, "note": "always last"})
    return {"sources": sources(folder), "allow_remote": config.allow_remote, "faces": face_policy(),
            "mode": config.mode, "chain": rows,
            "tasks": {t: config.chain_for(t) for t in sorted(config.tasks)}}


def default_chain() -> list[ModelProvider | tuple[str, str]]:
    return build_chain(None)


__all__ = [
    "ENV_VAR", "GradingProvider", "ModelProvider", "ProviderError", "ProviderSpec",
    "VisionLanguageProvider", "available_kinds", "build_chain", "create_provider",
    "default_chain", "describe_chain", "parse_chain", "register_provider",
]
