"""Evaluation harness for AI guidance (#162).

A scenario is a stated intent plus the tools a correct job needs. A trace is the list of tool
calls an agent made, with the tokens each one cost. `score` compares the two
deterministically, so a scripted agent in CI and a real model run (recorded trace) are judged
the same way.

Token counts follow tests/e2e/test_token_budget.py: text is chars / 3.5.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CHARS_PER_TOKEN = 3.5
SCENARIOS = Path(__file__).with_name("scenarios.toml")


def tokens(text: str) -> int:
    return round(len(text) / CHARS_PER_TOKEN)


@dataclass(frozen=True)
class Scenario:
    id: str
    intent: tuple[str, ...]
    inputs: str
    must: tuple[str, ...]
    should: tuple[str, ...] = ()
    order: tuple[tuple[str, str], ...] = ()
    forbidden: tuple[str, ...] = ()
    planned: tuple[str, ...] = ()
    guide: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Scenario:
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"scenario {d.get('id')!r}: unknown keys {sorted(unknown)}")
        return cls(id=d["id"], intent=tuple(d["intent"]), inputs=d["inputs"],
                   must=tuple(d["must"]), should=tuple(d.get("should", ())),
                   order=tuple((a, b) for a, b in d.get("order", ())),
                   forbidden=tuple(d.get("forbidden", ())),
                   planned=tuple(d.get("planned", ())), guide=d.get("guide", ""))

    def tools(self) -> set[str]:
        """Every tool name the scenario refers to."""
        return {*self.must, *self.should, *self.forbidden, *(t for p in self.order for t in p)}


def load_scenarios(path: Path = SCENARIOS) -> list[Scenario]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [Scenario.from_dict(d) for d in data["scenario"]]


@dataclass
class Trace:
    """Tool calls in order. `context` is what the agent read before its first call (tool
    list, guide index, prompts); `calls` are (tool, tokens of the result)."""

    context: int = 0
    calls: list[tuple[str, int]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.context + sum(t for _, t in self.calls)

    @classmethod
    def load(cls, path: Path) -> Trace:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d.get("context", 0), [(c["tool"], c.get("tokens", 0)) for c in d["calls"]])


@dataclass(frozen=True)
class Score:
    must_coverage: float
    should_coverage: float
    missing: tuple[str, ...]
    order_violations: tuple[tuple[str, str], ...]
    forbidden_calls: tuple[str, ...]
    tokens: int

    @property
    def perfect(self) -> bool:
        return (self.must_coverage == 1.0 and not self.order_violations
                and not self.forbidden_calls)


def score(scenario: Scenario, trace: Trace) -> Score:
    names = [n for n, _ in trace.calls]
    first = {}
    for i, n in enumerate(names):
        first.setdefault(n, i)
    missing = tuple(t for t in scenario.must if t not in first)
    must = 1.0 - len(missing) / len(scenario.must) if scenario.must else 1.0
    should = (sum(t in first for t in scenario.should) / len(scenario.should)
              if scenario.should else 1.0)
    # "A before B": a violation when B was called and A was not called before B's first call.
    order = tuple((a, b) for a, b in scenario.order
                  if b in first and not (a in first and first[a] < first[b]))
    forbidden = tuple(dict.fromkeys(n for n in names if n in scenario.forbidden))
    return Score(round(must, 3), round(should, 3), missing, order, forbidden, trace.total)


def mcp_startup_tokens() -> int:
    """What an MCP client reads before the first call: every listed tool's name, description
    and input schema (the 'model alone' baseline)."""
    from lumora.agent.mcp_server import tool_list

    return sum(tokens(t.name) + tokens(t.description or "") + tokens(json.dumps(t.inputSchema))
               for t in tool_list())
