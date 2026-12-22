"""Lazy tool loading (#163): what an MCP client reads before its first call.

Listing every tool with its full input schema cost ~37k tokens (58 tools on 4eeb6ed), paid
before the agent saw a photo. The MCP server now lists only the CORE tools with schemas;
`list_tools` carries a one-line index of every other tool in its description and returns
full schemas for the names or category the agent asks for. Every tool stays callable by
name whether or not it was listed (arguments are still validated by the tool's model).

Set LUMORA_MCP_TOOLS=all to list every tool in full (clients that cannot look tools up).
"""

from __future__ import annotations

import os
import re
from typing import Any

# The editing loop plus discovery: enough to grade and export a photo without a lookup.
CORE = frozenset({
    "guide", "list_tools",
    "prepare_edit", "submit_edit", "edit_log", "edit_checkout", "edit_tweak", "undo_edit",
    "edit_render",
})

SUMMARY_WORDS = 9

# Opens several descriptions: advice on using the result, not what the tool does.
_LOOK = "Inspect the image only for nonempty checks or final review. "


def list_all() -> bool:
    return os.environ.get("LUMORA_MCP_TOOLS", "").strip().lower() == "all"


def summary(description: str) -> str:
    """The first sentence of a description, cut to SUMMARY_WORDS words."""
    first = re.split(r"(?<=[.;:])\s|\n", description.strip(), maxsplit=1)[0].rstrip(".;:")
    words = first.split()
    return " ".join(words[:SUMMARY_WORDS]) + (" …" if len(words) > SUMMARY_WORDS else "")


def _index_summary(tool: Any, following: str | None) -> str:
    """What the index says about a tool. A `prepare_*` tool only gathers what the AI needs for
    the tool registered after it, so naming that tool says more than its first words would."""
    if tool.name.startswith("prepare_") and following:
        return f"-> {following}"
    return summary(tool.description.removeprefix(_LOOK))


def index(exclude: frozenset[str] = CORE) -> list[dict[str, str]]:
    """One entry per tool not listed in full: name, category and a short summary."""
    from lumora.agent.tools import REGISTRY

    tools = list(REGISTRY.values())
    after = [t.name for t in tools[1:]] + [None]
    return [{"name": t.name, "category": t.category, "summary": _index_summary(t, then)}
            for t, then in zip(tools, after, strict=True) if t.name not in exclude]


def _answer(name: str) -> str | None:
    return name.replace("prepare_", "submit_", 1) if name.startswith("prepare_") else None


def index_text(exclude: frozenset[str] = CORE) -> str:
    """The index as compact text, grouped by category, for a tool description. A `prepare_x`
    line names the tool that takes the answer; `submit_x` has no line of its own."""
    from lumora.agent.tools import CATEGORIES

    rows = index(exclude)
    names = {r["name"] for r in rows}
    # `submit_x` only answers `prepare_x`: one line for the pair
    rows = [{**r, "summary": f"-> {_answer(r['name'])}"}
            if _answer(r["name"]) in names else r for r in rows
            if not (r["name"].startswith("submit_")
                    and r["name"].replace("submit_", "prepare_", 1) in names)]
    lines = ["prepare_x -> y: x shows you what an AI decision needs; give the answer to y."]
    for cat in CATEGORIES:
        group = [r for r in rows if r["category"] == cat]
        if group:
            lines.append(f"[{cat}]")
            lines += [f"{r['name']}: {r['summary']}" for r in group]
    return "\n".join(lines)


def closest(name: str) -> str | None:
    import difflib

    from lumora.agent.tools import REGISTRY

    found = difflib.get_close_matches(name, list(REGISTRY), n=1, cutoff=0.6)
    return found[0] if found else None


def describe(names: list[str] | None = None, category: str | None = None) -> list[dict[str, Any]]:
    """Full info (schema, category, AI decision point) for the named tools or a category."""
    from lumora.agent.tools import REGISTRY, catalog

    if names is None:
        return catalog(category)
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        hints = [f"{n!r}" + (f" (did you mean {c!r}?)" if (c := closest(n)) else "")
                 for n in unknown]
        raise ValueError(f"unknown tool {', '.join(hints)}")
    return [REGISTRY[n].info() for n in names if category in (None, REGISTRY[n].category)]
