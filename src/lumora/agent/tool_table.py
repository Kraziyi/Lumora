"""The table of all tools in docs/tools.md, written from the registry:

    python -m lumora.agent.tool_table        # rewrites the table

What a tool does is said once, beside its code: the description is what an AI reads before it
calls the tool, the docstring of the tool function (when there is more to know) what a person
or a coding agent reads here. Categories and decision points come from the registration.
"""

from __future__ import annotations

import sys
from pathlib import Path

from lumora.agent.registry import CATEGORIES, REGISTRY, Tool

START = "<!-- tools: written by python -m lumora.agent.tool_table, do not edit -->"
END = "<!-- /tools -->"


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _decision(t: Tool) -> str:
    if t.decision is None:
        return "—"
    d = t.decision
    return _cell(d.what.rstrip(".") + (f" / `{d.task}`" if d.task else "")
                 + (f", fallback: {d.fallback}" if d.fallback else ""))


def table() -> str:
    import lumora.agent.tools  # noqa: F401 - registers every tool

    rows = ["| Category | Tool | What it does | AI decision point (task, fallback) |",
            "| --- | --- | --- | --- |"]
    for category in CATEGORIES:
        rows += [f"| {category} | `{t.name}` | {_cell(t.fn.__doc__ or t.description)} "
                 f"| {_decision(t)} |" for t in REGISTRY.values() if t.category == category]
    return "\n".join(rows)


def update(text: str) -> str:
    """`text` of docs/tools.md with today's table."""
    before, rest = text.split(START)
    return f"{before}{START}\n\n{table()}\n\n{END}{rest.split(END)[1]}"


def main(path: str = "docs/tools.md") -> None:
    p = Path(path)
    p.write_text(update(p.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
