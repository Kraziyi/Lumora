"""Tools about the tools: task specs, the tool index and the guide."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import REGISTRY, tool
from lumora.agent.tools_common import NoInput


class TaskSpecInput(BaseModel):
    task: str = Field(description="The `task` of a prepare_* result; its spec_id works too")


@tool("get_task_spec", "Instructions and answer schema of an AI task, with their spec_id. "
      "prepare_* tools return only the spec_id: read the spec once per task per "
      "conversation and again only when the id changes.", TaskSpecInput, category="meta")
def get_task_spec(inp: TaskSpecInput) -> dict[str, Any]:
    """Instructions, answer schema and `spec_id` of an AI task (read once per conversation,
    refresh when the id changes). All `prepare_*` tools support `include_spec: true` for the
    original full schema, as does `lumora ai prepare --full`. Request folders retain both
    compact `schema.json` and `schema.full.json`."""
    from lumora.ai import external

    return external.task_spec(inp.task.partition("@")[0])


@tool("list_ai_tasks", "AI decisions: every one Lumora can delegate to a model.", NoInput,
      category="meta")
def list_ai_tasks(inp: NoInput) -> list[str]:
    """Decisions that can be handed to an AI."""
    from lumora.ai.task import list_tasks

    return list_tasks()


class ListToolsInput(BaseModel):
    names: list[str] | None = None
    category: str | None = None


@tool("list_tools", "Look up Lumora's tools. With `names` (or `category`): their full input "
      "schema, category and AI decision point (what must be decided, by which AI task, and "
      "the rule fallback). With no arguments: a short index of every tool (name, category, "
      "one-line summary). Any tool can be called by name without looking it up first.",
      ListToolsInput, category="meta")
def list_tools_tool(inp: ListToolsInput) -> list[dict[str, Any]]:
    """Short index of every tool; full schema, category and decision point for `names` or a
    `category`."""
    from lumora.agent.disclosure import describe, index

    if inp.names is None and inp.category is None:
        return index(exclude=frozenset())
    return describe(inp.names, inp.category)


class GuideInput(BaseModel):
    ids: list[str] | None = None
    query: str | None = None
    folder: str | None = None  # photo folder: its .lumora/playbooks overrides built-ins


@tool("guide", "How to process a kind of shot with Lumora, from the person's stated intent. "
      "No arguments: index of guide fragments (id, title). `query` (the person's words, any "
      "language): suggested fragment ids, `tasks` for jobs (acne, crop). "
      "`ids`: the merged steps in order (which tools, must "
      "/ should / optional), grading hints and pitfalls. Advice only: you decide.",
      GuideInput, category="meta")
def guide_tool(inp: GuideInput) -> dict[str, Any]:
    """How to process a kind of shot: fragment index, `query` (the person's words) → suggested
    ids, `ids` → ordered steps with tools, grading hints, pitfalls (see below)"""
    from lumora import playbooks

    frags, problems = playbooks.load(inp.folder)
    if inp.ids:
        out = playbooks.compose(frags, inp.ids, available=set(REGISTRY))
        out["next"] = "follow the steps; pass these ids to prepare_edit as guide"
    elif inp.query:
        out = playbooks.lookup(frags, inp.query)
    else:
        out = {"index": playbooks.index(frags),
               "next": "pick ids for the person's intent (or pass query), then guide {ids}"}
    if problems:
        out["problems"] = problems
    return out
