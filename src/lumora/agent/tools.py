"""Tool registry: every Lumora capability as one JSON-in / JSON-out tool.

Tools take and return JSON-serialisable values only (paths, params, scores, stats), so the
same registry serves Python callers, the `lumora tool` CLI (Claude in a chat drives Lumora
through it) and MCP clients (`lumora mcp`).

Each tool states its category and, when the tool involves a judgement call, its AI decision
point: what has to be decided, which AI task (lumora.ai.task) answers it if there is one,
and the deterministic rule used when no model is involved. Tools themselves never call a
model; the brain lives outside (see docs/architecture.md and docs/tools.md).

This module is what callers import. The registry itself is in `registry`, helpers shared by
several tools in `tools_common`, and each `tools_*` module holds the tools of one kind of
work. A new module must be imported here, or its tools do not exist.
"""

from __future__ import annotations

from lumora.agent import (  # noqa: F401 - importing a module registers its tools
    tools_astro,
    tools_blend,
    tools_common,
    tools_cull,
    tools_edit,
    tools_export,
    tools_film,
    tools_filmstrip,
    tools_framing,
    tools_lens,
    tools_masks,
    tools_meta,
    tools_meteors,
    tools_multi,
    tools_night,
    tools_pipeline,
    tools_portrait,
    tools_render,
    tools_review,
    tools_scripted,
    tools_sky_join,
    tools_timelapse,
)
from lumora.agent.registry import (
    CATEGORIES,
    REGISTRY,
    Decision,
    Tool,
    catalog,
    run_tool,
    tool,
    unknown_fields,
    validate_args,
)

__all__ = ["CATEGORIES", "REGISTRY", "Decision", "Tool", "catalog", "run_tool", "tool",
           "unknown_fields", "validate_args"]
