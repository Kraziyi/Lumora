"""Expose REGISTRY over the Model Context Protocol (`pip install lumora[agent]`).

Run: `lumora mcp` then point Claude Desktop / Claude Code at it.
"""

from __future__ import annotations

import json


def serve() -> None:  # pragma: no cover - needs mcp runtime
    from mcp.server.fastmcp import FastMCP, Image

    from lumora.agent.tools import REGISTRY

    app = FastMCP("lumora")
    for t in REGISTRY.values():
        def make(tool):
            def handler(**kwargs):
                result = tool(kwargs)
                images = result.get("images", []) if isinstance(result, dict) else []
                text = json.dumps(result, default=str)
                if not images:
                    return text
                # Let the agent see previews directly, not only their paths.
                return [text, *[Image(path=p) for p in images]]

            handler.__name__ = tool.name
            handler.__doc__ = tool.description
            return handler

        desc = t.description
        if t.decision:
            task = f" (AI task `{t.decision.task}`)" if t.decision.task else ""
            desc += f"\n\nAI decision point: {t.decision.what}{task}"
        app.add_tool(make(t), name=t.name, description=desc)
    app.run()
