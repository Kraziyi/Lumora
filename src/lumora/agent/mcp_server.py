"""Expose REGISTRY over the Model Context Protocol (`pip install lumora[agent]`).

Run: `lumora mcp` then point Claude Desktop / Claude Code at it.
"""

from __future__ import annotations

import json


def serve() -> None:  # pragma: no cover - needs mcp runtime
    from mcp.server.fastmcp import FastMCP

    from lumora.agent.tools import REGISTRY

    app = FastMCP("lumora")
    for t in REGISTRY.values():
        def make(tool):
            def handler(**kwargs):
                return json.dumps(tool(kwargs), default=str)

            handler.__name__ = tool.name
            handler.__doc__ = tool.description
            return handler

        app.add_tool(make(t), name=t.name, description=t.description)
    app.run()
