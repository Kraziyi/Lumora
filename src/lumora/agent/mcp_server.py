"""Expose REGISTRY over the Model Context Protocol (`pip install lumora[agent]`).

Run: `lumora mcp` then point Claude Desktop / Claude Code at it, e.g.
`claude mcp add lumora -- lumora mcp`.

Uses the low-level MCP server so each tool advertises exactly its Pydantic input schema
(`Tool.input_model`) and arguments reach the tool unchanged. Journey J2 in
tests/e2e/test_mcp.py checks this through a real MCP client.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import sys
from pathlib import Path
from typing import Any


def tool_list() -> list[Any]:
    """The MCP tool descriptions: name, description (with the AI decision point) and the
    JSON schema of the tool's input model."""
    import mcp.types as types

    from lumora.agent.tools import REGISTRY

    out = []
    for t in REGISTRY.values():
        desc = t.description
        if t.decision:
            task = f" (AI task `{t.decision.task}`)" if t.decision.task else ""
            desc += f"\n\nAI decision point: {t.decision.what}{task}"
        out.append(types.Tool(name=t.name, description=desc,
                              inputSchema=t.input_model.model_json_schema()))
    return out


def call(name: str, arguments: dict[str, Any] | None) -> list[Any]:
    """Run one tool; return its JSON result as text plus its preview images inline, so the
    agent sees them without opening files. Errors propagate and become MCP error results."""
    import mcp.types as types

    from lumora.agent.tools import REGISTRY

    if name not in REGISTRY:
        raise ValueError(f"unknown tool {name!r}")
    try:
        result = REGISTRY[name](arguments or {})
    except Exception as e:  # noqa: BLE001 - the agent needs the kind of error, not only str(e)
        raise RuntimeError(f"{type(e).__name__}: {e}") from e
    content: list[Any] = [types.TextContent(type="text",
                                            text=json.dumps(result, default=str))]
    images = result.get("images", []) if isinstance(result, dict) else []
    for p in images:
        path = Path(p)
        if path.is_file():
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            content.append(types.ImageContent(
                type="image", data=base64.b64encode(path.read_bytes()).decode("ascii"),
                mimeType=mime))
    return content


def build_server() -> Any:
    from mcp.server.lowlevel import Server

    server = Server("lumora")

    @server.list_tools()
    async def _list_tools():
        return tool_list()

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict[str, Any]):
        # Run in the event loop like FastMCP does: with anyio worker threads the server
        # did not exit when the client closed stdin on Windows (J2 hung in CI).
        return call(name, arguments)

    return server


def _preload() -> None:
    """Import the heavy modules before the stdio loop starts. On Windows, numpy's first
    import inside a tool call hung while the server's stdin reader thread was blocked on
    the pipe (J2 in CI); importing up front avoids that."""
    import importlib

    for name in ("numpy", "cv2", "tifffile", "lumora.ai", "lumora.ai.session",
                 "lumora.ai.edit", "lumora.core.raw", "lumora.single.pipeline",
                 "rawpy", "exifread"):
        try:
            importlib.import_module(name)
        except ImportError:  # optional extras
            pass


def serve() -> None:
    import os

    import anyio
    from mcp.server.stdio import stdio_server

    _preload()
    server = build_server()
    trace_after = os.environ.get("LUMORA_MCP_TRACE_AFTER")
    if trace_after:  # debugging a stuck server: dump every thread's stack to stderr
        import faulthandler

        faulthandler.dump_traceback_later(float(trace_after), repeat=True, file=sys.stderr)

    async def main() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
    print("lumora mcp: client closed the connection, exiting", file=sys.stderr, flush=True)
