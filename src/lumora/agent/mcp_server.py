"""Expose REGISTRY over the Model Context Protocol (`pip install lumora[agent]`).

Run: `lumora mcp` then point Claude Desktop / Claude Code at it, e.g.
`claude mcp add lumora -- lumora mcp`.

Uses the low-level MCP server so each tool advertises exactly its Pydantic input schema
(`Tool.input_model`) and arguments reach the tool unchanged. Journey J2 in
tests/e2e/test_mcp.py checks this through a real MCP client.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def tool_list() -> list[Any]:
    """The MCP tool descriptions: name, description (with the AI decision point) and the
    JSON schema of the tool's input model. Only the core tools are listed in full; the
    description of `list_tools` indexes the rest (lazy tool loading, #163)."""
    from lumora.agent import disclosure
    from lumora.agent.tools import REGISTRY

    if disclosure.list_all():
        return [_mcp_tool(t) for t in REGISTRY.values()]
    out = [_mcp_tool(t) for t in REGISTRY.values() if t.name in disclosure.CORE]
    for i, t in enumerate(out):
        if t.name == "list_tools":
            out[i] = t.model_copy(update={"description": t.description + (
                "\n\nOther tools (call any by name; pass `names` here for their schemas):\n"
                + disclosure.index_text())})
    return out


def _mcp_tool(t: Any) -> Any:
    import mcp.types as types

    from lumora.ai.external import compact_schema

    desc = t.description
    if t.decision:
        task = f" (AI task `{t.decision.task}`)" if t.decision.task else ""
        desc += f"\n\nAI decision point: {t.decision.what}{task}"
    schema = compact_schema(t.input_model.model_json_schema(), "")  # without generated titles
    schema.setdefault("properties", {})["images"] = IMAGES_SCHEMA
    return types.Tool(name=t.name, description=desc, inputSchema=schema)


# Image budget (#72). Every inline image stays in the agent's context for the rest of the
# conversation, so one MCP server process (one conversation) inlines each image once.
IMAGES_SCHEMA = {
    "enum": ["auto", "none", "all"], "default": "auto",
    "description": "Inline previews: auto = only images not shown before in this "
                   "conversation (navigation tools: none); none; all = every image again. "
                   "Skipped images stay listed by path in `unchanged_images`."}
NAVIGATION_TOOLS = frozenset({"edit_checkout", "edit_select", "edit_undo"})
_shown: set[str] = set()


def forget_shown_images() -> None:
    """Start a new conversation: every image is new again."""
    _shown.clear()


def _inline(name: str, paths: list[Path], policy: str) -> tuple[list[Path], list[Path]]:
    """Split image files into (inline now, skipped) by the `images` policy."""
    if policy == "none" or (policy == "auto" and name in NAVIGATION_TOOLS):
        return [], paths
    send, skip = [], []
    for p in paths:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if policy == "auto" and digest in _shown:
            skip.append(p)
        else:
            _shown.add(digest)
            send.append(p)
    return send, skip


def call(name: str, arguments: dict[str, Any] | None) -> list[Any]:
    """Run one tool; return its JSON result as text plus its preview images inline, so the
    agent sees them without opening files. Errors propagate and become MCP error results."""
    import mcp.types as types

    from lumora.agent.tools import REGISTRY
    from lumora.ai.privacy import PrivacyError, outgoing

    if name not in REGISTRY:
        from lumora.agent.disclosure import closest

        hint = closest(name)
        raise ValueError(f"unknown tool {name!r}" + (f"; did you mean {hint!r}?" if hint else ""))
    args = dict(arguments or {})
    # some tools once took their photos as `images`: a list is theirs, a word is the policy
    policy = "auto" if isinstance(args.get("images"), list) else args.pop("images", "auto")
    if policy not in ("auto", "none", "all"):
        raise ValueError(f"images must be auto, none or all, not {policy!r}")
    try:
        result = REGISTRY[name](args)
    except Exception as e:  # noqa: BLE001 - the agent needs the kind of error, not only str(e)
        raise RuntimeError(f"{type(e).__name__}: {e}") from e
    files = [Path(p) for p in (result.get("images", []) if isinstance(result, dict) else [])]
    send, skip = _inline(REGISTRY.current(name), [p for p in files if p.is_file()], policy)
    data, refused = [], None
    for path in send:
        try:
            data += outgoing([path.read_bytes()])
        except PrivacyError as e:
            refused = str(e)
    if refused:
        result = {**result, "images_withheld": refused}
    if skip:
        result = {**result, "unchanged_images": [str(p) for p in skip]}
    content: list[Any] = [types.TextContent(type="text",
                                            text=json.dumps(result, default=str,
                                                            separators=(",", ":")))]
    for raw in data:
        content.append(types.ImageContent(
            type="image", data=base64.b64encode(raw).decode("ascii"),
            mimeType="image/png" if raw[:4] == b"\x89PNG" else "image/jpeg"))
    return content


PROMPT_START = "lumora_start"
RESOURCE_PREFIX = "lumora://guide/"


def prompt_list() -> list[Any]:
    import mcp.types as types

    return [types.Prompt(name=PROMPT_START, description="How to start any Lumora job: "
                         "intent -> guide -> tools -> checks (#167).")]


def prompt_text(name: str) -> str:
    from lumora.playbooks import START

    if name != PROMPT_START:
        raise ValueError(f"unknown prompt {name!r}")
    return START


def resource_list() -> list[Any]:
    """Every guide fragment as a readable Markdown resource."""
    import mcp.types as types

    from lumora import playbooks

    frags, _ = playbooks.load()
    return [types.Resource(uri=RESOURCE_PREFIX + f.id, name=f.id, mimeType="text/markdown",
                           description=f.title + (f" / {f.zh}" if f.zh else ""))
            for f in sorted(frags.values(), key=lambda f: f.id)]


def resource_text(uri: str) -> str:
    from lumora import playbooks
    from lumora.agent.tools import REGISTRY

    if not uri.startswith(RESOURCE_PREFIX):
        raise ValueError(f"unknown resource {uri!r}")
    fid = uri[len(RESOURCE_PREFIX):]
    frags, _ = playbooks.load()
    if fid not in frags:
        raise ValueError(f"unknown guide fragment {fid!r}")
    return playbooks.to_markdown(frags[fid], playbooks.compose(frags, [fid], set(REGISTRY)))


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

    @server.list_prompts()
    async def _list_prompts():
        return prompt_list()

    @server.get_prompt()
    async def _get_prompt(name: str, arguments: dict[str, str] | None):
        import mcp.types as types

        return types.GetPromptResult(description="Start a Lumora job", messages=[
            types.PromptMessage(role="user", content=types.TextContent(
                type="text", text=prompt_text(name)))])

    @server.list_resources()
    async def _list_resources():
        return resource_list()

    @server.read_resource()
    async def _read_resource(uri):
        return resource_text(str(uri))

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
