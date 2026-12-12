"""J2: an MCP client (as Claude Code / Claude Desktop) talking to `lumora mcp` over stdio."""

from __future__ import annotations

import json

import anyio
import pytest

from tests.e2e.conftest import lumora_exe

pytestmark = pytest.mark.e2e
mcp = pytest.importorskip("mcp")


async def _session_calls(env, cwd, fn):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=lumora_exe(), args=["mcp"], env=env, cwd=str(cwd))
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        return await fn(s)


def _text(res) -> dict:
    assert not res.isError, res.content[0].text
    return json.loads(res.content[0].text)


@pytest.mark.xfail(strict=True, reason="tool arguments are exposed as one `kwargs` string")
def test_j2_mcp_round_trip(cli, photo, tmp_path):
    from lumora.agent.tools import REGISTRY
    from tests.e2e.conftest import plan_answer

    out = tmp_path / "export.jpg"

    async def journey(s):
        tools = {t.name: t for t in (await s.list_tools()).tools}
        assert set(tools) == set(REGISTRY)
        for name, t in tools.items():  # every tool advertises its real arguments
            want = set(REGISTRY[name].input_model.model_json_schema().get("properties", {}))
            assert set(t.inputSchema.get("properties", {})) == want, name

        prep = await s.call_tool("prepare_edit", {"input_path": str(photo)})
        req = _text(prep)["request"]
        assert any(c.type == "image" for c in prep.content)  # the agent sees the preview
        sub = _text(await s.call_tool("submit_edit", {
            "request": req, "plan": plan_answer({"tone": {"contrast": 0.3}}),
            "decided_by": "claude-code"}))
        assert sub["head"] == "n1"
        exp = _text(await s.call_tool("export_edit", {"input_path": str(photo),
                                                      "output_path": str(out)}))
        assert exp["output_path"] == str(out)

    anyio.run(_session_calls, cli.env, tmp_path, journey)
    assert out.is_file()
