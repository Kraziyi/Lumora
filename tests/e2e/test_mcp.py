"""J2: an MCP client (as Claude Code / Claude Desktop) talking to `lumora mcp` over stdio."""

from __future__ import annotations

import json

import anyio
import cv2
import numpy as np
import pytest

from tests.e2e.conftest import lumora_exe

pytestmark = pytest.mark.e2e
mcp = pytest.importorskip("mcp")


async def _session_calls(env, cwd, fn, timeout: float = 60):
    """Run fn(session) against `lumora mcp`; fail (with the server's stderr) instead of
    hanging if the server stops answering."""
    from datetime import timedelta

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=lumora_exe(), args=["mcp"], cwd=str(cwd),
                                    env={**env, "LUMORA_MCP_TRACE_AFTER": str(timeout / 2)})
    log = cwd / "mcp_server_stderr.txt"
    try:
        with open(log, "w", encoding="utf-8") as errlog, anyio.fail_after(timeout):
            async with stdio_client(params, errlog=errlog) as (r, w), ClientSession(
                    r, w, read_timeout_seconds=timedelta(seconds=timeout)) as s:
                await s.initialize()
                return await fn(s)
    except BaseException:
        print("---- lumora mcp stderr ----\n" + log.read_text(encoding="utf-8")[:20000])
        raise


def _text(res) -> dict:
    assert not res.isError, res.content[0].text
    return json.loads(res.content[0].text)


def test_j2_mcp_round_trip(cli, photo, tmp_path):
    from lumora.agent.disclosure import CORE
    from lumora.agent.tools import REGISTRY
    from tests.e2e.conftest import plan_answer

    out = tmp_path / "export.jpg"

    async def journey(s):
        tools = {t.name: t for t in (await s.list_tools()).tools}
        print("J2: listed tools")
        assert set(tools) == CORE  # lazy tool loading (#163): the rest is indexed
        index = tools["list_tools"].description
        assert all(f"{n}: " in index or f"-> {n}\n" in index for n in set(REGISTRY) - CORE)
        for name, t in tools.items():  # every tool advertises its real arguments
            want = set(REGISTRY[name].input_model.model_json_schema().get("properties", {}))
            # plus the MCP-level `images` policy (#72)
            assert set(t.inputSchema.get("properties", {})) == want | {"images"}, name

        # an unlisted tool is callable by name, and can be described on demand
        assert "warm-negative" in (await s.call_tool("list_film_stocks", {})).content[0].text
        grains = _text(await s.call_tool("list_film_grains", {}))
        assert grains["nph-400"]["basis"] == "measured" and grains["nph-400"]["source"]
        film = _text(await s.call_tool("guide", {"query": "雪地做成胶片感"}))
        assert {"look/film", "landscape/snow"} <= set(film["ids"])
        info = _text(await s.call_tool("list_tools", {"names": ["detect_meteors"]}))
        assert info[0]["input_schema"] == REGISTRY["detect_meteors"].input_schema()
        bad = await s.call_tool("detect_meteor", {})
        assert bad.isError and "detect_meteors" in bad.content[0].text
        bad = await s.call_tool("get_task_spec", {"task": "gradin"})
        assert bad.isError and "did you mean 'grading'" in bad.content[0].text
        print("J2: lazy tools")
        jobs = _text(await s.call_tool("guide", {"query": "去痘"}))["tasks"]
        assert "detect_blemishes" in jobs[0]["tools"]
        found = _text(await s.call_tool("guide", {"query": "人像特写，皮肤自然"}))
        steps = _text(await s.call_tool("guide", {"ids": found["ids"]}))["steps"]
        assert found["ids"][0] == "portrait/close-up"
        assert any("prepare_edit" in st["tools"] for st in steps)
        print("J2: guide")
        assert [p.name for p in (await s.list_prompts()).prompts] == ["lumora_start"]
        start = (await s.get_prompt("lumora_start")).messages[0].content.text
        assert "guide" in start
        res = await s.read_resource("lumora://guide/portrait/close-up")
        assert "人像特写" in res.contents[0].text
        print("J2: prompt and resources")

        prep = await s.call_tool("prepare_edit", {"input_path": str(photo)})
        req = _text(prep)["request"]
        print("J2: prepared")
        assert any(c.type == "image" for c in prep.content)  # the agent sees the preview
        sub = _text(await s.call_tool("submit_edit", {
            "request": req, "plan": plan_answer({
                "tone": {"contrast": 0.3},
                "film": {"grain": 0.75, "grain_film": "nph-400", "softness": 0.6}}),
            "decided_by": "claude-code"}))
        assert sub["head"] == "n1"
        assert "film" not in json.dumps(sub.get("warnings", []))
        print("J2: submitted")
        # portrait close-ups and blemishes say why they are empty on a photo without faces
        bl = _text(await s.call_tool("detect_blemishes", {"input_path": str(photo)}))
        assert bl["faces"] == 0 and bl["heal"] == [] and bl["notes"]
        pick = _text(await s.call_tool("prepare_blemishes", {"input_path": str(photo)}))
        assert pick["rejected"] and "no face" in pick["reason"]
        hs = _text(await s.call_tool("detect_stray_hairs", {"input_path": str(photo)}))
        assert hs["faces"] == 0 and hs["heal"] == [] and hs["notes"]
        cu = _text(await s.call_tool("edit_face_closeups", {"input_path": str(photo)}))
        assert cu["images"] == [] and cu["notes"]
        cu = _text(await s.call_tool("edit_face_closeups", {"input_path": str(photo),
                                                            "view": "masks"}))
        assert cu["images"] == [] and cu["notes"] and "legend" not in cu
        print("J2: portrait tools")
        scan = _text(await s.call_tool("cull_scan", {"folder": str(photo.parent)}))
        assert scan["photos"] >= 1
        sheet = await s.call_tool("prepare_cull_group", {"folder": str(photo.parent)})
        assert any(c.type == "image" for c in sheet.content)
        print("J2: culling")
        exp = _text(await s.call_tool("edit_render", {"input_path": str(photo),
                                                      "output_path": str(out)}))
        assert exp["output"] == str(out)
        print("J2: exported")
        # a script of the AI's own, as a step under the grade (its picture stays a path)
        out_ = await s.call_tool("prepare_script", {"input_path": str(photo)})
        step = _text(out_)
        picture = cv2.imread(step["picture"], cv2.IMREAD_UNCHANGED)
        assert picture.dtype == np.uint16 and sum(c.type == "image" for c in out_.content) == 1
        h, w = picture.shape[:2]
        picture[h // 4:h // 2, w // 4:w // 2] //= 2
        cv2.imwrite(step["save_beside"], picture)
        got = _text(await s.call_tool("submit_script", {
            "input_path": str(photo), "step": step["step"], "result_path": step["save_beside"],
            "note": "darker square"}))
        assert "new edge" in str(got["warnings"]) and got["checks"]["changed_pct"] > 5
        log = _text(await s.call_tool("edit_log", {"input_path": str(photo)}))
        assert log["nodes"][-1]["kind"] == "script" and log["head"] == got["node"]
        print("J2: own script, closing")

    anyio.run(_session_calls, cli.env, tmp_path, journey)
    assert out.is_file()
