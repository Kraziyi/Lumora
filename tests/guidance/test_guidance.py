"""Guidance evaluation (#162): scenarios are valid, the scorer is right, and the token
baseline of 'model alone' versus the targets of the guide layer (#163, #165)."""

from __future__ import annotations

import json

import pytest

from tests.guidance.harness import Scenario, Trace, load_scenarios, mcp_startup_tokens, score

SCENARIOS = load_scenarios()
IDS = [s.id for s in SCENARIOS]


def test_scenarios_cover_every_area():
    ids = set(IDS)
    assert len(ids) == len(SCENARIOS), "duplicate scenario id"
    for area in ("nightscape", "milky-way", "meteor", "star-trails", "timelapse", "hdr",
                 "panorama", "seascape", "fog", "snow", "portrait-close-up",
                 "portrait-environmental", "bird-perched", "bird-in-flight"):
        assert any(area in i for i in ids), area


@pytest.mark.parametrize("sc", SCENARIOS, ids=IDS)
def test_scenario_names_only_registered_tools(sc: Scenario):
    from lumora.agent.tools import REGISTRY

    assert sc.must, "a scenario needs at least one must tool"
    assert len(sc.intent) == 2, "one English and one Chinese intent"
    assert sorted(sc.tools() - set(REGISTRY)) == []
    assert not set(sc.must) & set(sc.forbidden)


def test_unknown_scenario_key_is_an_error():
    with pytest.raises(ValueError, match="unknown keys"):
        Scenario.from_dict({"id": "x", "intent": ["a", "b"], "inputs": "single",
                            "must": ["prepare_edit"], "musts": []})


METEOR = next(s for s in SCENARIOS if s.id == "meteor-shower")


def test_perfect_trace_scores_full():
    trace = Trace(context=100, calls=[(t, 10) for t in (
        "stack_astro", "detect_meteors", "review_meteors", "prepare_meteor_composite",
        "composite_meteors", "prepare_edit", "submit_edit")])
    s = score(METEOR, trace)
    assert s.perfect
    assert s.must_coverage == 1.0 and s.should_coverage == 1.0
    assert s.tokens == 170


def test_bad_trace_reports_each_mistake():
    trace = Trace(calls=[("detect_meteors", 5), ("composite_meteors", 5),
                         ("stack_star_trails", 5), ("prepare_edit", 5),
                         ("stack_star_trails", 5)])
    s = score(METEOR, trace)
    assert not s.perfect
    assert s.missing == ("stack_astro", "review_meteors", "submit_edit")
    assert s.must_coverage == pytest.approx(0.5)
    assert ("review_meteors", "composite_meteors") in s.order_violations
    assert ("stack_astro", "composite_meteors") in s.order_violations
    assert ("detect_meteors", "review_meteors") not in s.order_violations  # B never called
    assert s.forbidden_calls == ("stack_star_trails",)
    assert s.should_coverage == 0.0


def test_recorded_trace_round_trip(tmp_path):
    p = tmp_path / "trace.json"
    p.write_text(json.dumps({"context": 7, "calls": [{"tool": "prepare_edit", "tokens": 3}]}))
    t = Trace.load(p)
    assert t.total == 10 and t.calls == [("prepare_edit", 3)]


# --- token baseline and targets ---------------------------------------------------------

pytest.importorskip("mcp")


def test_model_alone_baseline(monkeypatch):
    """Listing every tool schema (what MCP clients read before #163, and still with
    LUMORA_MCP_TOOLS=all) costs ~37k tokens. Pinned as an order of magnitude so the gain of
    the guide layer stays visible; not a regression guard."""
    assert baseline_tokens(monkeypatch) > 20_000


def baseline_tokens(monkeypatch) -> int:
    monkeypatch.setenv("LUMORA_MCP_TOOLS", "all")
    try:
        return mcp_startup_tokens()
    finally:
        monkeypatch.delenv("LUMORA_MCP_TOOLS")


def test_startup_tokens(monkeypatch):
    """#163: only the core tools are listed in full; the rest is a one-line index."""
    monkeypatch.delenv("LUMORA_MCP_TOOLS", raising=False)
    assert mcp_startup_tokens() <= 4_000


def guided_trace(sc: Scenario, intent: str) -> Trace:
    """Scripted 'guided' agent: reads the guide index, looks the intent up, loads the chosen
    fragments and calls their must and should tools in step order (#165 contract)."""
    from lumora.agent.mcp_server import call
    from tests.guidance.harness import tokens

    def run(args):
        text = call("guide", args)[0].text
        return json.loads(text), tokens(text)

    _, index_cost = run({})
    found, query_cost = run({"query": intent})
    chosen, body_cost = run({"ids": found["ids"][:2]})
    calls = [(t, 0) for step in chosen["steps"] if step.get("must") or step.get("should")
             for t in step["tools"]]
    return Trace(context=mcp_startup_tokens() + index_cost + query_cost + body_cost,
                 calls=calls)


@pytest.mark.xfail(strict=True, reason="#165: guide tool and fragment library")
@pytest.mark.parametrize("lang", [0, 1], ids=["en", "zh"])
def test_target_guided_agent(lang, monkeypatch):
    baseline = baseline_tokens(monkeypatch)
    for sc in SCENARIOS:
        s = score(sc, guided_trace(sc, sc.intent[lang]))
        assert s.perfect, (sc.id, s)
        assert s.tokens <= 0.3 * baseline, (sc.id, s.tokens, baseline)
