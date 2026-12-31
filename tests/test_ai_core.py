"""Model-driven grading core: plans, validation, providers, fallback. No network."""

from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from lumora.ai import EditPlan, Grader, GradingSession, PlanError, apply_plan, build_request
from lumora.ai.plan import horizon_mask, parse_plan
from lumora.ai.prompts import parameter_guide, system_prompt, user_text
from lumora.ai.providers import ProviderError, ProviderSpec, create_provider, parse_chain
from lumora.ai.providers.base import GradingProvider
from lumora.ai.providers.claude import ClaudeProvider
from lumora.ai.providers.openai_compat import OpenAICompatibleProvider
from lumora.ai.providers.rule import RuleBasedProvider
from lumora.ai.providers.scripted import ScriptedProvider, ScriptedVLM
from lumora.core.params import EditParams, LocalAdjustment, ToneParams
from lumora.masks.render import rasterize
from lumora.masks.spec import LinearGradientMask, MaskSpec
from tests.synthetic import gradient_sky_scene

IMG = gradient_sky_scene()


def plan(**kw) -> EditPlan:
    return EditPlan.model_validate(kw)


# ---- apply_plan -----------------------------------------------------------------------

def test_plan_changes_only_listed_fields():
    cur = EditParams(tone=ToneParams(exposure_ev=0.5, shadows=0.2))
    new, warnings = apply_plan(cur, plan(adjustments={"tone": {"contrast": 0.3}}))
    assert new.tone.contrast == 0.3
    assert new.tone.exposure_ev == 0.5 and new.tone.shadows == 0.2
    assert warnings == []


def test_out_of_range_values_are_clamped_with_a_warning():
    new, warnings = apply_plan(EditParams(), plan(adjustments={
        "tone": {"exposure_ev": 9.0}, "white_balance": {"temperature_k": 900}}))
    assert new.tone.exposure_ev == 5.0
    assert new.white_balance.temperature_k == 2000
    assert len(warnings) == 2 and "clamped" in warnings[0]


def test_forbidden_and_unknown_fields_are_dropped():
    new, warnings = apply_plan(EditParams(), plan(adjustments={
        "lens": {"distortion": 0.5}, "geometry": {"rotate_deg": 10},
        "film": {"lut": "/etc/passwd", "stock": "night-blue"}, "tone": {"sparkle": 1}}))
    assert new.lens == EditParams().lens and new.geometry == EditParams().geometry
    assert new.film.lut is None and new.film.stock == "night-blue"
    assert len(warnings) == 4
    new, warnings = apply_plan(EditParams(), plan(adjustments={"film": {"stock": "kodak"}}))
    assert new.film.stock is None and "unknown film look" in warnings[0]


def test_invalid_values_raise_plan_error():
    with pytest.raises(PlanError):
        apply_plan(EditParams(), plan(adjustments={"curve": {"master": "s-curve"}}))


def test_strength_scales_global_and_local_changes():
    cur = EditParams(tone=ToneParams(exposure_ev=1.0))
    p = plan(adjustments={"tone": {"exposure_ev": 2.0, "contrast": 0.4}},
             scene={"horizon_y": 0.5},
             local=[{"target": "sky", "adjustments": {"tone": {"exposure_ev": -1}}}])
    none, _ = apply_plan(cur, p, strength=0.0)
    assert none.tone == cur.tone and none.local[0].amount == 0
    half, _ = apply_plan(cur, p, strength=0.5)
    assert half.tone.exposure_ev == pytest.approx(1.5)
    assert half.tone.contrast == pytest.approx(0.2)
    assert half.local[0].amount == pytest.approx(0.5)


def test_local_target_uses_available_mask_by_name():
    new, warnings = apply_plan(EditParams(), plan(local=[
        {"target": "Sky", "adjustments": {"tone": {"exposure_ev": -0.5}}}]), {"sky"})
    assert new.local[0].mask == "sky" and new.local[0].tone.exposure_ev == -0.5
    assert warnings == []


def test_sky_and_foreground_fall_back_to_horizon_gradient():
    p = plan(scene={"horizon_y": 0.5}, local=[
        {"target": "sky", "adjustments": {"tone": {"exposure_ev": -0.5}}},
        {"target": "foreground", "adjustments": {"tone": {"shadows": 0.4}}}])
    new, warnings = apply_plan(EditParams(), p)
    sky, fg = new.local
    assert not sky.invert and fg.invert
    m = rasterize(sky.mask, IMG)
    assert m[:30].mean() > 0.95 and m[-30:].mean() < 0.05
    assert len(warnings) == 2


def test_unresolvable_target_is_dropped():
    new, warnings = apply_plan(EditParams(), plan(local=[{"target": "water"}]))
    assert new.local == [] and "dropped" in warnings[0]


def test_local_edits_only_accept_local_sections():
    new, warnings = apply_plan(EditParams(), plan(local=[{
        "mask": MaskSpec.of(LinearGradientMask()).model_dump(),
        "adjustments": {"hsl": {"red": {"hue": 1}}, "color": {"saturation": -0.3},
                        "curve": {"master": [[0, 0], [0.5, 0.6], [1, 1]]},
                        "geometry": {"rotate_deg": 3}}}]))
    loc = new.local[0]
    assert loc.color.saturation == -0.3 and loc.hsl.red.hue == 1
    assert loc.curve.master[1] == (0.5, 0.6)
    assert any("geometry" in w for w in warnings)  # detail is local since #132
    assert not any("hsl" in w or "curve" in w for w in warnings)


def test_remove_local_by_index():
    cur = EditParams(local=[LocalAdjustment(mask="sky"), LocalAdjustment(mask="ground")])
    new, warnings = apply_plan(cur, plan(remove_local=[0, 7]))
    assert [la.mask for la in new.local] == ["ground"]
    assert "#7" in warnings[0]


def test_local_edit_needs_exactly_one_mask_source():
    with pytest.raises(ValueError):
        plan(local=[{"adjustments": {}}])


def test_horizon_mask_is_monotone():
    m = rasterize(horizon_mask(0.3), IMG)[:, 0]
    assert np.all(np.diff(m) <= 1e-6)


# ---- parsing ----------------------------------------------------------------------------

def test_parse_plan_accepts_fenced_or_embedded_json():
    body = json.dumps({"intent": "cool", "adjustments": {"color": {"temperature_shift": -0.2}}})
    assert parse_plan(f"```json\n{body}\n```").intent == "cool"
    assert parse_plan(f"Here you go: {body} Enjoy.").intent == "cool"


@pytest.mark.parametrize("text", ["no json here", "{not json}", '{"confidence": 3}'])
def test_parse_plan_rejects_bad_replies(text):
    with pytest.raises(PlanError):
        parse_plan(text)


# ---- vision-language provider base ------------------------------------------------------

def _req(**kw):
    return build_request(IMG, EditParams(), **kw)


def test_vlm_repairs_once_after_a_bad_reply():
    good = json.dumps({"intent": "ok", "adjustments": {"tone": {"contrast": 0.2}}})
    vlm = ScriptedVLM(["sorry, here is my idea", good])
    p = vlm.propose(_req())
    assert p.intent == "ok"
    second = vlm.calls[1][1]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert "could not be used" in second[-1]["text"]
    assert vlm.calls[0][1][0]["images"][0][:2] == b"\xff\xd8"  # JPEG preview attached


def test_vlm_gives_up_after_repair_round():
    vlm = ScriptedVLM(["nope", '{"adjustments": {"curve": {"master": 1}}}'])
    with pytest.raises(ProviderError):
        vlm.propose(_req())


# ---- request & prompts ------------------------------------------------------------------

def test_request_preview_is_small_jpeg_without_metadata():
    big = cv2.resize(IMG, (3000, 2000), interpolation=cv2.INTER_LINEAR)
    req = build_request(big, EditParams(), meta={"camera": "X", "iso": 100, "gps": "secret"})
    arr = cv2.imdecode(np.frombuffer(req.preview_jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert max(arr.shape[:2]) == 1024
    assert b"Exif" not in req.preview_jpeg[:200]
    assert req.exif == {"camera": "X", "iso": 100, "as_shot_temperature_k": 5500.0,
                        "as_shot_tint": 0.0, "as_shot_white_assumed": True}  # no GPS
    assert set(req.stats) >= {"luma_percentiles", "mean_lab", "histogram_16"}


def test_preview_reflects_current_params():
    dark = _req().stats["luma_percentiles"]["p50"]
    bright = build_request(IMG, EditParams(tone=ToneParams(exposure_ev=1.5)))
    assert bright.stats["luma_percentiles"]["p50"] > dark + 0.1


def test_parameter_guide_lists_editable_fields_only():
    g = parameter_guide()
    for path in ("tone.exposure_ev", "white_balance.temperature_k", "hsl.<band>.hue",
                 "grading.shadows.hue_deg", "film.stock", "presence.dehaze"):
        assert path in g
    for path in ("lens.", "geometry.", "film.lut", "base."):
        assert path not in g
    assert "{guide}" not in system_prompt()


def test_user_text_carries_prompt_history_and_state():
    from lumora.ai.request import Turn

    req = build_request(IMG, EditParams(tone=ToneParams(contrast=0.3)), "prompt", "更冷一点",
                        history=[Turn(None, "neutral base")], taste="likes deep blues")
    t = user_text(req)
    assert "更冷一点" in t and "neutral base" in t and "likes deep blues" in t
    assert '"contrast": 0.3' in t


# ---- registry ---------------------------------------------------------------------------

def test_provider_spec_parsing_keeps_ollama_tags():
    s = ProviderSpec.parse("openai-compat:qwen2.5vl:7b@http://localhost:11434/v1")
    assert (s.kind, s.model, s.base_url) == ("openai-compat", "qwen2.5vl:7b",
                                             "http://localhost:11434/v1")
    assert parse_chain(" claude , rule,") == ["claude", "rule"]


def test_create_provider_errors_are_clear():
    with pytest.raises(ProviderError, match="unknown provider"):
        create_provider("nope")
    with pytest.raises(ProviderError, match="base URL"):
        create_provider("openai-compat:llava")
    assert create_provider("claude").name == "claude:claude-opus-5-5"
    assert not create_provider("openai-compat:m@http://localhost:1234/v1").remote


# ---- fallback chain ---------------------------------------------------------------------

class Broken(GradingProvider):
    name = "broken"
    remote = True

    def propose(self, request):
        raise ProviderError("network down")


def test_grader_falls_back_to_rule_when_models_fail():
    g = Grader([Broken(), "nope"])
    s = GradingSession(IMG, g)
    r = s.auto()
    assert r.provider == "rule" and r.fell_back
    assert [a.ok for a in r.attempts] == [False, False, True]
    assert "network down" in r.attempts[0].error


def test_grader_without_configuration_uses_rule(monkeypatch):
    monkeypatch.delenv("LUMORA_GRADER", raising=False)
    assert Grader().describe() == ["rule"]
    monkeypatch.setenv("LUMORA_GRADER", "claude,openai:gpt-5")
    assert Grader().describe() == ["claude:claude-opus-5-5", "openai:gpt-5", "rule"]
    assert Grader(allow_remote=False).describe() == ["rule"]


def test_invalid_plan_from_a_provider_falls_through():
    bad = ScriptedProvider([{"adjustments": {"curve": {"master": 1}}}])
    r = GradingSession(IMG, Grader([bad])).auto()
    assert r.provider == "rule" and not r.attempts[0].ok


# ---- session ----------------------------------------------------------------------------

def test_auto_starts_from_per_image_auto_exposure():
    from lumora.single.grading import auto_tone

    sp = ScriptedProvider([{"intent": "x"}])
    s = GradingSession(IMG * 0.1, Grader([sp]))
    r = s.auto()
    assert r.provider == "scripted"
    ev = auto_tone(IMG * 0.1).tone.exposure_ev
    assert sp.requests[0].current.tone.exposure_ev == pytest.approx(ev)
    assert r.params.tone.exposure_ev == pytest.approx(ev)


def test_prompt_mode_builds_on_current_edit_and_undo():
    sp = ScriptedProvider([
        {"intent": "base", "adjustments": {"tone": {"contrast": 0.2}}},
        {"intent": "cooler", "adjustments": {"color": {"temperature_shift": -0.3}}}])
    s = GradingSession(IMG, Grader([sp]))
    s.auto(auto_exposure=False)
    r = s.ask("cooler please")
    assert r.params.tone.contrast == 0.2 and r.params.color.temperature_shift == -0.3
    req = sp.requests[1]
    assert req.mode == "prompt" and req.prompt == "cooler please"
    assert req.current.tone.contrast == 0.2 and req.history[0].intent == "base"
    assert s.undo().color.temperature_shift == 0 and s.params.tone.contrast == 0.2


def test_refine_rounds_apply_corrections_and_stop_when_done():
    sp = ScriptedProvider([
        {"intent": "punchy", "adjustments": {"presence": {"dehaze": 0.8}}},
        {"intent": "punchy", "adjustments": {"presence": {"dehaze": 0.4}}},
        {"intent": "punchy"}])
    r = GradingSession(IMG, Grader([sp])).auto(rounds=5, auto_exposure=False)
    assert r.params.presence.dehaze == 0.4
    assert len(r.refinements) == 2
    assert sp.requests[1].mode == "refine"
    assert sp.requests[1].previous_plan["intent"] == "punchy"


# ---- rule provider ----------------------------------------------------------------------

@pytest.mark.parametrize("light", [(1.3, 1.0, 0.6), (0.7, 0.95, 1.4), (0.9, 1.1, 0.9)])
def test_rule_keeps_the_colour_of_the_light(light):
    """A sunset, a blue dusk or a green forest is not a wrong white balance."""
    img = np.clip(IMG * np.array(light, np.float32), 0, None).astype(np.float32)
    current = EditParams()
    current.color.temperature_shift = 0.1  # what someone set before stays
    new, _ = apply_plan(current, RuleBasedProvider().propose(build_request(img, current)))
    assert (new.color.temperature_shift, new.color.tint_shift) == (0.1, 0.0)
    assert new.color.vibrance > 0


def test_rule_provider_is_deterministic_and_handles_prompts():
    req = _req()
    a, b = RuleBasedProvider().propose(req), RuleBasedProvider().propose(req)
    assert a == b
    p = RuleBasedProvider().propose(_req(mode="prompt", prompt="warmer and more contrast"))
    assert p.adjustments["color"]["temperature_shift"] > 0
    assert p.adjustments["tone"]["contrast"] > 0


# ---- real adapters with fake clients ------------------------------------------------------

def test_claude_adapter_request_shape():
    sent = {}

    def create(**kw):
        sent.update(kw)
        return SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text='{"intent": "c"}')])

    fake = SimpleNamespace(messages=SimpleNamespace(create=create),
                           beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    p = ClaudeProvider(client=fake).propose(_req())
    assert p.intent == "c"
    assert sent["model"] == "claude-opus-5-5" and sent["fallbacks"] == "default"
    block = sent["messages"][0]["content"][0]
    assert block["type"] == "image" and block["source"]["media_type"] == "image/jpeg"
    assert "lumora.edit_plan/1" in sent["system"]


def test_claude_adapter_refusal_is_a_provider_error():
    def create(**kw):
        return SimpleNamespace(stop_reason="refusal", content=[])

    fake = SimpleNamespace(messages=SimpleNamespace(create=create))
    with pytest.raises(ProviderError, match="declined"):
        ClaudeProvider(model="claude-haiku-5-5", client=fake).propose(_req())


def test_openai_compatible_adapter_request_shape():
    sent = {}

    def create(**kw):
        sent.update(kw)
        msg = SimpleNamespace(content='{"intent": "o"}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    prov = OpenAICompatibleProvider(model="qwen2.5vl", base_url="http://localhost:11434/v1",
                                    client=fake)
    assert prov.propose(_req()).intent == "o"
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["messages"][0]["role"] == "system"
    img = sent["messages"][1]["content"][0]
    assert img["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_openai_adapter_requires_its_key(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAICompatibleProvider(model="gpt-5").propose(_req())


# ---- generic tasks ------------------------------------------------------------------------

def _cand(i, **kw):
    from lumora.multi.meteor_filters import MeteorCandidate

    base = dict(id=f"c{i}", length_px=120, frames_present=1, straightness=0.99,
                crop_jpeg=b"\xff\xd8fake")
    base.update(kw)
    return MeteorCandidate(**base)


def test_task_registry_lists_builtin_tasks():
    from lumora.ai import list_tasks

    assert {"grading", "meteor_review"} <= set(list_tasks())


def test_meteor_rules_without_a_model():
    from lumora.ai.meteor import MeteorReviewRequest, review_meteors

    strobe = [0.1] * 30
    for i in range(2, 30, 5):
        strobe[i] = 0.9
    req = MeteorReviewRequest(candidates=[
        _cand(0, radiant_offset_deg=5), _cand(1, frames_present=4), _cand(2, frames_present=2),
        _cand(3, straightness=0.5), _cand(4, brightness_profile=strobe)])
    review, results = review_meteors(req, providers=[])
    labels = [v.label for v in review.verdicts]
    assert labels == ["meteor", "plane", "satellite", "noise", "plane"]
    assert review.verdicts[0].shower_member is True
    assert review.keep() == ["c0"] and results[0].provider == "rule"


def test_any_vlm_runs_any_task_with_repair():
    from lumora.ai import run_task
    from lumora.ai.meteor import METEOR_REVIEW, MeteorReviewRequest

    req = MeteorReviewRequest(candidates=[_cand(0), _cand(1)], shower="geminids")
    incomplete = json.dumps({"verdicts": [{"id": "c0", "label": "meteor"}]})
    full = json.dumps({"verdicts": [{"id": "c0", "label": "meteor", "confidence": 0.9},
                                    {"id": "c1", "label": "plane", "confidence": 0.8}]})
    vlm = ScriptedVLM([incomplete, full])
    r = run_task(METEOR_REVIEW, req, [vlm])
    assert r.provider == "scripted-vlm" and [v.label for v in r.output.verdicts] == [
        "meteor", "plane"]
    system, msgs = vlm.calls[0]
    assert "meteor" in system and len(msgs[0]["images"]) == 2 and "geminids" in msgs[0]["text"]
    assert "missing ['c1']" in vlm.calls[1][1][-1]["text"]


def test_grading_only_providers_are_skipped_for_other_tasks():
    from lumora.ai import run_task
    from lumora.ai.meteor import METEOR_REVIEW, MeteorReviewRequest

    sp = ScriptedProvider([{"intent": "x"}])
    r = run_task(METEOR_REVIEW, MeteorReviewRequest(candidates=[_cand(0)]), [sp])
    assert r.provider == "rule" and sp.requests == []


def test_meteor_batches_large_candidate_lists():
    from lumora.ai.meteor import MAX_PER_REQUEST, MeteorReviewRequest, review_meteors

    n = MAX_PER_REQUEST + 3
    review, results = review_meteors(
        MeteorReviewRequest(candidates=[_cand(i) for i in range(n)]), providers=[])
    assert len(review.verdicts) == n and len(results) == 2


def test_deltas_are_added_to_the_current_values():
    # a fresh photo carries automatic exposure; "a bit darker" must not throw it away
    cur = EditParams(tone=ToneParams(exposure_ev=1.7, shadows=0.4))
    plan = EditPlan(deltas={"tone": {"exposure_ev": -0.4, "shadows": 0.1},
                            "hsl": {"blue": {"saturation": 0.2}}})
    p, w = apply_plan(cur, plan)
    assert p.tone.exposure_ev == pytest.approx(1.3)
    assert p.tone.shadows == pytest.approx(0.5)
    assert p.hsl.blue.saturation == pytest.approx(0.2)
    assert w == []


def test_deltas_are_clamped_and_lose_to_absolute_values():
    cur = EditParams(tone=ToneParams(exposure_ev=4.8, contrast=0.2))
    plan = EditPlan(adjustments={"tone": {"contrast": 0.5}},
                    deltas={"tone": {"exposure_ev": 1.0, "contrast": 0.1},
                            "white_balance": {"temperature_k": 300}, "lens": {"distortion": 1}})
    p, w = apply_plan(cur, plan)
    assert p.tone.exposure_ev == 5.0 and p.tone.contrast == 0.5
    assert any("clamped" in x for x in w)
    assert any("absolute value wins" in x for x in w)
    assert any("temperature_shift" in x for x in w)
    assert any("adjustments.lens" in x for x in w)


def test_user_text_lists_local_adjustments_with_index_and_geometry():
    la = LocalAdjustment(mask=MaskSpec(components=[{"shape": LinearGradientMask(
        x0=0.5, y0=0.0, x1=0.5, y1=0.45)}]), tone={"exposure_ev": -0.3})
    req = build_request(np.full((32, 48, 3), 0.3, np.float32), EditParams(local=[la]), "prompt",
                        "darker sky")
    text = user_text(req)
    assert '"index": 0' in text and '"y1": 0.45' in text and '"exposure_ev": -0.3' in text


def test_as_shot_white_reaches_the_model():
    req = build_request(IMG, EditParams(), meta={"raw": True, "as_shot_temperature_k": 4312.7,
                                                 "as_shot_tint": 3.14})
    assert req.exif == {"raw": True, "as_shot_temperature_k": 4313.0, "as_shot_tint": 3.1}
    from lumora.ai.prompts import system_prompt, user_text

    assert '"as_shot_temperature_k": 4313.0' in user_text(req)
    assert "start from the as-shot value" in system_prompt()
    assert '"op": "intersect"' in system_prompt()


def test_stages_carry_deltas_and_locks_prune_them():
    from lumora.ai.plan import apply_stages, drop_locked

    cur = EditParams(tone=ToneParams(exposure_ev=0.5))
    plan = EditPlan(deltas={"tone": {"exposure_ev": -0.2}},
                    stages=[{"name": "look", "deltas": {"tone": {"contrast": 0.1}}}])
    states = apply_stages(cur, plan)
    assert [n for n, _, _ in states] == ["", "look"]
    assert states[0][1].tone.exposure_ev == pytest.approx(0.3)
    assert states[1][1].tone.contrast == pytest.approx(0.1)
    kept = drop_locked(plan, ["tone.exposure_ev"])
    assert kept.deltas == {"tone": {}} and kept.stages[0].deltas == {"tone": {"contrast": 0.1}}
