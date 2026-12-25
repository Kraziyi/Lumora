"""Damage measurements and the final check of an edit (#32)."""

import cv2
import numpy as np
import pytest

from lumora.ai.artifacts import artifact_metrics
from lumora.ai.checks import THRESHOLDS, run_checks
from lumora.ai.session import EditSession
from lumora.core.io import to_display, write_linear_tiff
from lumora.core.params import (
    ColorParams,
    DetailParams,
    EditParams,
    LocalAdjustment,
    PresenceParams,
    ToneParams,
)
from lumora.single.render import render

H, W = 480, 720


def ridge(noise=0.004):
    """Dark hills with some texture under a smooth sky."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sky = 0.25 + 0.3 * yy / H
    img = np.stack([0.75 * sky, 0.9 * sky, 1.15 * sky], -1)
    line = 280 + 40 * np.sin(xx / 70)
    texture = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3)
    land = 0.035 + 0.05 * np.clip(texture, -0.3, 0.5)
    t = np.clip(yy - line, 0, 1)[..., None]
    img = img * (1 - t) + np.stack([land, 1.1 * land, 0.8 * land], -1) * t
    img = img * (1 + noise * rng.normal(0, 1, (H, W, 1)))
    return np.clip(img, 0.001, None).astype(np.float32), (yy < line).astype(np.float32)


def measured(params, masks=None, img=None):
    img = ridge()[0] if img is None else img
    return artifact_metrics(to_display(img), to_display(render(img, params, masks=masks)))


@pytest.mark.parametrize("params", [
    EditParams(), EditParams(tone=ToneParams(exposure_ev=0.7, contrast=0.4)),
    EditParams(tone=ToneParams(highlights=-0.6, shadows=0.6)),
    EditParams(presence=PresenceParams(clarity=0.3), color=ColorParams(saturation=0.3)),
    EditParams(presence=PresenceParams(texture=1.0))])  # edge-aware: no rims even at full
def test_ordinary_edits_are_not_damage(params):
    assert run_checks(measured(params)) == []


@pytest.mark.parametrize("params", [
    EditParams(presence=PresenceParams(clarity=0.9, dehaze=1.0)),
    EditParams(presence=PresenceParams(clarity=1.0, dehaze=0.9))])
def test_pushed_detail_shows_as_rims(params):
    assert measured(params)["halo"] > THRESHOLDS["halo"][0]


def test_a_good_sky_mask_is_clean_and_one_that_misses_the_skyline_is_not():
    img, sky = ridge()
    p = EditParams(local=[LocalAdjustment(mask="sky", tone=ToneParams(exposure_ev=-0.9))])
    assert measured(p, {"sky": sky})["halo"] < THRESHOLDS["halo"][0]
    late = np.roll(sky, -9, axis=0)  # the sky just above the hills stays bright
    assert measured(p, {"sky": late})["halo"] > THRESHOLDS["halo"][0]


def test_grain_from_sharpening_is_counted():
    m = measured(EditParams(detail=DetailParams(sharpen_amount=1.5, sharpen_radius=2.5)),
                 img=ridge(noise=0.012)[0])
    assert m["noise_gain"] > THRESHOLDS["noise_gain"][0]


def test_steps_in_a_smooth_sky_are_counted():
    img, _ = ridge(noise=0)
    before = to_display(img)
    after = np.where(np.arange(H)[:, None, None] < 230, np.round(before * 40) / 40, before)
    m = artifact_metrics(before, after.astype(np.float32))
    assert m["banding_pct"] > THRESHOLDS["banding_pct"][0]
    assert artifact_metrics(before, before)["banding_pct"] == 0


def test_cast_reports_where_neutrals_went():
    img = np.full((H, W, 3), 0.3, np.float32)
    warm = render(img, EditParams(color=ColorParams(temperature_shift=0.5)))
    a, b = artifact_metrics(to_display(img), to_display(warm))["cast"]
    assert b > 3 and abs(a) < b


# ---- the decision --------------------------------------------------------------------------

@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "hills.tif"
    write_linear_tiff(ridge()[0], path)
    return path


def session(path):
    from lumora.ai.session import EditSession

    return EditSession.open(path)


def test_every_edit_reports_damage(photo):
    s = session(photo)
    s.tweak({"presence.clarity": 1.0, "presence.dehaze": 0.9})
    got = s.measure()
    assert got["metrics"]["artifacts"]["halo"] > 5
    assert any("rims" in c for c in got["checks"])


def test_rule_repairs_damage_and_reports_the_result(photo):
    from lumora.agent.tools import run_tool

    s = session(photo)
    s.tweak({"presence.clarity": 1.0, "presence.dehaze": 0.9}, lock=False)
    bad = s.node().id
    res = run_tool("auto_review", {"input_path": str(photo)})
    assert res["verdict"] == "fix" and res["decided_by"] == "rule"
    assert any(i["kind"] == "halo" for i in res["issues"])
    s = session(photo)
    assert s.current().presence.dehaze < 0.6 and s.node().parent == bad
    assert res["metrics"]["artifacts"]["halo"] < s.measure(bad)["metrics"]["artifacts"]["halo"]
    assert s.node(bad).extra["review"]["verdict"] == "fix"


def test_rule_leaves_taste_and_locked_fields_alone(photo):
    from lumora.agent.tools import run_tool

    s = session(photo)
    s.tweak({"tone.contrast": -0.8})  # flat on purpose
    res = run_tool("auto_review", {"input_path": str(photo)})
    assert res["verdict"] == "good" and any(i["kind"] == "flat" for i in res["issues"])
    assert session(photo).current().tone.contrast == -0.8
    s = session(photo)
    s.tweak({"presence.texture": 1.0})  # by hand: locked
    run_tool("auto_review", {"input_path": str(photo)})
    assert session(photo).current().presence.texture == 1.0


def test_an_ai_reviews_and_repairs(photo):
    from lumora.agent.tools import run_tool

    s = session(photo)
    s.tweak({"color.saturation": -0.7}, lock=False)
    before = s.state.head
    req = run_tool("prepare_review", {"input_path": str(photo)})
    refused = run_tool("submit_review", {"request": req["request"], "plan": {
        "verdict": "worse_than_start", "issues": [{"kind": "grey"}]}})
    assert refused["rejected"] and "plan" in refused["reason"]
    res = run_tool("submit_review", {"request": req["request"], "plan": {
        "verdict": "worse_than_start", "message": "The sky went grey.",
        "issues": [{"kind": "grey", "detail": "sky lost its blue", "at": [0.5, 0.2]}],
        "plan": {"intent": "bring the blue back", "deltas": {"color": {"saturation": 0.6}}}}})
    s = session(photo)
    assert s.current().color.saturation == pytest.approx(-0.1, abs=0.01)
    assert res["head"] == s.state.head != before and "metrics" in res


def test_good_adds_no_state(photo):
    from lumora.agent.tools import run_tool

    s = session(photo)
    s.tweak({"tone.exposure_ev": 0.1})
    head = s.state.head
    req = run_tool("prepare_review", {"input_path": str(photo)})
    res = run_tool("submit_review", {"request": req["request"], "plan": {"verdict": "good"}})
    assert res["verdict"] == "good" and session(photo).state.head == head


def test_the_sun_gets_a_close_look_but_glints_do_not():
    from lumora.ai.review import _light_source

    img = np.full((400, 600, 3), 0.4, np.float32)
    img[300:, ::9] = 1.0  # glints on the sea
    assert _light_source(img) is None
    img[80:110, 200:230] = 1.0
    x, y = _light_source(img)
    assert abs(x - 215 / 600) < 0.03 and abs(y - 95 / 400) < 0.04


def _kinds(before, after):
    from lumora.ai.review import _places

    return {why: at for at, why in _places(before, after)}


def test_grainier_smooth_areas_and_drained_shade_get_a_close_look():
    img, _ = ridge(noise=0)
    start = to_display(img)
    assert _kinds(start, start) == {}
    rng = np.random.default_rng(0)
    grainy = start.copy()  # mottled sky at the right
    grainy[60:200, 500:680] += cv2.GaussianBlur(
        rng.normal(0, 0.25, (140, 180)).astype(np.float32), (0, 0), 2)[..., None]
    x, y = _kinds(start, grainy.clip(0, 1))["noise"]
    assert 0.65 < x < 0.98 and 0.08 < y < 0.45
    drained = start.copy()  # the blue at the upper left goes grey, as bright as before
    area = drained[20:180, 40:260]
    area[:] = area.mean(axis=2, keepdims=True)
    x, y = _kinds(start, drained)["colour"]
    assert x < 0.4 and y < 0.42


def test_coloured_blacks_get_a_close_look():
    img, sky = ridge()
    img[sky == 0] *= 0.08
    start = to_display(img)
    purple = start.copy()
    purple[400:, 100:400] = (0.09, 0.03, 0.1)
    x, y = _kinds(start, purple)["shade"]
    assert 0.1 < x < 0.6 and y > 0.75


def test_a_darker_picture_is_no_colour_damage():
    img, _ = ridge()
    p = EditParams(tone=ToneParams(exposure_ev=-0.8))
    assert "colour" not in _kinds(to_display(img), to_display(render(img, p)))


def test_close_looks_show_before_and_after(photo):
    from lumora.ai.review import CLOSE_SHOWN, build_review_request

    s = EditSession.open(photo)
    n = s.tweak({"presence.texture": 1.0, "presence.clarity": 0.9})
    req = build_review_request(s, n.id)
    assert req.close_looks and len(req.close_why) == len(req.close_looks)
    pair = cv2.imdecode(np.frombuffer(req.thumbnails[2], np.uint8), 1)
    assert pair.shape[0] == CLOSE_SHOWN and pair.shape[1] > 2 * CLOSE_SHOWN


def test_the_check_is_asked_for_until_it_is_good(photo):
    """Every change is looked at again, a repair too (owner rule, 2026-12-22)."""
    from lumora.ai.edit import prepare_edit, submit_edit
    from lumora.ai.review import prepare_review, submit_review

    def asked(res):
        return any("prepare_review" in t for t in res.get("next", []))

    plan = {"adjustments": {"tone": {"contrast": 0.2}}}
    assert asked(submit_edit(prepare_edit(photo), plan))
    fixed = submit_review(prepare_review(photo), {
        "verdict": "fix", "issues": [{"kind": "flat"}],
        "plan": {"deltas": {"tone": {"contrast": 0.1}}}})
    assert asked(fixed)
    assert not asked(submit_review(prepare_review(photo), {"verdict": "good"}))
    assert asked(submit_edit(prepare_edit(photo, "warmer"), {
        "adjustments": {"color": {"temperature_shift": 0.1}}}))


def test_after_an_edit_the_next_steps_are_named(photo):
    from lumora.ai.edit import prepare_edit, submit_edit

    done = submit_edit(prepare_edit(photo), {"adjustments": {"tone": {"contrast": 0.2}}})
    assert [n.split(":")[0].split()[0] for n in done["next"]] == ["prepare_framing",
                                                                 "prepare_review"]


def test_faces_are_looked_at_with_healed_spots_marked(photo, monkeypatch):
    from lumora.ai.review import build_review_request

    s = EditSession.open(photo)
    s._ensure_root()
    plain = build_review_request(s)
    assert plain.face_looks == 0
    asked = []

    def closeups(self, node, side, mark=False, view="color"):
        asked.append(mark)
        p = photo.parent / "face.jpg"
        p.write_bytes(plain.thumbnails[0])
        return [p, p, p]

    monkeypatch.setattr(EditSession, "closeups", closeups)
    n = s.tweak({"heal": [{"points": [[0.5, 0.5]], "radius": 0.01}]})
    req = build_review_request(s, n.id)
    assert asked == [True] and (req.face_looks, req.healed) == (2, 1)
    assert len(req.thumbnails) == 2 + len(req.close_looks) + 2


def test_rule_review_judges_clipping_against_the_camera():
    """Clipping the camera JPEG already had is the photo's own (round 2/3); the rule
    review knows the camera comparison's clipping metrics."""
    from lumora.ai.review import REVIEW_TASK, ReviewRequest

    own = REVIEW_TASK.fallback(ReviewRequest(measured={
        "tone": {"highlights_clipped_pct": 25.0},
        "camera": {"added_clipped_pct": 0.1, "greyed_white_pct": 0.0}}))
    assert own.verdict == "good" and not own.issues
    more = REVIEW_TASK.fallback(ReviewRequest(measured={
        "tone": {"highlights_clipped_pct": 25.0},
        "camera": {"added_clipped_pct": 4.0, "greyed_white_pct": 6.0}}))
    kinds = {i.kind for i in more.issues}
    assert kinds == {"clipping", "grey"} and more.plan is not None
    assert more.plan.deltas["tone"]["highlights"] < 0
