"""Blemish detection and removal on portraits: find spots, heal them, AI heal spots."""

import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.core.params import EditParams, HealSpot
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.blemish import detect_blemishes
from lumora.single.heal import heal
from tests.synthetic import portrait_scene

SIDE = 640


def _scene(**kw):
    img, truth = portrait_scene(SIDE, SIDE, **kw)
    face = Face.from_landmarks(truth["landmarks"])
    return img, truth, [face], portrait_masks(img, [face])


def _hits(found, truth):
    def near(b, s):
        return np.hypot(b.x - s[0], b.y - s[1]) * SIDE < 2.5 * s[2] + 2

    hit = sum(any(near(b, s) for b in found) for s in truth["blemishes"])
    extra = [b for b in found if not any(near(b, s) for s in truth["blemishes"])]
    return hit, extra


def test_finds_planted_blemishes_on_textured_skin():
    img, truth, faces, masks = _scene(blemishes=12, pores=0.04)
    res = detect_blemishes(img, masks, faces, 0.5)
    hit, extra = _hits(res.found, truth)
    assert hit >= 11, f"found {hit} of 12"
    assert len(extra) <= 1
    assert {b.kind for b in res.found} >= {"spot", "red"}
    for b in res.found:  # every spot is on the skin
        assert truth["skin"][int(b.y * SIDE), int(b.x * SIDE)]
    assert all(s.by == "blemish" for s in res.spots) and len(res.spots) == len(res.found)


@pytest.mark.parametrize("kw", [dict(pores=0.04), dict(pores=0.04, blotches=0.15), {}])
def test_clean_skin_has_almost_nothing(kw):
    img, _truth, faces, masks = _scene(**kw)
    assert len(detect_blemishes(img, masks, faces, 0.5).found) <= 1


def test_creases_and_features_are_not_blemishes():
    img, truth, faces, masks = _scene(wrinkle=True, open_mouth=True)
    res = detect_blemishes(img, masks, faces, 0.8)
    for b in res.found:
        y, x = int(b.y * SIDE), int(b.x * SIDE)
        assert not truth["wrinkle"][max(0, y - 3):y + 4, max(0, x - 3):x + 4].any()
        assert truth["skin"][y, x]


def test_moles_are_kept_unless_asked():
    img, truth, faces, masks = _scene(mole=True)
    res = detect_blemishes(img, masks, faces, 0.5)
    mx, my = truth["mole"]
    assert not any(np.hypot(b.x - mx, b.y - my) * SIDE < 6 for b in res.found)
    assert any(np.hypot(b.x - mx, b.y - my) * SIDE < 6 and b.kind == "mole" for b in res.kept)
    res = detect_blemishes(img, masks, faces, 0.5, include_moles=True)
    assert any(np.hypot(b.x - mx, b.y - my) * SIDE < 6 for b in res.found)


def test_sensitivity_is_monotone():
    img, _truth, faces, masks = _scene(blemishes=12, pores=0.04)
    counts = [len(detect_blemishes(img, masks, faces, s).found) for s in (0.0, 0.5, 1.0)]
    assert counts == sorted(counts)


def test_no_face_or_tiny_face_says_why():
    img, truth, faces, masks = _scene(blemishes=4)
    assert detect_blemishes(img, masks, [], 0.5).notes
    small = portrait_scene(120, 120, blemishes=4)
    f = Face.from_landmarks(small[1]["landmarks"])
    res = detect_blemishes(small[0], portrait_masks(small[0], [f]), [f], 0.5)
    assert not res.found and "too small" in res.notes[0]


def test_healing_the_spots_removes_them_and_keeps_texture():
    img, truth, faces, masks = _scene(blemishes=12, pores=0.04)
    res = detect_blemishes(img, masks, faces, 0.5)
    out = heal(img, res.spots)
    y0, y1 = np.log(luminance(img) + 1e-6), np.log(luminance(out) + 1e-6)
    import cv2

    def contrast(y, s):
        px, py, sig, _ = s
        x, yy = int(px * SIDE), int(py * SIDE)
        r = int(4 * sig)
        ring = np.median(y[yy - 3 * r:yy + 3 * r, x - 3 * r:x + 3 * r])
        core = cv2.GaussianBlur(y, (0, 0), 1)[yy, x]
        return ring - core

    found = [s for s in truth["blemishes"] if any(
        np.hypot(b.x - s[0], b.y - s[1]) * SIDE < 2.5 * s[2] + 2 for b in res.found)]
    before = np.array([contrast(y0, s) for s in found])
    after = np.array([contrast(y1, s) for s in found])
    assert np.median(np.abs(after)) < 0.3 * np.median(before)
    # skin away from the spots is untouched, so its pore texture is kept
    far = truth["skin"].copy()
    for sp in res.spots:
        (px, py), r = sp.points[0], int(sp.radius * SIDE * 3) + 3
        x, y = int(px * SIDE), int(py * SIDE)
        far[y - r:y + r + 1, x - r:x + r + 1] = 0
    assert far.sum() > 0.6 * truth["skin"].sum()
    assert np.allclose(out[far], img[far])


# ---- heal in AI plans ------------------------------------------------------------------

def test_plan_heal_is_sanitized_and_replaces_the_ais_earlier_spots():
    from lumora.ai.plan import MAX_AI_HEAL_RADIUS, EditPlan, apply_plan

    cur = EditParams(heal=[HealSpot(points=[(0.1, 0.1)], by="user"),
                           HealSpot(points=[(0.2, 0.2)], by="blemish"),
                           HealSpot(points=[(0.3, 0.3)], by="ai")])
    plan = EditPlan.model_validate({"adjustments": {"heal": [
        {"points": [[0.5, 0.5]], "radius": 0.2, "source": [0.1, 0]},
        {"x": 1.4, "y": 0.4},
        {"points": [[0.1, 0.6], [0.2, 0.62], [0.3, 0.6]], "radius": 0.002},
        {"points": "nope"}]}})
    new, warnings = apply_plan(cur, plan)
    by = [s.by for s in new.heal]
    assert by == ["user", "blemish", "ai", "ai", "ai"]
    ai = [s for s in new.heal if s.by == "ai"]
    assert ai[0].radius == MAX_AI_HEAL_RADIUS and ai[0].source is None
    assert ai[1].points == [(1.0, 0.4)]
    assert ai[2].type == "stroke" and len(ai[2].points) == 3
    assert any("radius" in w for w in warnings) and any("source" in w for w in warnings)
    assert any("heal[3]" in w for w in warnings)
    # an empty list clears the AI's own spots, nobody else's
    cleared, _ = apply_plan(new, EditPlan.model_validate({"adjustments": {"heal": []}}))
    assert [s.by for s in cleared.heal] == ["user", "blemish"]


def test_plan_without_heal_keeps_heal():
    from lumora.ai.plan import EditPlan, apply_plan

    cur = EditParams(heal=[HealSpot(points=[(0.3, 0.3)], by="ai")])
    new, _ = apply_plan(cur, EditPlan.model_validate({"adjustments": {"tone": {
        "exposure_ev": 0.2}}}))
    assert new.heal == cur.heal


def test_too_many_ai_spots_are_capped():
    from lumora.ai.plan import MAX_AI_HEAL, EditPlan, apply_plan

    spots = [{"x": (i % 20) / 20, "y": (i // 20) / 20} for i in range(MAX_AI_HEAL + 5)]
    new, warnings = apply_plan(EditParams(), EditPlan.model_validate(
        {"adjustments": {"heal": spots}}))
    assert len(new.heal) == MAX_AI_HEAL
    assert any("blemish_removal" in w for w in warnings)


# ---- through an edit session -------------------------------------------------------------

@pytest.fixture
def portrait_session(tmp_path, monkeypatch):
    from lumora.ai.session import EditSession
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, truth = portrait_scene(SIDE, SIDE, blemishes=10, pores=0.04)
    src = tmp_path / "portrait.tif"
    write_tiff16(img, src)
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path, *_: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    return EditSession.open(src), truth


def test_session_turns_blemish_removal_into_heal_spots(portrait_session, monkeypatch):
    from lumora.single import blemish

    s, truth = portrait_session
    n = s.tweak({"retouch.blemish_removal": 0.5})
    spots = [h for h in n.params.heal if h.by == "blemish"]
    assert len(spots) >= 8
    assert "heal" in n.changed
    calls = []
    real = blemish.detect_blemishes
    monkeypatch.setattr(blemish, "detect_blemishes",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    n2 = s.tweak({"tone.exposure_ev": "+0.2"})  # inherited, not detected again
    assert [h for h in n2.params.heal if h.by == "blemish"] == spots and not calls
    n3 = s.tweak({"retouch.blemish_removal": 1.0})
    assert len([h for h in n3.params.heal if h.by == "blemish"]) >= len(spots)
    n4 = s.tweak({"retouch.blemish_removal": 0})
    assert not [h for h in n4.params.heal if h.by == "blemish"]


def test_submitted_plan_removes_blemishes_and_closeups_show_them(portrait_session, tmp_path):
    from lumora.ai.edit import prepare_edit, submit_edit

    s, _truth = portrait_session
    req = prepare_edit(s.image)
    res = submit_edit(req, {"adjustments": {"retouch": {"blemish_removal": 0.5},
                                            "heal": [{"x": 0.05, "y": 0.05}]}})
    by = [h["by"] for h in res["params"]["heal"]]
    assert by.count("blemish") >= 8 and by.count("ai") == 1
    from lumora.ai.session import EditSession

    s = EditSession.open(s.image)
    plain = s.closeups(max_side=320)
    marked = s.closeups(max_side=320, mark=True)
    assert len(plain) == len(marked) == 1 and plain[0] != marked[0]
    from PIL import Image

    with Image.open(plain[0]) as im:
        assert max(im.size) <= 320 and min(im.size) > 100


def test_no_face_warns_instead_of_silently_doing_nothing(tmp_path):
    from lumora.ai.session import EditSession
    from lumora.core.io import write_tiff16

    img, _ = portrait_scene(200, 200, blemishes=4)
    src = tmp_path / "noface.tif"
    write_tiff16(img, src)
    s = EditSession.open(src)
    n = s.tweak({"retouch.blemish_removal": 0.5})
    assert not n.params.heal and any("no face" in w for w in n.warnings)
    assert s.closeups() == []


def test_closeup_check_views(portrait_session):
    """#153: helper views show light alone, and patches far more than pores."""
    import cv2

    from lumora.agent.tools import run_tool
    from lumora.ai.session import _check_view

    s, _ = portrait_session
    s.tweak({"tone.contrast": 0.1})
    shots = {v: run_tool("edit_face_closeups", {"input_path": str(s.image), "view": v,
                                                "max_side": 320})["images"][0]
             for v in ("color", "light", "uneven")}
    assert len(set(shots.values())) == 3
    img = cv2.imread(shots["light"])
    assert np.ptp(img.astype(int), axis=2).max() <= 2  # grey

    rng = np.random.default_rng(0)
    skin = np.full((300, 300, 3), (0.8, 0.6, 0.5), np.float32)
    even = _check_view(skin, "uneven", 250)
    assert np.allclose(even, 0.5, atol=0.01)
    yy, xx = np.mgrid[:300, :300]
    patch = np.exp(-((yy - 150) ** 2 + (xx - 150) ** 2) / (2 * 12 ** 2))[..., None]
    blotch = _check_view((skin - 0.04 * patch).astype(np.float32), "uneven", 250)
    light = _check_view((skin - 0.04 * patch).astype(np.float32), "light", 250)
    assert 0.5 - blotch[150, 150, 0] > 2 * (light[5, 5, 0] - light[150, 150, 0])
    hair = skin.copy()
    hair[:60] = 0.1  # dark hair must not make the forehead look bright
    mask = np.ones((300, 300), np.float32)
    mask[:60] = 0
    assert np.allclose(_check_view(hair, "uneven", 250, mask), 0.5, atol=0.01)
    pores = _check_view((skin + rng.normal(0, 0.02, (300, 300, 1))).astype(np.float32),
                        "uneven", 250)
    assert pores.std() < 0.03


# ---- real-photo round 2 (2026-12-22): freckles, safe sources, skin on the person ----------

def test_freckles_are_healed_not_kept_as_moles():
    img, truth, faces, masks = _scene(freckles=12, mole=True)
    res = detect_blemishes(img, masks, faces, 0.5)
    mx, my = truth["mole"]
    assert [b for b in res.kept if np.hypot(b.x - mx, b.y - my) * SIDE < 6]
    assert len(res.kept) == 1  # only the mole
    near = [b for b in res.found if any(np.hypot(b.x - fx, b.y - fy) * SIDE < 6
                                        for fx, fy in truth["freckles"])]
    assert len(near) >= 10 and {b.kind for b in near} == {"freckle"}


def _iod_px(truth):
    lm = truth["landmarks"]
    return np.hypot(lm["eye_right"][0] - lm["eye_left"][0],
                    lm["eye_right"][1] - lm["eye_left"][1]) * SIDE


def test_heal_sources_stay_on_clean_skin_away_from_the_eyes():
    import cv2

    img, truth, faces, masks = _scene(blemishes=12, pores=0.04)
    # a spot right beside the inner corner of the left eye (the pasted-eye case on 9369)
    lm = truth["landmarks"]
    ex, ey = lm["eye_left"][0] + 0.32 * (lm["eye_right"][0] - lm["eye_left"][0]), \
        lm["eye_left"][1] + 0.1 * _iod_px(truth) / SIDE
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    sig = 0.018 * _iod_px(truth)
    bump = np.exp(-((xx - ex * SIDE) ** 2 + (yy - ey * SIDE) ** 2) / (2 * sig * sig))
    img = img * (1 - 0.3 * bump)[..., None] ** truth["skin"][..., None]
    res = detect_blemishes(img, masks, faces, 0.6)
    assert res.spots
    eyes = cv2.dilate(truth["eyes"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for s in res.spots:
        assert s.source is not None
        (x, y), = s.points
        cx, cy = (x + s.source[0]) * SIDE, (y + s.source[1]) * SIDE
        r = s.radius * SIDE * 1.2
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        assert truth["skin"][disk].mean() > 0.97, "source leaves the skin"
        assert not (disk & eyes).any(), "source on an eye"


def test_no_blemishes_off_the_person_or_on_hair():
    img, truth, faces, masks = _scene(blemishes=12)
    left = np.zeros((SIDE, SIDE), np.float32)
    left[:, : SIDE // 2] = 1.0
    res = detect_blemishes(img, {**masks, "hair": left}, faces, 0.5)
    assert res.found and all(b.x > 0.5 - 4 / SIDE for b in res.found)
    res = detect_blemishes(img, {**masks, "person": 1.0 - left}, faces, 0.5)
    assert res.found and all(b.x > 0.5 - 4 / SIDE for b in res.found)


def test_a_spot_without_clean_skin_around_is_left_alone():
    img, truth, faces, masks = _scene(blemishes=12)
    x, y, sig, _ = truth["blemishes"][0]
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    island = ((xx - x * SIDE) ** 2 + (yy - y * SIDE) ** 2 <= (6 * sig) ** 2)
    others = np.hypot(xx - x * SIDE, yy - y * SIDE) > 60
    skin = masks["skin"] * (island | others)
    res = detect_blemishes(img, {**masks, "skin": skin}, faces, 0.5)
    assert not any(np.hypot(b.x - x, b.y - y) * SIDE < 4 for b in res.found)
    assert any("no clean skin" in n for n in res.notes)
