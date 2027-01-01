"""Blemish detection and removal on portraits: find spots, heal them, AI heal spots."""

import cv2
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



def test_moles_are_chosen_one_by_one():
    """2026 set: keep_moles was all or nothing, and three "moles" were clipped sideburn
    hair. A list of points heals the moles they lie on and keeps the rest."""
    img, truth, faces, masks = _scene(mole=True)
    mx, my = truth["mole"]

    def healed(res):
        return any(np.hypot(p[0] - mx, p[1] - my) * SIDE < 6
                   for hs in res.spots for p in hs.points)
    assert healed(detect_blemishes(img, masks, faces, 0.5, include_moles=[(mx, my)]))
    elsewhere = detect_blemishes(img, masks, faces, 0.5, include_moles=[(mx + 0.2, my)])
    assert not healed(elsewhere)
    assert any(b.kind == "mole" for b in elsewhere.kept)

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


def test_session_heals_the_moles_a_plan_points_at(portrait_session, monkeypatch):
    from lumora.single import blemish

    s, _ = portrait_session
    seen = []
    real = blemish.detect_blemishes
    monkeypatch.setattr(blemish, "detect_blemishes",
                        lambda *a, **k: seen.append(k["include_moles"]) or real(*a, **k))
    s.tweak({"retouch.blemish_removal": 0.5})
    s.tweak({"retouch.mole_heal": [[0.4, 0.5]]})  # detected again, with that mole
    s.tweak({"retouch.keep_moles": False})
    assert seen == [[], [(0.4, 0.5)], True]

def test_submitted_plan_removes_blemishes_and_closeups_show_them(portrait_session, tmp_path):
    from lumora.ai.edit import prepare_edit, submit_edit

    s, _truth = portrait_session
    req = prepare_edit(s.image)
    res = submit_edit(req, {"adjustments": {"retouch": {"blemish_removal": 0.5},
                                            "heal": [{"x": 0.05, "y": 0.05}]}})
    # the spot the AI pointed at is healed; the found ones wait until it has looked at them
    assert [h["by"] for h in res["params"]["heal"]] == ["ai"]
    from lumora.ai import external
    from lumora.ai.blemishes import prepare_blemishes, submit_blemishes
    from lumora.ai.session import EditSession

    req = prepare_blemishes(s.image)
    submit_blemishes(req, {"heal": [c.n for c in external.load(req)[1].candidates if c.sure]})
    s = EditSession.open(s.image)
    by = [h.by for h in s.current().heal]
    assert by.count("blemish") >= 8 and by.count("ai") == 1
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
    from lumora.ai.session.views import check_view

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
    even = check_view(skin, "uneven", 250)
    assert np.allclose(even, 0.5, atol=0.01)
    yy, xx = np.mgrid[:300, :300]
    patch = np.exp(-((yy - 150) ** 2 + (xx - 150) ** 2) / (2 * 12 ** 2))[..., None]
    blotch = check_view((skin - 0.04 * patch).astype(np.float32), "uneven", 250)
    light = check_view((skin - 0.04 * patch).astype(np.float32), "light", 250)
    assert 0.5 - blotch[150, 150, 0] > 2 * (light[5, 5, 0] - light[150, 150, 0])
    hair = skin.copy()
    hair[:60] = 0.1  # dark hair must not make the forehead look bright
    mask = np.ones((300, 300), np.float32)
    mask[:60] = 0
    assert np.allclose(check_view(hair, "uneven", 250, mask), 0.5, atol=0.01)
    pores = check_view((skin + rng.normal(0, 0.02, (300, 300, 1))).astype(np.float32),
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
    for s in res.spots:  # marks are healed in place; a source, when given, is clean skin
        if s.source is None:
            continue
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


# ---- real-photo round 3 (2026-12-22): a doubtful spot is left alone ---------------------

def test_nothing_on_hair_that_the_skin_mask_took_for_skin():
    """Brown hair has skin's chromaticity: spots were healed on hair (black discs on 9390,
    9393). Hair texture over the forehead, inside the skin mask, gets no spot."""
    img, truth, faces, masks = _scene(blemishes=12, pores=0.04)
    rng = np.random.default_rng(5)
    lm = truth["landmarks"]
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    fringe = (yy < (lm["eye_left"][1] - 0.09) * SIDE) & truth["skin"]
    strands = 0.55 + 0.45 * np.sin(xx * 1.9 + rng.normal(0, 0.4, (SIDE, SIDE)))
    img = img.copy()
    img[fringe] = img[fringe] * (0.35 * strands[fringe])[:, None]
    for _ in range(25):  # dark gaps between strands, round enough to look like spots
        x, y = rng.integers(0, SIDE, 2)
        if fringe[y, x]:
            img[max(0, y - 2):y + 3, max(0, x - 2):x + 3] *= 0.5
    res = detect_blemishes(img, masks, faces, 0.6)
    assert not [b for b in res.found if fringe[int(b.y * SIDE), int(b.x * SIDE)]]


def test_no_spot_near_an_eye_corner():
    img, truth, faces, masks = _scene(blemishes=12)
    lm = truth["landmarks"]
    iod = _iod_px(truth)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    img = img.copy()
    for k, d in (("eye_left", 1), ("eye_right", -1)):  # the inner corners (caruncle)
        cx, cy = (lm[k][0] * SIDE + d * 0.27 * iod), lm[k][1] * SIDE + 0.02 * iod
        sig = 0.015 * iod
        img *= (1 - 0.35 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig)))[
            ..., None]
    res = detect_blemishes(img, masks, faces, 0.8)
    for b in res.found:
        for k, d in (("eye_left", 1), ("eye_right", -1)):
            cx, cy = lm[k][0] * SIDE + d * 0.27 * iod, lm[k][1] * SIDE + 0.02 * iod
            assert np.hypot(b.x * SIDE - cx, b.y * SIDE - cy) > 0.1 * iod


def test_body_skin_is_opt_in():
    """Body skin away from the faces is where skin-coloured fabric and hair passed as skin
    (round 3); it is searched only when asked (include_body)."""
    img, truth, faces, masks = _scene(pores=0.04)
    arm = np.zeros((SIDE, SIDE), bool)
    arm[300:630, 10:80] = True
    img = img.copy()
    img[arm] = np.median(img[truth["skin"]], axis=0)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    for x, y in [(45, 380), (42, 470), (48, 560)]:
        img *= (1 - 0.3 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.6 ** 2)) * arm)[
            ..., None]
    m = dict(masks, skin=np.maximum(masks["skin"], arm.astype(np.float32)),
             person=np.maximum(masks["person"], arm.astype(np.float32)))
    assert all(b.face >= 0 for b in detect_blemishes(img, m, faces, 0.5).found)
    assert any(b.face == -1 for b in detect_blemishes(img, m, faces, 0.5,
                                                      include_body=True).found)


def test_a_skin_coloured_weave_is_not_skin_with_spots():
    """9411: 259 'blemishes', most on the skin-coloured terry lining of a jacket, on the
    person and inside the skin mask."""
    img, truth, faces, masks = _scene(pores=0.04)
    rng = np.random.default_rng(3)
    skin_rgb = np.median(img[truth["skin"]], axis=0)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    lining = np.zeros((SIDE, SIDE), bool)
    lining[400:620, 60:200] = True
    loops = 1 + 0.25 * np.sin(xx * 1.3) * np.sin(yy * 1.3) + rng.normal(0, 0.06, (SIDE, SIDE))
    img = img.copy()
    img[lining] = skin_rgb * loops[lining][:, None]
    m = dict(masks, skin=np.maximum(masks["skin"], lining.astype(np.float32)),
             person=np.maximum(masks["person"], lining.astype(np.float32)))
    for body in (False, True):
        res = detect_blemishes(img, m, faces, 0.6, include_body=body)
        assert not [b for b in res.found if lining[int(b.y * SIDE), int(b.x * SIDE)]]


def test_face_spots_stay_on_the_face():
    """Next to the face (an ear, a strap, an earring) is not the face: round 3 healed discs
    on straps and earrings that the skin mask had taken in."""
    img, truth, faces, masks = _scene(pores=0.04)
    lm = truth["landmarks"]
    iod = _iod_px(truth)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    beside = ~(cv2.dilate(truth["face"].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    x0 = int(lm["eye_left"][0] * SIDE - 0.75 * iod)
    strap = beside & (xx > x0 - 30) & (xx < x0 + 30) & (yy > lm["eye_left"][1] * SIDE)
    img = img.copy()
    img[strap] = np.median(img[truth["skin"]], axis=0)
    for y in range(int(lm["eye_left"][1] * SIDE) + 10, SIDE, 40):
        img *= (1 - 0.3 * np.exp(-((xx - x0) ** 2 + (yy - y) ** 2) / (2 * 2.6 ** 2))
                * strap)[..., None]
    m = dict(masks, skin=np.maximum(masks["skin"], strap.astype(np.float32)),
             person=np.maximum(masks["person"], strap.astype(np.float32)))
    res = detect_blemishes(img, m, faces, 0.6)
    assert not [b for b in res.found if strap[int(b.y * SIDE), int(b.x * SIDE)]]


def test_a_plan_can_leave_single_auto_spots_alone(portrait_session):
    """Round 3: one wrong auto spot could only be removed by dropping them all."""
    from lumora.ai.edit import prepare_edit, submit_edit

    s, _ = portrait_session
    n = s.tweak({"retouch.blemish_removal": 0.5})
    spots = [h for h in n.params.heal if h.by == "blemish"]
    skip = [list(spots[0].points[0]), list(spots[1].points[0])]
    req = prepare_edit(s.image)
    res = submit_edit(req, {"adjustments": {"retouch": {"blemish_removal": 0.5,
                                                        "heal_skip": skip}}})
    left = [h["points"][0] for h in res["params"]["heal"] if h["by"] == "blemish"]
    assert len(left) == len(spots) - 2
    assert all(np.hypot(p[0] - q[0], p[1] - q[1]) > 1e-3 for p in left for q in skip)


def test_session_body_blemishes_are_opt_in(portrait_session, monkeypatch):
    from lumora.single import blemish

    s, _ = portrait_session
    seen = []
    real = blemish.detect_blemishes
    monkeypatch.setattr(blemish, "detect_blemishes",
                        lambda *a, **k: seen.append(k.get("include_body")) or real(*a, **k))
    s.tweak({"retouch.blemish_removal": 0.5})
    s.tweak({"retouch.blemish_body": True})
    assert seen == [False, True]


def test_detect_blemishes_tool_lists_the_spots_an_edit_heals(portrait_session):
    """Round 3: the tool's list differed from the edit's (other masks, no person/hair)."""
    from lumora.agent.tools import run_tool

    s, _ = portrait_session
    n = s.tweak({"retouch.blemish_removal": 0.5})
    edit = [h.model_dump(mode="json") for h in n.params.heal if h.by == "blemish"]
    out = run_tool("detect_blemishes", {"input_path": str(s.image), "sensitivity": 0.5})
    assert out["heal"] == edit


def test_portrait_guide_names_only_real_retouch_fields():
    import re

    from lumora.ai.prompts import portrait_guide
    from lumora.core.params import RetouchParams

    named = set(re.findall(r"retouch\.(\w+)", portrait_guide()))
    assert {"heal_skip", "blemish_body"} <= named <= set(RetouchParams.model_fields)


def test_freckles_fade_by_the_asked_amount():
    """yi 2026-12-22: freckles are part of a person; compare a natural fade with a
    commercial one. retouch.freckles sets how far they fade (0 keeps them)."""
    from lumora.single.heal import heal

    img, truth, faces, masks = _scene(freckles=12)
    pts = [(int(fy * SIDE), int(fx * SIDE)) for fx, fy in truth["freckles"]]

    def depth(out):
        yo = luminance(out)
        return float(np.mean([yo[r - 8:r + 9, c - 8:c + 9].mean() - yo[r, c] for r, c in pts]))

    d0 = depth(img)
    res0 = detect_blemishes(img, masks, faces, 0.5, freckles=0.0)
    assert not [s for s in res0.spots if s.strength < 1]  # freckles not healed at all
    out = {}
    for f in (0.4, 0.9):
        res = detect_blemishes(img, masks, faces, 0.5, freckles=f)
        assert {s.strength for s in res.spots} >= {f}
        out[f] = depth(heal(img, res.spots))
    assert d0 > out[0.4] > out[0.9] and out[0.4] > 0.25 * d0


# ---- real-photo round 4 (2026-12-22): raised acne, shadow edges, hair over the cheek ----

def _bumps(img, centres, iod, light=(-1.0, -1.0), depth=0.18):
    """Raised skin-coloured bumps (closed comedones): no darker or redder than the skin,
    a highlight on the side toward the light and a shadow on the other."""
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    lx, ly = np.array(light) / np.hypot(*light)
    sig = 0.018 * iod
    shade = np.zeros((SIDE, SIDE), np.float32)
    for x, y in centres:
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig))
        # the slope of the bump toward the light: d/dx of a gaussian bump, lit at an angle
        shade += -((xx - x) * lx + (yy - y) * ly) / sig * g
    out = img * np.exp(depth * shade)[..., None]
    return out.astype(np.float32)


def test_raised_skin_coloured_acne_is_found():
    """9369: about 20 raised bumps on the temple, not darker or redder than the skin, none
    found even at 0.8. A bump shows as a highlight beside a shadow."""
    img, truth, faces, masks = _scene(pores=0.03)
    lm = truth["landmarks"]
    iod = _iod_px(truth)
    rng = np.random.default_rng(1)
    centres = []
    cx, cy = lm["eye_left"][0] * SIDE + 0.15 * iod, lm["eye_left"][1] * SIDE - 0.66 * iod
    while len(centres) < 10:
        p = (cx + rng.uniform(-0.35, 0.35) * iod, cy + rng.uniform(-0.08, 0.08) * iod)
        if truth["skin"][int(p[1]), int(p[0])] and all(
                np.hypot(p[0] - q[0], p[1] - q[1]) > 0.09 * iod for q in centres):
            centres.append(p)
    img = _bumps(img, centres, iod)
    res = detect_blemishes(img, masks, faces, 0.6)
    hit = sum(any(np.hypot(b.x * SIDE - x, b.y * SIDE - y) < 0.05 * iod for b in res.found)
              for x, y in centres)
    assert hit >= 7, f"found {hit} of 10 bumps"
    out = heal(img, res.spots)
    y0, y1 = np.log(luminance(img) + 1e-6), np.log(luminance(out) + 1e-6)
    r = int(0.04 * iod)
    # the bumps' light and shade are taken out
    left = [y1[int(y) - r:int(y) + r, int(x) - r:int(x) + r].std() for x, y in centres]
    was = [y0[int(y) - r:int(y) + r, int(x) - r:int(x) + r].std() for x, y in centres]
    assert np.median(left) < 0.6 * np.median(was)


def test_spots_on_a_shadow_edge_are_left_alone():
    """9390, 9362, 9393: spots on the edge of the nose's or the eye corner's shadow were
    healed with lighter skin and left a pale disc. Spots on flat skin are still found."""
    img, truth, faces, masks = _scene(blemishes=12, pores=0.03)
    lm = truth["landmarks"]
    iod = _iod_px(truth)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    ex = lm["nose"][0] * SIDE - 0.3 * iod  # a soft vertical shadow edge down the cheek
    step = 1 / (1 + np.exp(-(xx - ex) / 1.5))
    img = img * (1 - 0.35 * step * truth["skin"])[..., None]
    img = img.astype(np.float32)
    on_edge = [(ex, lm["eye_left"][1] * SIDE + f * iod) for f in (0.35, 0.5, 0.65)]
    sig = 0.02 * iod
    for x, y in on_edge:
        img *= (1 - 0.25 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig)))[
            ..., None]
    res = detect_blemishes(img, masks, faces, 0.6)
    assert not [b for b in res.found if any(np.hypot(b.x * SIDE - x, b.y * SIDE - y)
                                            < 0.06 * iod for x, y in on_edge)]
    off = [s for s in truth["blemishes"] if abs(s[0] * SIDE - ex) > 0.15 * iod]
    hit = sum(any(np.hypot(b.x - s[0], b.y - s[1]) * SIDE < 2.5 * s[2] + 2 for b in res.found)
              for s in off)
    assert hit >= len(off) - 2


def test_no_heal_under_hair_strands():
    """9393: a spot on the cheek under a few hair strands was healed and left a light blob
    cutting the strands."""
    img, truth, faces, masks = _scene(blemishes=12, pores=0.03)
    iod = _iod_px(truth)
    img = img.copy()
    under = []
    for s in truth["blemishes"][:4]:
        x, y = s[0] * SIDE, s[1] * SIDE
        under.append((x, y))
        for k in (-2, 0, 2):  # three thin dark strands across the spot
            p0 = (int(x - 0.25 * iod), int(y + k * 3 - 0.1 * iod))
            p1 = (int(x + 0.25 * iod), int(y + k * 3 + 0.1 * iod))
            m = np.zeros((SIDE, SIDE), np.uint8)
            cv2.line(m, p0, p1, 1, 1)
            img[m > 0] *= 0.45
    res = detect_blemishes(img, masks, faces, 0.6)
    assert not [b for b in res.found if any(np.hypot(b.x * SIDE - x, b.y * SIDE - y)
                                            < 0.05 * iod for x, y in under)]


# ---- yi 2026-12-22: a heal looked like a flat skin-coloured disc pasted on -------------

def _graded_skin(seed=0):
    """Skin under a strong light fall-off (the side of a nose), with pores."""
    rng = np.random.default_rng(seed)
    n = 160
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    light = np.exp(-0.006 * (xx - 40) - 0.002 * yy)  # ~60 % darker across, a bit down
    pores = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 0.8)
    pores = 1 + 0.05 * pores / pores.std()
    skin = np.array([0.55, 0.36, 0.28], np.float32)
    return (light * pores)[..., None] * skin, light, pores


def _hf(y):
    return y - cv2.GaussianBlur(y, (0, 0), 1.2)


def test_a_heal_follows_the_light_and_keeps_the_skin_texture():
    """The 9390 disc: round, flat, paler than its surroundings, with a hard rim. A healed
    mark must take the light fall-off and colour of the skin round it, keep pores, and
    leave no step at its edge, wherever the copied texture came from."""
    img, light, pores = _graded_skin()
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = 80
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    mark = np.exp(-d2 / (2 * 4.5 ** 2))
    marked = img * np.stack([1 - 0.15 * mark, 1 - 0.35 * mark, 1 - 0.3 * mark], -1)
    r = 11 / n
    # a source 2.5 radii toward the light: about 15 % brighter, as detect may give
    for source in [(-2.5 * r, 0.0), None]:
        out = heal(marked.astype(np.float32), [HealSpot(points=[(c / n, c / n)], radius=r,
                                                        source=source, by="blemish")])
        y_true = np.log(luminance(img) + 1e-6)
        y_out = np.log(luminance(out) + 1e-6)
        low_t = cv2.GaussianBlur(y_true, (0, 0), 3)
        low_o = cv2.GaussianBlur(y_out, (0, 0), 3)
        disc = d2 <= (1.6 * 11) ** 2
        assert np.abs(low_o - low_t)[disc].max() < 0.03  # follows the light, no disc
        rg = lambda x: np.log(x[..., 0] / x[..., 1])  # noqa: E731
        assert np.abs(cv2.GaussianBlur(rg(out) - rg(img), (0, 0), 3))[disc].max() < 0.03
        inner = d2 <= 9 ** 2
        ring = (d2 > 16 ** 2) & (d2 <= 26 ** 2)
        tex_in, tex_ring = _hf(y_out)[inner].std(), _hf(y_out)[ring].std()
        assert 0.7 < tex_in / tex_ring < 1.3  # pores kept, not smoothed or doubled
        assert np.abs(out[~disc] - marked[~disc]).max() < 1e-6  # nothing beyond the mark


def test_a_copied_patch_that_would_show_is_not_pasted():
    """The final check of a heal: a patch from a bad source (smoother, brighter skin) that
    would stand out from the skin round it is not pasted; the mark is healed in place."""
    img, light, pores = _graded_skin(1)
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = 80
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    mark = np.exp(-d2 / (2 * 4.5 ** 2))
    marked = img * (1 - 0.3 * mark)[..., None]
    smooth = (xx > 20) & (xx < 60) & (yy > 50) & (yy < 110)  # flat, brighter skin
    marked[smooth] = (np.array([0.55, 0.36, 0.28]) * 1.25 * light[smooth][:, None])
    r = 11 / n
    out = heal(marked.astype(np.float32), [HealSpot(points=[(c / n, c / n)], radius=r,
                                                    source=(-40 / n, 0.0), by="ai")])
    y_true = np.log(luminance(img) + 1e-6)
    y_out = np.log(luminance(out) + 1e-6)
    disc = d2 <= (1.6 * 11) ** 2
    low = lambda y: cv2.GaussianBlur(y, (0, 0), 3)  # noqa: E731
    assert np.abs(low(y_out) - low(y_true))[disc].max() < 0.04
    inner, ring = d2 <= 9 ** 2, (d2 > 16 ** 2) & (d2 <= 26 ** 2)
    assert _hf(y_out)[inner].std() > 0.6 * _hf(y_out)[ring].std()


def test_dense_acne_is_healed_not_left_as_doubtful():
    """Round 5, 9369: 27-32 bumps found on the temple, 1 healed: each bump's neighbours
    are bumps, so no rim or source counted as clean skin."""
    img, truth, faces, masks = _scene(pores=0.03)
    lm = truth["landmarks"]
    iod = _iod_px(truth)
    cx, cy = lm["eye_left"][0] * SIDE + 0.15 * iod, lm["eye_left"][1] * SIDE - 0.64 * iod
    centres = [(cx + i * 0.075 * iod, cy + j * 0.075 * iod + (i % 2) * 0.035 * iod)
               for i in range(-3, 4) for j in (-1, 0, 1)]
    centres = [p for p in centres if truth["skin"][int(p[1]), int(p[0])]]
    img = _bumps(img, centres, iod)
    res = detect_blemishes(img, masks, faces, 0.6)
    out = heal(img, res.spots)
    y0, y1 = np.log(luminance(img) + 1e-6), np.log(luminance(out) + 1e-6)
    r = int(0.03 * iod)

    def bumpy(y, x, yy_):
        return float(cv2.GaussianBlur(y, (0, 0), 1.5)[int(yy_) - r:int(yy_) + r,
                                                        int(x) - r:int(x) + r].std())

    gone = sum(bumpy(y1, x, y) < 0.6 * bumpy(y0, x, y) for x, y in centres)
    assert gone >= 0.7 * len(centres), f"healed {gone} of {len(centres)}"


def test_every_heal_spot_can_be_looked_at_enlarged(portrait_session):
    """yi 2026-12-22: look closely at what each edit changed. view 'heals' gives one sheet
    with every heal spot before | after, numbered as in `spots`."""
    from PIL import Image

    from lumora.agent.tools import run_tool

    s, _ = portrait_session
    n = s.tweak({"retouch.blemish_removal": 0.5})
    count = len(n.params.heal)
    out = run_tool("edit_face_closeups", {"input_path": str(s.image), "view": "heals"})
    assert len(out["images"]) == 1 and len(out["spots"]) == count >= 5
    assert [sp["n"] for sp in out["spots"]] == list(range(1, count + 1))
    with Image.open(out["images"][0]) as im:  # tiles big enough to judge pores (round 6)
        assert im.size[0] == 3 * (2 * 320 + 2)
        assert im.size[1] == 320 * -(-count // 3)
    small = run_tool("edit_face_closeups", {"input_path": str(s.image), "view": "heals",
                                            "max_side": 384})
    with Image.open(small["images"][0]) as im:  # max_side sets the tile size
        assert im.size[0] == 3 * (2 * 160 + 2)
    s.tweak({"retouch.blemish_removal": 0})
    none = run_tool("edit_face_closeups", {"input_path": str(s.image), "view": "heals"})
    assert none["images"] == [] and none["spots"] == []


def test_a_heal_beside_a_bright_edge_does_not_lighten_the_shadow():
    """Round 7 (9362): a spot in the shadow beside a lit fingertip was healed into a pale
    disc, the rebuilt level taking in the bright side of its ring. A heal may lighten a
    mark up to the shadow it sits in, never above it."""
    rng = np.random.default_rng(5)
    n = 160
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    skin = np.array([0.30, 0.17, 0.11], np.float32)
    lit = xx > 86 + 0.15 * (yy - 80)  # a lit finger's edge, slightly slanted
    level = np.where(lit, 1.0, 0.18).astype(np.float32)
    level = cv2.GaussianBlur(level, (0, 0), 1.2)
    img = skin * level[..., None] * rng.normal(1, 0.02, (n, n, 1)).astype(np.float32)
    c = (76, 80)  # in the shadow, its ring reaching onto the lit side
    d2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2
    marked = img * (1 - 0.3 * np.exp(-d2 / (2 * 3.0 ** 2)))[..., None]
    out = heal(marked.astype(np.float32), [HealSpot(points=[(c[0] / n, c[1] / n)],
                                                    radius=7 / n, by="blemish")])
    spot = (d2 <= 6 ** 2) & ~lit
    shade = luminance(img)[spot].mean()
    assert luminance(out)[spot].mean() < 1.06 * shade


def test_the_heals_view_shows_every_spot(portrait_session):
    """Round 7: the sheet showed only 24 of 28 spots, so the AI could not review the rest.
    Every spot is shown, on as many sheets as it takes."""
    from lumora.agent.tools import run_tool
    from lumora.core.params import HealSpot

    s, _ = portrait_session
    spots = [HealSpot(points=[(0.3 + 0.012 * (i % 10), 0.3 + 0.05 * (i // 10))],
                     radius=0.004, by="user") for i in range(30)]
    s.tweak({"heal": [sp.model_dump() for sp in spots]})
    out = run_tool("edit_face_closeups", {"input_path": str(s.image), "view": "heals",
                                          "max_side": 384})
    assert [sp["n"] for sp in out["spots"]] == list(range(1, 31))
    assert len(out["images"]) == 2


def test_a_heal_smaller_than_the_mark_leaves_no_rim():
    """Round 7 (9369): a spot placed with a radius smaller than the bump left the bump's
    edge as an orange ring. A heal reaches as far as the mark does (up to twice the
    radius given). The radius of a spot the AI points at is a guess; a detected spot's is
    measured and kept."""
    img, light, pores = _graded_skin()
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = 80
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    mark = np.exp(-d2 / (2 * 6.0 ** 2))  # visible out to ~14 px
    marked = img * np.stack([1 - 0.2 * mark, 1 - 0.4 * mark, 1 - 0.35 * mark], -1)
    out = heal(marked.astype(np.float32), [HealSpot(points=[(c / n, c / n)],
                                                    radius=8 / n, by="ai")])
    y_true = cv2.GaussianBlur(np.log(luminance(img) + 1e-6), (0, 0), 3)
    y_out = cv2.GaussianBlur(np.log(luminance(out) + 1e-6), (0, 0), 3)
    near = d2 <= 18 ** 2
    assert np.abs(y_out - y_true)[near].max() < 0.045  # 0.12 at the radius given


def test_spots_left_alone_are_listed_for_the_ai_to_judge():
    """Round 8 (9369): acne all along the edge of the brow's shadow was left alone, and
    the AI never heard of it. A spot the rules dare not heal is listed as doubtful with
    why, so the AI can look at it and point a heal at it (round 10: such a heal keeps
    the edge, see test_a_heal_on_a_hard_edge_of_light_keeps_the_edge)."""
    img, truth, faces, masks = _scene(blemishes=12, pores=0.03)
    lm = truth["landmarks"]
    iod = _iod_px(truth)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    ex = lm["nose"][0] * SIDE - 0.3 * iod
    step = 1 / (1 + np.exp(-(xx - ex) / 1.5))
    img = img * (1 - 0.35 * step * truth["skin"])[..., None]
    on_edge = [(ex, lm["eye_left"][1] * SIDE + f * iod) for f in (0.35, 0.5, 0.65)]
    sig = 0.02 * iod
    for x, y in on_edge:
        img *= (1 - 0.25 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig)))[
            ..., None]
    res = detect_blemishes(img.astype(np.float32), masks, faces, 0.6)
    js = res.to_json()
    assert js["doubtful"] and all(d["why"] and d["heal_radius"] > 0 for d in js["doubtful"])
    near = [d for d in js["doubtful"] if any(
        np.hypot(d["x"] * SIDE - x, d["y"] * SIDE - y) < 0.06 * iod for x, y in on_edge)]
    assert len(near) >= 2
    assert all("shadow" in d["why"] for d in near)
    assert not [b for b in res.found if any(np.hypot(b.x * SIDE - x, b.y * SIDE - y)
                                            < 0.06 * iod for x, y in on_edge)]


def test_doubtful_dense_acne_is_listed_bump_by_bump():
    """Round 9 (9369): the doubtful list held the grid points of a dense patch (about
    20 px apart, same size and score), so the AI's heals missed the pimples' centres and
    two entries named the same pimple. Each doubtful bump is listed at its own centre,
    once, with the radius to heal it."""
    img, truth, faces, masks = _scene(pores=0.03)
    lm = truth["landmarks"]
    iod = _iod_px(truth)
    cx, cy = lm["eye_left"][0] * SIDE + 0.15 * iod, lm["eye_left"][1] * SIDE - 0.64 * iod
    centres = [(cx + i * 0.075 * iod, cy + j * 0.075 * iod + (i % 2) * 0.035 * iod)
               for i in range(-3, 4) for j in (-1, 0, 1)]
    centres = [p for p in centres if truth["skin"][int(p[1]), int(p[0])]]
    img = _bumps(img, centres, iod)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    step = 1 / (1 + np.exp(-(xx - cx - 0.02 * iod) / 1.5))  # a shadow's edge through it
    img = (img * (1 - 0.4 * step * truth["skin"])[..., None]).astype(np.float32)
    res = detect_blemishes(img, masks, faces, 0.6)
    js = res.to_json()["doubtful"]
    near = [d for d in js if abs(d["x"] * SIDE - cx) < 0.25 * iod
            and abs(d["y"] * SIDE - cy) < 0.12 * iod]  # on the patch
    assert len(near) >= 3
    for d in near:
        off = min(np.hypot(d["x"] * SIDE - x, d["y"] * SIDE - y) for x, y in centres)
        assert off < 0.035 * iod, (d, off / iod)  # within a bump's own radius
        assert 0.02 * iod < d["heal_radius"] * SIDE < 0.08 * iod  # covers one bump
    pts = np.array([(d["x"], d["y"]) for d in near]) * SIDE
    gaps = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1)) + np.eye(len(pts)) * 1e9
    assert gaps.min() > 0.03 * iod


def _skin_patch(n=200, seed=7):
    rng = np.random.default_rng(seed)
    skin = np.array([0.30, 0.17, 0.11], np.float32)
    return (skin * rng.normal(1, 0.015, (n, n, 1))).astype(np.float32)


def test_a_listed_pimple_is_sized_to_its_red_halo():
    """Round 10 (9369): the bright pimple's heal_radius covered its head but not the red
    halo round it, and the heal left a thin red crescent."""
    from lumora.single.blemish import Blemish, refine_on_full

    n = 200
    img = _skin_patch(n)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d2 = (xx - 100) ** 2 + (yy - 100) ** 2
    head, halo = 4.0, 9.0
    img = img * np.exp(0.5 * np.exp(-d2 / (2 * head ** 2)))[..., None]  # the lit head
    red = 0.15 * np.exp(-d2 / (2 * halo ** 2))
    img = img * np.stack([np.exp(red), np.exp(-0.5 * red), np.exp(-0.5 * red)], -1)
    b = Blemish(x=100 / n, y=100 / n, diameter_iod=0.03, kind="bump", score=8, face=0,
                heal_radius=9 / n)  # the detector sees the redness too
    out = refine_on_full(img.astype(np.float32), b)
    assert out is not None
    assert out.heal_radius * n >= 1.5 * halo  # red still 0.04 log out there


def test_a_heal_on_a_hard_edge_of_light_keeps_the_edge():
    """Round 10 (9369): a bump on the light/shade boundary was healed, but a faint pale
    smear followed the boundary. A heal across a hard edge rebuilds each side as it was
    and keeps the edge where it was."""
    n = 200
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    clean = _skin_patch(n) * (1 - 0.5 / (1 + np.exp(-(xx - 101) / 0.8)))[..., None]
    d2 = (xx - 100) ** 2 + (yy - 100) ** 2
    marked = clean * np.exp(0.35 * np.exp(-d2 / (2 * 3.0 ** 2)))[..., None]
    out = heal(marked.astype(np.float32), [HealSpot(points=[(0.5, 0.5)], radius=8 / n,
                                                    by="ai")])
    lt = cv2.GaussianBlur(np.log(luminance(clean)), (0, 0), 1.5)
    lo = cv2.GaussianBlur(np.log(luminance(out)), (0, 0), 1.5)
    disc = d2 <= 14 ** 2
    assert np.abs(lo - lt)[disc].max() < 0.06


def test_a_bright_heads_glow_is_inside_its_heal():
    """Round 11 (9369, pimple #1): a white pimple head's glow fades far below a third of
    its peak and still shows; a heal sized to the head left a bright crescent."""
    from lumora.single.blemish import Blemish, refine_on_full

    n = 200
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d2 = (xx - 100) ** 2 + (yy - 100) ** 2
    img = _skin_patch(n) * np.exp(2.0 * np.exp(-d2 / (2 * 4.0 ** 2)))[..., None]
    b = Blemish(x=0.5, y=0.5, diameter_iod=0.03, kind="bump", score=8, face=0,
                heal_radius=9 / n)
    out = refine_on_full(img.astype(np.float32), b)
    assert out is not None
    # the glow is still 0.1 log above the skin 4 * sqrt(2 ln 20) = 9.8 px out
    assert out.heal_radius * n >= 10.5


def test_a_dot_on_a_flushed_cheek_keeps_its_size():
    """Round 11 (9369, #3): a small dark dot on a cheek's broad flush took the flush for
    a red halo and grew a disc six times its size, with a visible round edge."""
    from lumora.single.blemish import Blemish, refine_on_full

    n = 200
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d2 = (xx - 100) ** 2 + (yy - 100) ** 2
    img = _skin_patch(n) * np.exp(-0.3 * np.exp(-d2 / (2 * 2.0 ** 2)))[..., None]
    flush = 0.15 * np.exp(-((xx - 112) ** 2 + (yy - 100) ** 2) / (2 * 20.0 ** 2))
    img = img * np.stack([np.exp(flush), np.exp(-0.5 * flush), np.exp(-0.5 * flush)], -1)
    b = Blemish(x=0.5, y=0.5, diameter_iod=0.03, kind="spot", score=8, face=0,
                heal_radius=10 / n)
    out = refine_on_full(img.astype(np.float32), b)
    assert out is not None
    assert out.heal_radius * n <= 13



def _sunlit_scene():
    """A face whose image-left side is in hard sun: five stops brighter and nearly
    white, with a dark spot on it (9369's lit temple), and a white shirt below."""
    img, truth = portrait_scene(SIDE, SIDE, pores=0.03, light_ev=5.0)
    lm = truth["landmarks"]
    iod = _iod_px(truth)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    lit = (truth["skin"] & (xx < lm["nose"][0] * SIDE - 0.35 * iod))[..., None]
    grey = luminance(img)[..., None]
    img = np.where(lit, 0.2 * img + 0.8 * grey, img)  # colour runs toward white
    shirt = yy > (lm["mouth_left"][1] + 0.9 * 0.2) * SIDE
    img = np.where((shirt & ~truth["skin"])[..., None], np.float32(0.8), img)
    sx, sy = lm["eye_left"][0] * SIDE - 0.05 * iod, lm["eye_left"][1] * SIDE + 0.55 * iod
    sig = 0.015 * iod
    img = img * (1 - 0.35 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sig * sig))
                 )[..., None]
    # the lit eye's white and highlight (9390): bright, near-white, not skin
    ex, ey = lm["eye_left"][0] * SIDE, lm["eye_left"][1] * SIDE
    white = truth["eyes"] & (np.hypot(xx - ex, yy - ey) > 0.09 * iod)
    img = np.where(white[..., None], (0.8 * img.max() * np.array([1.0, 0.93, 0.88])
                                      ).astype(np.float32), img)
    # lit strands of hair over the cheek's edge (9390): thin, bright, warm
    strands = np.zeros((SIDE, SIDE), np.uint8)
    for k in range(3):
        x_ = int(lm["eye_left"][0] * SIDE - (0.75 + 0.07 * k) * iod)
        cv2.line(strands, (x_, int(ey - 0.4 * iod)), (x_ + 12, int(ey + 0.9 * iod)), 1, 2)
    lit_px = img[int(sy) - int(0.06 * iod), int(sx)]
    img = np.where(strands[..., None] > 0, lit_px * 1.05, img)
    face = Face.from_landmarks(lm)
    return img.astype(np.float32), truth, [face], (sx, sy), iod, white, strands > 0


def test_sunlit_skin_is_skin_and_its_spots_are_found():
    """Round 11 (9369): the sunlit side of the face read near-white, fell out of the skin
    mask, sat above the detector's range of light and was not the face's colour, so its
    acne was never looked at. It is skin, and a spot on it is found; a white shirt is
    still not skin, and neither are the lit eye's white nor lit strands of hair (round
    13, 9390: the eye white went pinkish grey)."""
    img, truth, faces, (sx, sy), iod, white, strands = _sunlit_scene()
    masks = portrait_masks(img, faces)
    assert masks["skin"][white].max() < 0.3
    assert np.percentile(masks["skin"][strands & ~truth["skin"]], 90) < 0.3
    assert masks["skin"][int(sy) - int(0.06 * iod), int(sx)] > 0.6
    lm = truth["landmarks"]
    assert masks["skin"][int((lm["mouth_left"][1] + 0.3) * SIDE), int(0.5 * SIDE)] < 0.2
    res = detect_blemishes(img, masks, faces, 0.5)
    near = [b for b in res.found + [d for d, _ in res.doubtful]
            if np.hypot(b.x * SIDE - sx, b.y * SIDE - sy) < 0.03 * iod]
    assert near


def test_a_listed_spots_heal_stays_near_its_size():
    """Round 12 (9369): spots the AI left were listed with heals up to 3.5 times their
    size, grown into the lit skin or flush round them; picked, they would heal as
    discs. A listed heal is at most twice the detected size, and never wider than the
    largest blemish needs (`HEAL_MAX_IOD` of the eye distance)."""
    from lumora.single.blemish import GROW_MAX, HEAL_MAX_IOD, Blemish, refine_on_full

    n = 200
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d2 = (xx - 100) ** 2 + (yy - 100) ** 2
    img = _skin_patch(n) * np.exp(0.08 * np.exp(-d2 / (2 * 6.0 ** 2)))[..., None]  # faint
    flush = 0.1 * np.exp(-((xx - 103) ** 2 + (yy - 100) ** 2) / (2 * 12.0 ** 2))
    img = img * np.stack([np.exp(flush), np.exp(-0.5 * flush), np.exp(-0.5 * flush)], -1)
    img = img.astype(np.float32)

    def listed(iod=None):
        b = Blemish(x=0.5, y=0.5, diameter_iod=0.03, kind="bump", score=8, face=0,
                    heal_radius=10 / n)
        return refine_on_full(img, b, iod)

    out = listed()
    assert out is not None and out.heal_radius * n <= GROW_MAX * 10
    out = listed(iod=150)
    assert out is not None and out.heal_radius * n <= HEAL_MAX_IOD * 150 + 1e-3


@pytest.mark.parametrize("bend, gap", [(150, 6), (60, 12), (1e9, -6)])
def test_an_ai_heal_by_a_curved_edge_of_light_keeps_the_edge(bend, gap):
    """#8 (9369, round 12): an AI heal beside the temple's curved light/shade boundary
    copied a patch from further along it, and the edge in the patch lay elsewhere: a dark
    red-brown streak. By an edge of light a mark is healed in place, the edge followed
    through the hole as it turns."""
    n = 300
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2
    into_shade = (np.hypot(xx - (c + gap + bend), yy - c) - bend if bend < 1e6
                  else c + gap - xx)  # < 0 in the shade
    clean = _skin_patch(n) * (1 - 0.5 / (1 + np.exp(np.clip(into_shade / 1.5, -50, 50))))[
        ..., None]
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    marked = clean * np.exp(-0.3 * np.exp(-d2 / (2 * 5.0 ** 2)))[..., None]
    out = heal(marked.astype(np.float32), [HealSpot(points=[(0.5, 0.5)], radius=19 / n,
                                                    by="ai")])
    lt = cv2.GaussianBlur(np.log(luminance(clean)), (0, 0), 1.5)
    lo = cv2.GaussianBlur(np.log(luminance(out)), (0, 0), 1.5)
    assert np.abs(lo - lt)[d2 <= 30 ** 2].max() < 0.08


def test_an_ai_heal_that_reaches_hair_is_refused(portrait_session):
    """Round 12 (9390, AI heals #24 and #32): heals placed on the cheek's edge against the
    hair cut a dark bite of hair into the cheek. An AI heal on the skin whose patch reaches
    hair is dropped with a warning; one on clear skin stays."""
    from lumora.ai.edit import prepare_edit, submit_edit

    s, truth = portrait_session
    m = s.masks()
    hair, skin = m["hair"] > 0.5, m["skin"] > 0.5
    h, w = hair.shape
    ys, xs = np.nonzero(skin & (cv2.dilate(hair.astype(np.uint8), np.ones((5, 5))) > 0))
    assert len(ys), "the scene has skin beside hair"
    on_edge = (xs[len(xs) // 2] / w, ys[len(ys) // 2] / h)
    lm = truth["landmarks"]
    cheek = (lm["eye_left"][0], lm["eye_left"][1] + 0.35 * abs(
        lm["eye_right"][0] - lm["eye_left"][0]))
    req = prepare_edit(s.image)
    res = submit_edit(req, {"adjustments": {"heal": [
        {"points": [list(on_edge)], "radius": 0.006},
        {"points": [list(cheek)], "radius": 0.006}]}})
    kept = [hs["points"][0] for hs in res["params"]["heal"] if hs["by"] == "ai"]
    assert len(kept) == 1 and np.allclose(kept[0], cheek)
    assert any("hair" in x for x in res.get("warnings", []))


def test_an_ai_heal_that_would_move_light_by_an_edge_is_refused():
    """Round 12: AI heals by a light/shade or skin/hair boundary rebuilt lit bumps at the
    shade's level (9369 temple #2, #3: a dark disc with a ring, a mottle of re-placed
    bumps) and pulled hair into the cheek (9390 #24, #32). A heal by an edge that would
    darken its patch out to the rim is left undone (refusing beats a visible patch); a
    small dark mark there, or a bright one, is still healed."""
    from lumora.single.heal import ai_heal_refused

    n = 300
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2
    clean = _skin_patch(n) * (1 - 0.55 / (1 + np.exp(np.clip((xx - c - 6) / 1.5, -50,
                                                             50))))[..., None]
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    # a patch of light (a lit ridge of bumps) on the shade side, most of the hole
    lit_bump = (clean * np.exp(0.7 * np.exp(-d2 / (2 * 14.0 ** 2)))[..., None]).astype(
        np.float32)
    spot = HealSpot(points=[(0.5, 0.5)], radius=19 / n, by="ai")
    assert ai_heal_refused(lit_bump, spot)
    out = heal(lit_bump, [spot])
    assert np.abs(out - lit_bump).max() == 0
    dark_mark = (clean * np.exp(-0.3 * np.exp(-d2 / (2 * 5.0 ** 2)))[..., None]).astype(
        np.float32)
    assert not ai_heal_refused(dark_mark, spot)
    assert np.abs(heal(dark_mark, [spot]) - dark_mark).max() > 0
    # a small bright bump (9369 #0): taking it out changes the middle, not the rim
    small_bump = (clean * np.exp(0.6 * np.exp(-d2 / (2 * 4.0 ** 2)))[..., None]).astype(
        np.float32)
    assert not ai_heal_refused(small_bump, spot)
    # a plain straight edge heals cleanly, so it is not refused
    plain = (_skin_patch(n) * (1 - 0.9 / (1 + np.exp(np.clip((c + 4 - xx) / 1.5, -50, 50))))[
        ..., None]).astype(np.float32)
    assert not ai_heal_refused(plain, spot)


def test_session_measures_what_the_face_keeps(portrait_session):
    """yi 2026-12-28: every "smoother" number needs a "don't lose" pair. A state's metrics
    say how much of the features' definition and the face's modelling it keeps against
    the photo, and warn when a smoothing ran the features together."""
    s, truth = portrait_session
    n = s.tweak({"retouch.skin_refine": 0.9})
    kept = s.measure(n.id)["metrics"]["portrait"]
    assert kept["detail_lost_pct"] < 25 and kept["modelling_lost_pct"] < 20
    assert not any("definition" in c for c in s.measure(n.id)["checks"])
    blur = s.tweak({"local": [{"mask": "face", "presence": {"texture": -1.0, "clarity": -1.0}}]})
    m = s.measure(blur.id)
    assert m["metrics"]["portrait"]["detail_lost_pct"] > 25
    assert any("definition" in c for c in m["checks"])


def test_an_ai_heal_on_a_crease_is_refused():
    """yi 2026-12-29 (9362): a dark oval on the nose wing, the crease beside it paler.
    An AI heal sat on the wing's crease (listed as a doubtful bump "near a shadow's
    edge"); at full size its centre lies in the crease's dark line (0.87 log below the
    skin round it). Healed in place from the ring, the crease's shade moved. A heal on
    a long narrow dark valley that runs through its middle and on out both sides is
    left undone. Real marks are still healed (Mac round on 1ca79ae: ten real marks on
    9390 and 9369, dark dots, bumps, by an edge of light, were refused by a first rule):
    a dark pimple beside the crease, a deep round pit on open skin, a bump by an edge."""
    from lumora.single.heal import ai_heal_refused

    n = 300
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2
    # the crease: a soft dark valley curving through the spot
    dist = np.abs(np.hypot(xx - (c + 40), yy - (c + 10)) - np.hypot(40, 10))
    clean = (_skin_patch(n) * np.exp(-0.7 * np.exp(-dist ** 2 / (2 * 2.5 ** 2)))[..., None]
             ).astype(np.float32)
    on = HealSpot(points=[(0.5, 0.5)], radius=8 / n, by="ai")
    assert float(dist[int(c), int(c)]) < 1.0
    assert ai_heal_refused(clean, on)
    assert np.abs(heal(clean, [on]) - clean).max() == 0
    # a dark round pimple 9 px beside the crease (on its bright side)
    px = c - 9
    d2 = (xx - px) ** 2 + (yy - c) ** 2
    beside = HealSpot(points=[(px / n, 0.5)], radius=6 / n, by="ai")
    pimple = (clean * np.exp(-0.5 * np.exp(-d2 / (2 * 3.0 ** 2)))[..., None]).astype(np.float32)
    assert not ai_heal_refused(pimple, beside)
    # a pit as deep as the crease, round, on open skin by an edge of light
    edge = _skin_patch(n) * (1 - 0.5 / (1 + np.exp(np.clip((xx - c - 12) / 1.5, -50, 50))))[
        ..., None]
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    pit = (edge * np.exp(-0.7 * np.exp(-d2 / (2 * 3.0 ** 2)))[..., None]).astype(np.float32)
    assert not ai_heal_refused(pit, on)


def test_session_names_rebuild_areas_off_the_skin(portrait_session):
    """A skin_rebuild area mostly off the skin mask is left as it is: the session says so
    (e0e73: a brow band across the temple kept the bumps there, with no warning)."""
    s, truth = portrait_session
    lm = truth["landmarks"]
    ex, ey = lm["eye_left"]
    n = s.tweak({"retouch.skin_rebuild": [{"x": ex, "y": ey, "radius": 0.02}]})
    assert any("skin_rebuild" in w and "skin mask" in w for w in n.warnings)
    cheek = lm["nose"][1] + 0.08
    n2 = s.tweak({"retouch.skin_rebuild": [{"x": ex, "y": cheek, "radius": 0.02}]})
    assert not any("skin_rebuild" in w for w in n2.warnings), n2.warnings


@pytest.mark.parametrize("soft", [4.0, 8.0])
def test_an_ai_heal_wider_than_a_mole_on_an_edge_leaves_no_disc(soft):
    """9390 nose bridge (2026 batch): the AI gave a 9 px mole on the soft light/shade edge
    a 12 px heal, grown further to the shade beside it; healed in place, the whole circle
    was evened out, the edge inside it too: a round disc with a darker rim. By an edge an
    AI heal is no wider than the mark, and the edge round it stays as it was."""
    n = 300
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2
    tilt = (xx - c) * 0.93 - (yy - c) * 0.37  # across the edge
    clean = _skin_patch(n) * (1 - 0.6 / (1 + np.exp(np.clip(tilt / soft, -50, 50))))[
        ..., None]
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    marked = clean * np.exp(-0.5 * np.exp(-d2 / (2 * 2.5 ** 2)))[..., None]
    out = heal(marked.astype(np.float32), [HealSpot(points=[(0.5, 0.5)], radius=12.4 / n,
                                                    by="ai")])
    lt = cv2.GaussianBlur(np.log(luminance(clean)), (0, 0), 1.5)
    lo = cv2.GaussianBlur(np.log(luminance(out)), (0, 0), 1.5)
    assert np.abs(lo - lt)[d2 <= 3 ** 2].max() < 0.1  # the mole is gone
    assert np.abs(lo - lt)[(d2 > 6 ** 2) & (d2 <= 30 ** 2)].max() < 0.05  # no disc


def _edge_skin(n, soft=4.0):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2
    tilt = (xx - c) * 0.93 - (yy - c) * 0.37
    clean = _skin_patch(n) * (1 - 0.6 / (1 + np.exp(np.clip(tilt / soft, -50, 50))))[
        ..., None]
    return clean, xx - c, yy - c


def test_a_glints_warm_glow_on_an_edge_is_healed_with_it():
    """9369 (2026 batch): a bright glint on the light/shade edge has a warm glow round it;
    a heal cut down to the bright core left the glow as an orange crescent. Only a small
    dark dot is healed at its own size; a glint keeps the AI's reach."""
    n = 300
    clean, dx, dy = _edge_skin(n)
    d2 = dx ** 2 + dy ** 2
    core = 1.2 * np.exp(-d2 / (2 * 3.0 ** 2))
    glow = 0.25 * np.exp(-d2 / (2 * 9.0 ** 2))
    marked = clean * np.exp(np.stack([core + glow, core + 0.4 * glow, core + 0.1 * glow],
                                     -1))
    out = heal(marked.astype(np.float32), [HealSpot(points=[(0.5, 0.5)], radius=14 / n,
                                                    by="ai")])
    rg = lambda x: cv2.GaussianBlur(np.log(x[..., 0] / x[..., 1]), (0, 0), 1.5)  # noqa: E731
    assert np.abs(rg(out) - rg(clean))[d2 <= 14 ** 2].max() < 0.04


def test_only_a_small_round_dark_dot_by_an_edge_is_healed_at_its_size():
    """9362 (2026 batch): an AI heal on a bright hair strand by the light/shade edge was
    cut down to the strand's width and copied along it: the middle went, a bright stub
    stayed. A strand, a dark line and a faint stain keep the AI's reach; a dot is sized
    to itself."""
    from lumora.single.heal import _small_dark_dot

    n = 300
    clean, dx, dy = _edge_skin(n)
    along = dx * 0.37 + dy * 0.93
    across = dx * 0.93 - dy * 0.37
    d2 = dx ** 2 + dy ** 2
    spot = HealSpot(points=[(0.5, 0.5)], radius=12 / n, by="ai")

    def shape(depth):
        img = (clean * np.exp(depth)[..., None]).astype(np.float32)
        return _small_dark_dot(img, spot, int(round(12 * 1.2)))

    line = np.exp(-across ** 2 / (2 * 1.2 ** 2)) * (np.abs(along) < 12)
    assert shape(0.35 * line) is None  # a bright strand
    assert shape(-0.35 * line) is None  # a dark strand
    assert shape(-0.06 * np.exp(-d2 / (2 * 6.0 ** 2))) is None  # a faint stain
    size = shape(-0.5 * np.exp(-d2 / (2 * 2.5 ** 2)))
    assert size is not None and 4 <= size <= 9


def test_heals_and_rebuild_areas_on_an_edge_of_light_are_named():
    """2026 batch: round prints by an edge of light (9390 nose bridge, 9369 cheek, e0e73
    temple) went unseen, and no measure tells them from good heals (190 heals measured).
    The heals and rebuild areas that lie on an edge are named for a closer look; on flat
    skin nothing is."""
    from lumora.core.params import SkinRebuildArea
    from lumora.single.heal import ai_heal_by_an_edge
    from lumora.single.retouch.skin_rebuild import rebuild_by_an_edge

    n = 300
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2
    flat = _skin_patch(n)
    edge = flat * (1 - 0.6 / (1 + np.exp(np.clip((xx - c) / 4.0, -50, 50))))[..., None]
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    spot = HealSpot(points=[(0.5, 0.5)], radius=12 / n, by="ai")
    mark = np.exp(-0.5 * np.exp(-d2 / (2 * 2.5 ** 2)))[..., None]
    assert ai_heal_by_an_edge((edge * mark).astype(np.float32), spot) is not None
    assert ai_heal_by_an_edge((flat * mark).astype(np.float32), spot) is None
    area = SkinRebuildArea(x=0.5, y=0.5, radius=15 / n)
    assert rebuild_by_an_edge(edge, [area]) == [True]
    assert rebuild_by_an_edge(flat, [area]) == [False]


def test_session_asks_for_a_close_look_at_heals_on_an_edge(portrait_session, monkeypatch):
    """... and the session names them as places to look at, largest first: heals inside
    a rebuild area go with it and heals that overlap go together (9369: 24 on the edge,
    16 named, and three faint rims hid in "8 more" inside the first rebuild area), at
    most EDGE_LOOK_MAX places, numbered as in the heals view."""
    import lumora.single.heal as heal_mod
    import lumora.single.retouch.skin_rebuild as rebuild_mod
    from lumora.ai.session.repair_checks import EDGE_LOOK_MAX

    s, truth = portrait_session
    w = s.frame().data.shape[1]
    monkeypatch.setattr(heal_mod, "ai_heal_by_an_edge", lambda img, hs: 4)
    monkeypatch.setattr(rebuild_mod, "rebuild_by_an_edge", lambda img, areas: [False])
    apart = [{"points": [[0.20 + 0.02 * i, 0.5]], "radius": 0.002, "by": "ai"}
             for i in range(EDGE_LOOK_MAX + 1)]
    pair = [{"points": [[0.5, 0.3]], "radius": 0.002, "by": "ai"},
            {"points": [[0.5 + 3 / w, 0.3]], "radius": 0.002, "by": "ai"}]
    inside = [{"points": [[0.6, 0.7]], "radius": 0.002, "by": "ai"}]
    n = s.tweak({"heal": apart + pair + inside, "retouch.skin_rebuild": [
        {"x": 0.6, "y": 0.7, "radius": 0.03}]})
    look = [x for x in n.warnings if x.startswith("look closely")]
    assert len(look) == 1, n.warnings
    k = len(apart)
    first = look[0].split(": ", 1)[1]
    assert first.startswith(f"skin_rebuild (0.6000, 0.7000) with heals {k + 3}")
    assert f"(heals {k + 1}, {k + 2})" in look[0]  # the pair is one place
    assert "and 3 more" in look[0]  # 1 area + 1 pair + 17 apart = 19 places, 16 named


def test_a_heal_where_rebuild_areas_overlap_is_named_once(portrait_session, monkeypatch):
    """9369 (Mac): heal 22 sat where two rebuild areas overlap and was named under both; it
    goes with the nearest area only."""
    import lumora.single.heal as heal_mod
    import lumora.single.retouch.skin_rebuild as rebuild_mod

    s, _ = portrait_session
    monkeypatch.setattr(heal_mod, "ai_heal_by_an_edge", lambda img, hs: 4)
    monkeypatch.setattr(rebuild_mod, "rebuild_by_an_edge", lambda img, areas: [False] * len(areas))
    n = s.tweak({"heal": [{"points": [[0.62, 0.7]], "radius": 0.002, "by": "ai"}],
                 "retouch.skin_rebuild": [{"x": 0.6, "y": 0.7, "radius": 0.03},
                                          {"x": 0.63, "y": 0.7, "radius": 0.02}]})
    look = next(x for x in n.warnings if x.startswith("look closely"))
    assert look.count("heals 1") == 1, look
    assert "skin_rebuild (0.6300, 0.7000) with heals 1" in look
