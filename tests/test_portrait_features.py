"""Commercial portrait cleanup beyond blemishes: stray hairs, dark circles, teeth, eyes,
body skin (light, colour and healing only; nothing reshaped)."""

import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.core.params import EditParams, RetouchParams
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.blemish import detect_blemishes
from lumora.single.heal import heal
from lumora.single.render import render
from lumora.single.stray_hair import detect_stray_hairs
from tests.synthetic import portrait_scene

SIDE = 640


def _scene(**kw):
    img, truth = portrait_scene(SIDE, SIDE, **kw)
    face = Face.from_landmarks(truth["landmarks"])
    return img, truth, [face], portrait_masks(img, [face])


def _strand_mask(truth, width=2):
    import cv2

    m = np.zeros((SIDE, SIDE), np.uint8)
    for curve in truth["hairs"]:
        pts = np.array([[x * SIDE, y * SIDE] for x, y in curve], np.int32)
        cv2.polylines(m, [pts], False, 1, 1 + 2 * width)
    return m > 0


# ---- stray hairs -----------------------------------------------------------------------

def test_finds_stray_hairs_over_backdrop_and_skin():
    img, truth, faces, masks = _scene(stray_hairs=6, pores=0.04)
    res = detect_stray_hairs(img, masks, faces, 0.5)
    near = _strand_mask(truth, 3)
    for st in res.strokes:  # every stroke follows a planted strand
        assert st.by == "hair" and st.type == "stroke"
        on = [near[int(y * SIDE), int(x * SIDE)] for x, y in st.points]
        assert np.mean(on) > 0.8
    covered = 0
    for curve in truth["hairs"]:
        pts = np.array(curve)
        hit = any(min(np.hypot(*(pts - np.array(p)).T)) * SIDE < 4 for st in res.strokes
                  for p in st.points)
        covered += hit
    assert covered >= 5, f"{covered} of 6 strands found"


@pytest.mark.parametrize("kw", [dict(pores=0.04, wrinkle=True, blemishes=8),
                                dict(pores=0.04, blotches=0.15), dict(open_mouth=True)])
def test_no_strands_on_clean_portraits(kw):
    img, _truth, faces, masks = _scene(**kw)
    assert detect_stray_hairs(img, masks, faces, 0.8).strokes == []


def test_healing_strands_removes_them():
    img, truth, faces, masks = _scene(stray_hairs=6, pores=0.04)
    res = detect_stray_hairs(img, masks, faces, 0.5)
    out = heal(img, res.strokes)
    line = _strand_mask(truth, 0) & ~truth["skin"] & truth["background"]
    import cv2

    y0 = np.log(luminance(img) + 1e-6)
    y1 = np.log(luminance(out) + 1e-6)
    bg = cv2.medianBlur(y0.astype(np.float32), 5)
    before = float(np.median((bg - y0)[line]))
    after = float(np.median((bg - y1)[line]))
    assert before > 0.1 and after < 0.3 * before


# ---- body skin -------------------------------------------------------------------------

def test_body_skin_blemishes_are_found_at_the_face_scale():
    img, truth, faces, masks = _scene(pores=0.04)
    # an arm of skin over the shirt, with three spots
    arm = np.zeros((SIDE, SIDE), bool)
    arm[300:630, 10:80] = True  # beside the face's region
    skin_rgb = np.median(img[truth["skin"]], axis=0)
    img[arm] = skin_rgb
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    spots = [(45, 380), (42, 470), (48, 560)]
    for x, y in spots:
        bump = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.6 ** 2))
        img *= (1 - 0.3 * bump * arm)[..., None]
    masks = dict(masks, skin=np.maximum(masks["skin"], arm.astype(np.float32)),
                 person=np.maximum(masks["person"], arm.astype(np.float32)))
    res = detect_blemishes(img, masks, faces, 0.5, include_body=True)
    body = [b for b in res.found if b.face == -1]
    for x, y in spots:
        assert any(np.hypot(b.x * SIDE - x, b.y * SIDE - y) < 5 for b in body)
    assert all(b.face >= 0 for b in detect_blemishes(img, masks, faces, 0.5).found)


# ---- dark circles, teeth, eyes ---------------------------------------------------------

def _p(**kw):
    return EditParams(retouch=RetouchParams(**kw))


def test_defaults_are_identity():
    img, _t, _f, masks = _scene(under_eye=0.3, open_mouth=True)
    assert np.array_equal(render(img, EditParams(), masks=masks), render(img, _p(
        under_eye=0, teeth_whitening=0, eye_brighten=0), masks=masks))


def test_under_eye_softens_dark_circles_not_the_rest():
    img, truth, _f, masks = _scene(under_eye=0.3, pores=0.03)
    base = render(img, EditParams(), masks=masks)
    out = render(img, _p(under_eye=1.0), masks=masks)
    circ = truth["under_eye"]
    cheek = truth["skin"] & ~circ & ~(np.asarray(masks["under_eyes"]) > 0.05)

    def gap(x):
        y = np.log(luminance(x) + 1e-6)
        return float(np.median(y[cheek]) - np.median(y[circ]))

    assert gap(base) > 0.15
    assert gap(out) < 0.5 * gap(base)
    assert gap(out) > 0.1 * gap(base)  # softened, not painted out
    # the blue cast goes too: R/B under the eyes moves toward the cheeks'
    rb = lambda x, m: float(np.median(np.log(x[m][:, 0] / x[m][:, 2])))  # noqa: E731
    assert abs(rb(out, circ) - rb(out, cheek)) < 0.6 * abs(rb(base, circ) - rb(base, cheek))
    far = truth["background"] | (truth["skin"] & ~(np.asarray(masks["under_eyes"]) > 0.01))
    assert np.abs(out[far] - base[far]).max() < 1e-3
    # texture kept: fine detail under the eyes unchanged in strength
    import cv2

    def fine(x):
        y = np.log(luminance(x) + 1e-6).astype(np.float32)
        return float(np.std((y - cv2.GaussianBlur(y, (0, 0), 1.5))[circ]))

    assert fine(out) == pytest.approx(fine(base), rel=0.15)


def test_under_eye_tiled_matches_whole():
    img, _t, _f, masks = _scene(under_eye=0.3)
    p = _p(under_eye=0.7)
    a = render(img, p, masks=masks, tile=0)
    b = render(img, p, masks=masks, tile=160)
    assert np.abs(a - b).max() < 2e-3


def test_teeth_whitening_takes_out_yellow_only_on_teeth():
    img, truth, _f, masks = _scene(open_mouth=True)
    base = render(img, EditParams(), masks=masks)
    out = render(img, _p(teeth_whitening=1.0), masks=masks)
    t = truth["teeth"]

    def yellow(x):
        return float(np.median(x[t][:, :2].mean(1) / x[t][:, 2]))

    assert yellow(out) - 1 < 0.5 * (yellow(base) - 1)
    assert np.median(luminance(out)[t]) > np.median(luminance(base)[t])
    lips = truth["lips"] & ~(np.asarray(masks["teeth"]) > 0.05)
    assert np.abs(out[lips] - base[lips]).max() < 0.02


def test_eye_brighten_lifts_the_iris_not_the_whites():
    img, truth, _f, masks = _scene()
    base = render(img, EditParams(), masks=masks)
    out = render(img, _p(eye_brighten=1.0), masks=masks)
    eyes = truth["eyes"]
    y0, y1 = luminance(base), luminance(out)
    iris = eyes & (y0 < 0.1)
    white = eyes & (y0 > 0.5)
    assert np.median(y1[iris] / y0[iris]) > 1.15
    assert np.median(y1[white] / y0[white]) == pytest.approx(1.0, abs=0.02)
    assert np.allclose(out[truth["background"]], base[truth["background"]])


def test_missing_masks_warn_and_skip():
    img, _t, _f, _m = _scene()
    with pytest.warns(UserWarning, match="under_eye"):
        out = render(img, _p(under_eye=0.5, teeth_whitening=0.5, eye_brighten=0.5))
    assert np.array_equal(out, render(img, EditParams()))


# ---- through the plan whitelist and an edit session --------------------------------------

def test_plan_can_set_the_new_retouch_fields():
    from lumora.ai.plan import EditPlan, apply_plan

    new, warnings = apply_plan(EditParams(), EditPlan.model_validate({"adjustments": {
        "retouch": {"under_eye": 0.5, "teeth_whitening": 0.4, "eye_brighten": 0.3,
                    "stray_hair_removal": 0.5}}}))
    r = new.retouch
    assert (r.under_eye, r.teeth_whitening, r.eye_brighten, r.stray_hair_removal) == (
        0.5, 0.4, 0.3, 0.5)
    assert not warnings


def test_session_heals_stray_hairs_and_blemishes_independently(tmp_path, monkeypatch):
    from lumora.ai.session import EditSession
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, truth = portrait_scene(SIDE, SIDE, stray_hairs=4, blemishes=6, pores=0.04)
    src = tmp_path / "p.tif"
    write_tiff16(img, src)
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    s = EditSession.open(src)
    n1 = s.tweak({"retouch.stray_hair_removal": 0.5})
    hairs = [h for h in n1.params.heal if h.by == "hair"]
    assert len(hairs) >= 3 and not [h for h in n1.params.heal if h.by == "blemish"]
    n2 = s.tweak({"retouch.blemish_removal": 0.5})
    assert [h for h in n2.params.heal if h.by == "hair"] == hairs
    # a spot with a strand across its rim is left alone (round 4, 9393); the rest heal
    import cv2

    clear = cv2.distanceTransform(1 - _strand_mask(truth, 0).astype(np.uint8),
                                  cv2.DIST_L2, 5)
    far = [b for b in truth["blemishes"] if clear[int(b[1] * SIDE), int(b[0] * SIDE)]
           > 0.15 * 0.2 * SIDE]
    assert len([h for h in n2.params.heal if h.by == "blemish"]) >= len(far) - 1 >= 3
    n3 = s.tweak({"retouch.stray_hair_removal": 0})
    assert not [h for h in n3.params.heal if h.by == "hair"]
    assert [h for h in n3.params.heal if h.by == "blemish"] == [
        h for h in n2.params.heal if h.by == "blemish"]


# ---- nasolabial folds (yi 2026-12-22: folds, acne marks, texture matter most) ----------

def test_smile_lines_fade_but_stay():
    """The fold's shadow is lifted toward the cheek beside it, never erased (an erased fold
    looks fake and changes the expression); the crease line and pores keep their detail;
    the rest of the face does not move. Natural (0.4) fades less than commercial (0.9)."""
    import cv2

    img, truth, _f, masks = _scene(smile_lines=0.35, pores=0.03)
    assert "smile_lines" in masks
    fold = truth["smile_lines"]
    near = cv2.dilate(fold.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    cheek = truth["skin"] & near & ~(cv2.dilate(fold.astype(np.uint8),
                                                np.ones((11, 11), np.uint8)) > 0)
    base = render(img, EditParams(), masks=masks)

    def gap(x):
        y = np.log(luminance(x) + 1e-6)
        return float(np.median(y[cheek]) - np.median(y[fold]))

    def fine(x):
        y = np.log(luminance(x) + 1e-6).astype(np.float32)
        return float(np.std((y - cv2.GaussianBlur(y, (0, 0), 1.5))[fold]))

    g0 = gap(base)
    assert g0 > 0.15
    natural = render(img, _p(smile_lines=0.4), masks=masks)
    commercial = render(img, _p(smile_lines=0.9), masks=masks)
    assert g0 > gap(natural) > gap(commercial) > 0.15 * g0
    assert gap(natural) < 0.8 * g0 and gap(commercial) < 0.5 * g0
    for out in (natural, commercial):
        assert fine(out) == pytest.approx(fine(base), rel=0.2)
    far = truth["background"] | (truth["skin"] & ~(np.asarray(masks["smile_lines"]) > 0.01))
    assert np.abs(commercial[far] - base[far]).max() < 1e-3


def test_smile_lines_tiled_matches_whole():
    img, _t, _f, masks = _scene(smile_lines=0.35)
    p = _p(smile_lines=0.9)
    a = render(img, p, masks=masks, tile=0)
    b = render(img, p, masks=masks, tile=160)
    assert np.abs(a - b).max() < 2e-3
