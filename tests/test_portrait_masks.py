"""Issues #51 (stage 1) and #158: portrait masks and mask refinement.

Faces come from a detector (YuNet, when its weights are cached) or are given; every mask
below is computed from the face landmarks and the photo's own skin colour, so these tests
inject the synthetic portrait's landmarks and need no model.
"""

import numpy as np
import pytest

from lumora.masks.portrait import (
    PORTRAIT_NAMES,
    Face,
    faces_from_yunet,
    portrait_masks,
)
from lumora.masks.render import rasterize
from lumora.masks.semantic import MASK_NAMES, compute_masks
from lumora.masks.spec import ChannelMask, MaskSpec, NamedMask, RadialGradientMask
from tests.synthetic import landscape_scene, portrait_scene


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def _face(truth: dict) -> Face:
    return Face.from_landmarks(truth["landmarks"], score=1.0, source="given")


def _centroid(m: np.ndarray) -> tuple[float, float]:
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    s = max(float(m.sum()), 1e-6)
    return float((m * xx).sum() / s / w), float((m * yy).sum() / s / h)


def test_portrait_names_are_mask_names():
    assert set(PORTRAIT_NAMES) <= set(MASK_NAMES)
    assert {"face", "skin", "eyes", "brows", "under_eyes", "nose", "lips", "teeth",
            "cheekbones", "jaw", "forehead"} <= set(PORTRAIT_NAMES)


@pytest.mark.parametrize("roll", [0.0, 20.0])
def test_skin_follows_the_face_colour_and_leaves_features_out(roll):
    img, truth = portrait_scene(roll_deg=roll)
    m = portrait_masks(img, [_face(truth)])
    skin = m["skin"]
    assert skin.shape == img.shape[:2] and skin.dtype == np.float32
    assert _iou(skin > 0.5, truth["skin"]) >= 0.85
    for part in ("eyes", "brows", "lips"):
        assert skin[truth[part]].mean() < 0.3, part
    assert skin[truth["background"]].mean() < 0.05


@pytest.mark.parametrize("roll", [0.0, 20.0])
def test_part_masks_sit_on_their_features(roll):
    img, truth = portrait_scene(roll_deg=roll)
    lm = truth["landmarks"]
    m = portrait_masks(img, [_face(truth)])
    for part in ("eyes", "lips", "brows"):
        assert m[part][truth[part]].mean() > 0.8, part
        assert m[part][truth["background"]].max() < 0.05, part
    # under-eyes below the eyes, brows above, along the face's own vertical axis
    a = np.radians(roll)
    down = np.array([-np.sin(a), np.cos(a)])
    eye_mid = (np.array(lm["eye_left"]) + np.array(lm["eye_right"])) / 2
    for part, sign in (("under_eyes", 1), ("brows", -1), ("lips", 1), ("forehead", -1)):
        c = np.array(_centroid(m[part]))
        assert sign * float((c - eye_mid) @ down) > 0.02, part
    assert m["face"][truth["face"]].mean() > 0.8
    for k in PORTRAIT_NAMES:
        assert m[k].min() >= 0 and m[k].max() <= 1, k


def test_teeth_only_when_the_mouth_is_open():
    img, truth = portrait_scene(open_mouth=True)
    m = portrait_masks(img, [_face(truth)])
    assert m["teeth"][truth["teeth"]].mean() > 0.6
    assert m["teeth"][truth["lips"]].mean() < 0.2
    assert m["lips"][truth["teeth"]].mean() < 0.3  # whitening teeth never paints lips
    closed, t2 = portrait_scene(open_mouth=False)
    assert portrait_masks(closed, [_face(t2)])["teeth"].max() < 0.2


def test_no_face_no_portrait_masks():
    img, _ = landscape_scene()
    ms = compute_masks(img, backend="rule")
    assert not set(PORTRAIT_NAMES) & set(ms.masks)
    assert ms.faces == []


def test_compute_masks_with_given_faces():
    img, truth = portrait_scene()
    ms = compute_masks(img, names=["skin", "eyes", "sky"], faces=[_face(truth)])
    assert set(ms.masks) == {"skin", "eyes", "sky"}
    assert ms.decided_by["skin"] == "given"
    assert len(ms.faces) == 1


def test_yunet_rows_become_faces():
    # x, y, w, h, right eye (image left), left eye, nose, right mouth corner, left, score
    row = np.array([[40, 50, 100, 120, 70, 95, 110, 95, 90, 120, 75, 145, 105, 145, 0.93]],
                   np.float32)
    (f,) = faces_from_yunet(row, 200, 250)
    assert f.source == "model" and f.score == pytest.approx(0.93)
    assert f.landmarks["eye_left"] == pytest.approx((70 / 200, 95 / 250))
    assert f.landmarks["mouth_right"] == pytest.approx((105 / 200, 145 / 250))
    assert f.box == pytest.approx((0.2, 0.2, 0.5, 0.48))


def test_local_edit_on_skin_tiled_matches_whole():
    from lumora.core.params import EditParams, LocalAdjustment
    from lumora.single.render import render

    img, truth = portrait_scene(h=300, w=260)
    masks = portrait_masks(img, [_face(truth)])
    p = EditParams(local=[
        LocalAdjustment(mask="skin", tone={"exposure_ev": 0.3}, feather_px=2),
        LocalAdjustment(mask=MaskSpec.of(NamedMask(name="eyes"), grow=0.01),
                        tone={"exposure_ev": 0.2})])
    whole = render(img, p, masks=masks, tile=0)
    tiled = render(img, p, masks=masks, tile=96)
    np.testing.assert_allclose(tiled, whole, atol=1e-4)
    assert whole[truth["skin"]].mean() > img[truth["skin"]].mean()
    import cv2

    far = cv2.erode(truth["background"].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    np.testing.assert_allclose(whole[far], img[far], atol=1e-5)


def test_plan_targets_portrait_masks():
    from lumora.ai.plan import EditPlan, apply_plan
    from lumora.core.params import EditParams

    plan = EditPlan.model_validate({
        "scene": {"genre": "portrait"}, "intent": "brighter eyes",
        "local": [{"target": "eye", "adjustments": {"tone": {"exposure_ev": 0.2}}},
                  {"target": "dark_circles", "adjustments": {"tone": {"shadows": 0.2}}}]})
    params, warnings = apply_plan(EditParams(), plan, {"eyes", "under_eyes", "skin"})
    assert [la.mask for la in params.local] == ["eyes", "under_eyes"]


# ---- #158: channel masks and refinement --------------------------------------------------

def test_red_minus_blue_channel_mask_finds_red_blotches():
    from lumora.core.color import srgb_to_work
    from lumora.core.image import srgb_to_linear

    def col(r, g, b):
        return srgb_to_work(srgb_to_linear(np.array([[[r, g, b]]], np.float32)))[0, 0]

    img = np.empty((64, 64, 3), np.float32)
    img[:] = col(0.86, 0.66, 0.54)
    spots = np.zeros((64, 64), bool)
    for y, x in ((12, 15), (40, 22), (30, 48)):
        yy, xx = np.ogrid[:64, :64]
        spots |= (yy - y) ** 2 + (xx - x) ** 2 <= 16
    img[spots] = col(0.84, 0.5, 0.46)
    m = rasterize(MaskSpec.of(ChannelMask(channel="red", minus="blue", lo=0.36, hi=1.0,
                                          feather=0.02)), img)
    assert _iou(m > 0.5, spots) > 0.8


def test_grow_moves_the_edge_by_whole_pixels():
    img = np.zeros((101, 101, 3), np.float32)
    disc = RadialGradientMask(cx=0.5, cy=0.5, rx=0.2, ry=0.2, feather=0.0)
    base = rasterize(MaskSpec.of(disc), img) > 0.5
    w = img.shape[1]
    for px in (4, -4):
        m = rasterize(MaskSpec.of(disc, grow=px / w), img) > 0.5
        r0 = np.sqrt(base.sum() / np.pi)
        r1 = np.sqrt(m.sum() / np.pi)
        assert r1 - r0 == pytest.approx(px, abs=1.0)


def test_mask_levels():
    img = np.zeros((8, 256, 3), np.float32)
    from lumora.masks.spec import LinearGradientMask

    ramp = LinearGradientMask(x0=0.0, y0=0.5, x1=1.0, y1=0.5)
    raw = rasterize(MaskSpec.of(ramp), img)
    m = rasterize(MaskSpec.of(ramp, levels=(0.2, 0.8, 2.0)), img)
    expect = np.clip((raw - 0.2) / 0.6, 0, 1) ** 2.0
    np.testing.assert_allclose(m, expect, atol=1e-5)


def test_compute_masks_tool_reports_faces(tmp_path, monkeypatch):
    """The detector itself is faked (unit tests load no weights): a cached YuNet file is
    used by default, and its faces turn into portrait masks and the tool's `faces`."""
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, truth = portrait_scene()
    src = tmp_path / "portrait.tif"
    write_tiff16(img, src)
    weights = tmp_path / "yunet.onnx"
    weights.write_bytes(b"fake")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path: [
        Face.from_landmarks(truth["landmarks"], score=0.9, source="model")])
    res = run_tool("compute_masks", {"input_path": str(src), "output_dir": str(tmp_path / "m")})
    assert {"skin", "eyes", "lips", "sky"} <= set(res["masks"])
    assert res["decided_by"]["skin"] == "model"
    assert len(res["faces"]) == 1 and res["faces"][0]["score"] == pytest.approx(0.9)
    # without cached weights: no faces, no portrait masks, no download
    monkeypatch.setattr(portrait, "yunet_path", lambda: tmp_path / "missing.onnx")
    res = run_tool("compute_masks", {"input_path": str(src), "output_dir": str(tmp_path / "n")})
    assert "skin" not in res["masks"] and res["faces"] == []


@pytest.mark.parametrize("roll", [0.0, 20.0])
def test_brow_mask_follows_the_real_brow_to_its_tail(roll):
    """Mac round 5 (9369): the brow mask, an ellipse placed from the eyes, sat below the
    real brow and covered only its inner part, so the faint outer tail was smoothed as
    skin. The mask follows the brow the photo shows: higher, arched, out to the tail."""
    import cv2

    img, truth = portrait_scene(512, 512, roll_deg=roll, brow_arc=True)
    m = portrait_masks(img, [_face(truth)])["brows"]
    brows = truth["brows"]
    assert m[brows].mean() > 0.75
    lab, n = cv2.connectedComponents(brows.astype(np.uint8))[1], 2
    for i in range(1, n + 1):  # each brow, its outer third too
        ys, xs = np.nonzero(lab == i)
        far = np.abs(xs - 256) > np.percentile(np.abs(xs - 256), 70)
        assert m[ys[far], xs[far]].mean() > 0.6, i
    near = cv2.dilate(brows.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    assert m[truth["skin"] & ~near].mean() < 0.01
    assert m[truth["eyes"]].mean() < 0.05


def test_brow_mask_keeps_its_place_without_a_clear_brow():
    """No dark brow to follow (very fair brows, a shade edge across): the mask stays where
    the eyes put it."""
    img, truth = portrait_scene(512, 512, light_ev=1.5)
    m = portrait_masks(img, [_face(truth)])["brows"]
    assert m[truth["brows"]].mean() > 0.8
    assert m[truth["skin"]].mean() < 0.05



@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (-0.5, -0.5)])
def test_brow_tail_does_not_run_up_the_temple(shift):
    """e0e73 (Mac, 2026-12-29): half a pixel of landmark shift at mask size ran the
    fitted brow band past the tail, up across the temple's hair and marks to the
    hairline; cut out of the skin, the marks there were left by skin_rebuild. Past its
    arch a tail only falls toward the eye, so a faint dark streak rising on from it (the
    near side of a turned face, where the search reaches far) is not brow."""
    import cv2

    from lumora.masks import portrait

    h = w = 480
    iod, cx, cy = 100.0, 260.0, 240.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lx, ly = (xx - cx) / iod, (yy - cy) / iod
    ax = np.abs(lx)
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.normal(0, 0.05, (h, w)).astype(np.float32), (0, 0), 1.0)
    half = np.where(ax < 0.5, 0.055, 0.055 - 0.12 * (ax - 0.5))
    brow = (np.abs(ly - (-0.5 + 0.3 * (ax - 0.4) ** 2)) < half) & (ax > 0.12) & (ax < 0.68)
    img -= 0.9 * brow * np.where(ax < 0.5, 1.0, 1.0 - 2.8 * (ax - 0.5))  # the tail fades
    streak = (np.abs(ly - (-0.477 - 0.2 * (ax - 0.68))) < 0.02) & (ax > 0.66) & (lx < 0)
    img = cv2.GaussianBlur(img - 0.3 * streak, (0, 0), 0.7).astype(np.float32)
    f = portrait._Frame(cx + shift[0], cy + shift[1], iod, 1.0, 0.0, (0.25, 0.6), (0, 1.05),
                        0.35, 1.6)
    m = portrait._fit_brows(img, np.ones((h, w), np.float32), f, 0.25)
    assert m is not None and m[brow].mean() > 0.9
    assert m[streak & (ax > 0.85)].mean() < 0.2
    assert (cx - xx)[m > 0.5].max() / iod < 1.0


def _fringe_scene(fringe=True, wrinkles=False):
    """A fringe of hair the skin's own colour over the forehead (IMG_9476, a blond fringe
    lit warm): strands running down the face, from the hairline to just above the
    brows; or (`wrinkles`) a bare forehead with lines running across it."""
    import cv2

    img, truth = portrait_scene(512, 512)
    lm = truth["landmarks"]
    (lx_, ly_), (rx_, ry_) = (np.array(lm[k]) * 512 for k in ("eye_left", "eye_right"))
    iod, cx, cy = rx_ - lx_, (lx_ + rx_) / 2, (ly_ + ry_) / 2
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    lx, ly = (xx - cx) / iod, (yy - cy) / iod
    rng = np.random.default_rng(1)
    if fringe:
        phase = cv2.resize(rng.uniform(0, 6.3, (1, 64)).astype(np.float32), (512, 512),
                           interpolation=cv2.INTER_NEAREST)
        strands = 1 + 0.3 * np.sin(2 * np.pi * xx / 4.0 + phase + 0.3 * np.sin(yy / 23))
        # over the forehead and the crown above it, the colour of the lit skin
        band = (ly < -0.42) & (ly > -1.4) & (np.abs(lx) < 0.95)
        tone = np.median(img[truth["skin"] & (ly > -0.4) & (ly < -0.2)], axis=0)
        img = np.where(band[..., None], tone, img).astype(np.float32)
        band_skin = band & truth["skin"]
    else:
        strands = 1 + 0.15 * np.sin(2 * np.pi * yy / 7.0)  # lines across the forehead
        band = band_skin = (ly < -0.5) & (ly > -0.9) & (np.abs(lx) < 0.6) & truth["skin"]
    if fringe or wrinkles:
        img = np.where(band[..., None], img * strands[..., None], img).astype(np.float32)
    return img, truth, band_skin, ly


def test_a_fringe_the_skin_colour_is_hair_not_skin():
    """IMG_9476 (Mac, 2026-12-29): the blond fringe was 0.9 skin and 0.05 hair, and the
    skin steps blurred it with no warning. Strands running down the face over the
    forehead are hair: out of skin and face, into hair; the skin below stays."""
    img, truth, band, ly = _fringe_scene()
    m = portrait_masks(img, [_face(truth)])
    assert m["skin"][band].mean() < 0.4  # (its lower edge, by the brows, stays soft)
    assert m["face"][band].mean() < 0.45
    assert m["hair"][band].mean() > 0.5
    cheeks = truth["skin"] & (ly > 0.3) & (ly < 0.9) & (truth["eyes"] == 0)
    plain = portrait_masks(portrait_scene(512, 512)[0], [_face(truth)])
    assert m["skin"][cheeks].mean() > plain["skin"][cheeks].mean() - 0.02


def test_a_lined_forehead_stays_skin():
    """Lines across a bare forehead are skin, not a fringe."""
    img, truth, band, _ = _fringe_scene(fringe=False, wrinkles=True)
    plain = portrait_masks(portrait_scene(512, 512)[0], [_face(truth)])
    m = portrait_masks(img, [_face(truth)])
    assert m["skin"][band].mean() > plain["skin"][band].mean() - 0.05
