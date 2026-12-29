"""Portrait workflow fixes from the real-photo test: face mask on profiles (#179), why there
are no portrait masks (#183.1), exposure for the skin (#183.2)."""

import numpy as np
import pytest

from lumora.core.color import luminance, srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.masks.portrait import Face, portrait_masks
from tests.synthetic import portrait_scene


def _col(r, g, b):
    return srgb_to_work(srgb_to_linear(np.array([[[r, g, b]]], np.float32)))[0, 0]


def profile_scene(n=400):
    """A head in profile (facing image left) against a bright flat sky, with the landmarks
    a detector gives for it: both eyes close together, the far one near the visible
    cheek, the nose at the front."""
    rng = np.random.default_rng(3)
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n
    img = np.empty((n, n, 3), np.float32)
    img[:] = _col(0.75, 0.82, 0.95)
    head = ((xx - 0.5) / 0.12) ** 2 + ((yy - 0.45) / 0.16) ** 2 <= 1
    nose = ((xx - 0.375) / 0.02) ** 2 + ((yy - 0.47) / 0.03) ** 2 <= 1
    neck = (np.abs(xx - 0.52) < 0.06) & (yy > 0.55) & (yy < 0.8)
    hair = head & (((xx - 0.53) / 0.11) ** 2 + ((yy - 0.38) / 0.12) ** 2 <= 1) & (xx > 0.47)
    skin = (head | nose | neck) & ~hair
    img[skin] = _col(0.86, 0.66, 0.54)
    img[hair] = _col(0.18, 0.12, 0.08)
    eye = ((xx - 0.405) / 0.012) ** 2 + ((yy - 0.42) / 0.006) ** 2 <= 1
    img[eye] = _col(0.3, 0.2, 0.15)
    img *= rng.normal(1, 0.01, (n, n, 1)).astype(np.float32)
    marks = {"eye_left": (0.4, 0.42), "eye_right": (0.455, 0.42), "nose": (0.38, 0.47),
             "mouth_left": (0.4, 0.53), "mouth_right": (0.43, 0.53)}
    return img, {"head": head | nose | neck, "landmarks": marks}


def _dilate(m, px):
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


# ---- #179 -------------------------------------------------------------------------------

def test_face_mask_stays_on_a_profile_head():
    img, truth = profile_scene()
    face = Face.from_landmarks(truth["landmarks"])
    m = portrait_masks(img, [face])
    outside = ~_dilate(truth["head"], 3)
    assert float(m["face"][outside].mean()) < 0.02
    assert float(m["face"][outside].max()) < 0.3
    # and still covers the visible face
    front = truth["head"] & (np.mgrid[0:400, 0:400][1] < 0.46 * 400)
    assert float(m["face"][front].mean()) > 0.5


def test_local_light_on_the_face_does_not_spill_into_the_sky():
    from lumora.core.params import EditParams, LocalAdjustment, ToneParams
    from lumora.single.render import render

    img, truth = profile_scene()
    face = Face.from_landmarks(truth["landmarks"])
    masks = portrait_masks(img, [face])
    p = EditParams(local=[LocalAdjustment(mask="face", tone=ToneParams(exposure_ev=1.0))])
    base = render(img, EditParams(), masks=masks)
    out = render(img, p, masks=masks)
    sky = _dilate(truth["head"], 25) & ~_dilate(truth["head"], 3)  # just around the head
    assert abs(float(luminance(out)[sky].mean() / luminance(base)[sky].mean()) - 1) < 0.005


def test_frontal_face_mask_unchanged_in_substance():
    img, truth = portrait_scene(320, 320)
    m = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    f = truth["face"]
    assert float(m["face"][f].mean()) > 0.75
    assert float(m["face"][truth["background"]].mean()) < 0.01


# ---- #183.1 -------------------------------------------------------------------------------

def test_compute_masks_says_why_there_are_no_faces(tmp_path, monkeypatch):
    from lumora.masks import portrait
    from lumora.masks.semantic import compute_masks

    img, truth = portrait_scene(200, 200)
    monkeypatch.setattr(portrait, "yunet_path", lambda: tmp_path / "missing.onnx")
    ms = compute_masks(img, ["face", "skin"])
    assert ms.face_detection["ran"] is False and "models: true" in ms.face_detection["reason"]
    ms = compute_masks(img, ["face"], backend="rule")
    assert ms.face_detection["ran"] is False and "off" in ms.face_detection["reason"]
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path: [])
    ms = compute_masks(img, ["face"])
    assert ms.face_detection == {"ran": True, "by": "model", "found": 0,
                                 "reason": "no face found"}
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    ms = compute_masks(img, ["face"])
    assert ms.face_detection["found"] == 1 and "face" in ms.masks


def test_measure_portrait_tone_tool_gives_the_reason(tmp_path, monkeypatch):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, _ = portrait_scene(200, 200)
    src = tmp_path / "p.tif"
    write_tiff16(img, src)
    monkeypatch.setattr(portrait, "yunet_path", lambda: tmp_path / "missing.onnx")
    out = run_tool("measure_portrait_tone", {"input_path": str(src)})
    assert out["portrait"] is None and "models: true" in out["reason"]


# ---- #183.2 -------------------------------------------------------------------------------

def _dark_face_on_bright():
    img, truth = portrait_scene(320, 320)
    img = img.copy()
    img[truth["background"]] *= 3.0  # bright window behind
    img[truth["skin"] | truth["face"]] *= 0.25  # face in shade
    return img, truth


def test_auto_tone_exposes_for_the_skin():
    from lumora.single.grading import auto_tone

    img, truth = _dark_face_on_bright()
    scene = auto_tone(img).tone.exposure_ev
    skin = truth["skin"].astype(np.float32)
    ev = auto_tone(img, skin=skin).tone.exposure_ev
    zone = 5 + np.log2(np.median(luminance(img)[truth["skin"]]) * 2 ** ev / 0.18)
    assert 5.0 <= zone <= 6.5
    assert ev > scene + 0.5
    # no skin given: as before
    assert auto_tone(img, skin=None) == auto_tone(img)


def test_auto_tone_lets_the_background_go_bright_on_portraits():
    """Real-photo finding (2026-12-21): on backlit portraits the root pulled highlights for
    the bright sky, which turned a near-white sky grey. With a face, only the person's own
    highlights decide the highlight pull; a bright background may go to white."""
    from lumora.single.grading import auto_tone

    img, truth = _dark_face_on_bright()
    skin = truth["skin"].astype(np.float32)
    t = auto_tone(img, skin=skin).tone
    sky = np.percentile(luminance(img)[truth["background"]], 50) * 2 ** t.exposure_ev
    assert sky > 0.9  # exposed for the face, the window goes past white
    assert t.highlights > -0.05  # and is left bright, not pulled grey


def test_auto_tone_still_protects_clipping_skin():
    from lumora.single.grading import auto_tone

    img, truth = portrait_scene(320, 320, hotspot=True)
    img = img.copy()
    hot = truth["skin"] & (luminance(img) > 0.9)
    img[hot] *= 2.5  # a strong shine on the forehead
    skin = truth["skin"].astype(np.float32)
    t = auto_tone(img, skin=skin).tone
    zone_hi = np.percentile(luminance(img)[truth["skin"]], 99.5) * 2 ** t.exposure_ev
    assert zone_hi > 0.9
    assert t.highlights < -0.2


def test_session_root_is_exposed_for_the_face(tmp_path, monkeypatch):
    from lumora.ai.session import EditSession
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, truth = _dark_face_on_bright()
    src = tmp_path / "backlit.tif"
    write_tiff16(img, src)
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    s = EditSession.open(src)
    root = s._ensure_root()
    ev = root.params.tone.exposure_ev
    zone = 5 + np.log2(np.median(luminance(img)[truth["skin"]]) * 2 ** ev / 0.18)
    assert 5.0 <= zone <= 6.5
    assert "skin" in root.label


@pytest.mark.parametrize("n", [256])
def test_session_root_without_faces_is_unchanged(tmp_path, n):
    from lumora.ai.session import EditSession
    from lumora.core.io import write_tiff16
    from lumora.core.params import EditParams
    from lumora.single.grading import auto_tone, merge_auto_tone

    img, _ = _dark_face_on_bright()
    src = tmp_path / "x.tif"
    write_tiff16(img, src)
    s = EditSession.open(src)
    assert s._ensure_root().params == merge_auto_tone(EditParams(), auto_tone(s.frame().data))


# ---- #136: skin colour --------------------------------------------------------------------

def _cast(img, truth, r=1.0, g=1.0, b=1.0):
    out = img.copy()
    out *= np.array([r, g, b], np.float32)
    return out


def test_measure_skin_reads_the_lean():
    from lumora.single.portrait_tone import measure_portrait_tone, measure_skin

    img, truth = portrait_scene(240, 240)
    skin = truth["skin"].astype(np.float32)
    assert measure_skin(img, skin)["lean"] is None
    assert measure_skin(_cast(img, truth, 0.85, 1.15, 0.95), skin)["lean"] == "green"
    assert measure_skin(_cast(img, truth, 1.1, 0.82, 1.05), skin)["lean"] == "magenta"
    masks = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    m = measure_portrait_tone(_cast(img, truth, 0.85, 1.15, 0.95), masks)
    assert m["skin_colour"]["lean"] == "green"
    assert any("leans green" in w for w in m["warnings"])


def _lab_hue(x, m):
    from lumora.core.color import rgb_to_lab

    lab = rgb_to_lab(x[m][None])[0]
    return float(np.degrees(np.arctan2(np.median(lab[:, 2]), np.median(lab[:, 1]))))


@pytest.mark.parametrize("with_mask", [True, False])
def test_protect_skin_keeps_skin_hue_under_strong_hsl(with_mask):
    from lumora.core.params import EditParams, HSLBand, HSLParams, ProtectParams
    from lumora.single.render import render

    img, truth = portrait_scene(240, 240)
    masks = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])]) if with_mask \
        else None
    look = HSLParams(red=HSLBand(hue=1.0, saturation=0.6), orange=HSLBand(hue=1.0),
                     blue=HSLBand(hue=1.0))
    base = render(img, EditParams(), masks=masks)
    free = render(img, EditParams(hsl=look), masks=masks)
    kept = render(img, EditParams(hsl=look, protect=ProtectParams(skin=1.0)), masks=masks)
    core = truth["skin"] & ~_dilate(~truth["skin"], 3)
    assert abs(_lab_hue(free, core) - _lab_hue(base, core)) > 5  # the look does move skin
    assert abs(_lab_hue(kept, core) - _lab_hue(base, core)) < 2
    bg = truth["background"]
    assert abs(_lab_hue(kept, bg) - _lab_hue(free, bg)) < 0.5  # backdrop changes as usual
    assert abs(_lab_hue(free, bg) - _lab_hue(base, bg)) > 5


def test_sync_matches_skin_colour_across_a_set(tmp_path, monkeypatch):
    from lumora.ai.batch import sync
    from lumora.ai.session import EditSession
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, truth = portrait_scene(240, 240)
    casts = [(1, 1, 1), (1.12, 1, 0.85), (0.88, 1, 1.15), (1, 1.1, 1), (1.05, 0.92, 1.05)]
    paths = []
    for i, c in enumerate(casts):
        p = tmp_path / f"p{i}.tif"
        write_tiff16(_cast(img, truth, *c), p)
        paths.append(p)
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    EditSession.open(paths[0]).tweak({"tone.contrast": 0.2})

    def skin_lab(p):
        from lumora.ai.batch import skin_ab

        s = EditSession.open(p)
        return np.array(skin_ab(s, s.current()))

    plain = sync(paths[0], paths[1:])
    spread = max(np.hypot(*(skin_lab(a) - skin_lab(paths[0]))) for a in paths[1:])
    assert spread > 3 and all("skin" not in r for r in plain)
    res = sync(paths[0], paths[1:], match_skin=True)
    assert all(r["skin"]["matched"] for r in res)
    labs = [skin_lab(p) for p in paths]
    worst = max(np.hypot(*(a - b)) for a in labs for b in labs)
    assert worst < 3, worst


def test_eye_cleanup_on_a_profile_leaves_the_sky_alone():
    """Real-photo round 6 (side profile): the hidden eye's landmark sits in the sky in
    front of the nose bridge, and under-eye / eye cleanup painted a pale oval there."""
    from lumora.core.params import EditParams, RetouchParams
    from lumora.single.render import render

    img, truth = profile_scene()
    marks = dict(truth["landmarks"], eye_left=(0.35, 0.42))  # far eye: past the nose bridge
    masks = portrait_masks(img, [Face.from_landmarks(marks)])
    p = EditParams(retouch=RetouchParams(under_eye=1.0, eye_brighten=1.0,
                                         sclera_whitening=1.0, smile_lines=1.0))
    base = render(img, EditParams(), masks=masks)
    out = render(img, p, masks=masks)
    sky = ~_dilate(truth["head"], 3)
    diff = np.abs(np.log(np.maximum(out, 1e-5)) - np.log(np.maximum(base, 1e-5))).max(axis=2)
    assert float(diff[sky].max()) < 0.01
    for k in ("eyes", "brows", "under_eyes", "smile_lines", "nose", "cheekbones", "teeth"):
        assert float(masks[k][sky].max()) < 0.05, k


def test_face_mask_reaches_the_near_temple_of_a_turned_head():
    """Real-photo round 6 (9369): on a head turned to one side the nose sits toward the far
    eye, and the near cheek and temple reach well past an ellipse centred between the eyes;
    the acne there was never searched."""
    n = 400
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n
    img = np.empty((n, n, 3), np.float32)
    img[:] = _col(0.75, 0.82, 0.95)
    head = ((xx - 0.47) / 0.2) ** 2 + ((yy - 0.5) / 0.27) ** 2 <= 1  # wider to the left
    img[head] = _col(0.86, 0.66, 0.54)
    img *= np.random.default_rng(4).normal(1, 0.01, (n, n, 1)).astype(np.float32)
    # eyes 0.1 apart (iod 40 px) at y 0.45, centre 0.5; the nose 0.02 toward the right eye
    marks = {"eye_left": (0.45, 0.45), "eye_right": (0.55, 0.45), "nose": (0.52, 0.52),
             "mouth_left": (0.47, 0.58), "mouth_right": (0.54, 0.58)}
    m = portrait_masks(img, [Face.from_landmarks(marks)])["face"]
    near = (np.abs(xx - (0.5 - 0.12)) < 0.01) & (np.abs(yy - 0.43) < 0.01)  # 1.2 iod left
    far = (np.abs(xx - (0.5 + 0.12)) < 0.01) & (np.abs(yy - 0.43) < 0.01)
    assert float(m[near].mean()) > 0.5
    assert float(m[far].mean()) < 0.2


def _wide_head(n=400, cx=0.5):
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n
    img = np.empty((n, n, 3), np.float32)
    img[:] = _col(0.75, 0.82, 0.95)
    head = ((xx - cx) / 0.3) ** 2 + ((yy - 0.5) / 0.3) ** 2 <= 1  # skin well past the face
    img[head] = _col(0.86, 0.66, 0.54)
    img *= np.random.default_rng(4).normal(1, 0.01, (n, n, 1)).astype(np.float32)
    return img, xx, yy


def _at(m, xx, yy, x, y):
    return float(m[(np.abs(xx - x) < 0.008) & (np.abs(yy - y) < 0.008)].mean())


@pytest.mark.parametrize("turn", [0.0, 0.02])
def test_face_mask_covers_the_whole_temple(turn):
    """Mac round 5 (9369, 6000 px): the face mask faded out across the temple, so the
    bump cluster there got a third of the refine strength and the lit temple almost none.
    The face reaches over both temples, on a frontal face and on the near side of a
    turned one, and still not the ear beside the eyes nor the neck."""
    img, xx, yy = _wide_head()
    # eyes 0.1 apart (iod 40 px) at y 0.45; a turned head's nose sits toward the far eye
    marks = {"eye_left": (0.45, 0.45), "eye_right": (0.55, 0.45),
             "nose": (0.5 + turn, 0.52), "mouth_left": (0.47 + turn / 2, 0.58),
             "mouth_right": (0.53 + turn / 2, 0.58)}
    m = portrait_masks(img, [Face.from_landmarks(marks)])["face"]
    for side in (-1, 1):  # the temples: beside the brow's tail, 1 iod out, above the eyes
        assert _at(m, xx, yy, 0.5 + side * 0.1, 0.43) > 0.8, side
        assert _at(m, xx, yy, 0.5 + side * 0.1, 0.405) > 0.8, side
    # the ear: 1.6 iod out at the eyes (on a turned head the near ear sits further out)
    if not turn:
        assert _at(m, xx, yy, 0.5 - 0.16, 0.48) < 0.1
    assert _at(m, xx, yy, 0.5 + 0.16, 0.48) < 0.1
    assert _at(m, xx, yy, 0.5, 0.78) < 0.1  # the neck


def test_sunlit_near_temple_of_a_turned_head_is_skin():
    """yi 2026-12-29 (9369): the temple's acne was still obvious after the refined
    cleanup. The near temple of the turned head lies inside the face mask but out of the
    skin mask: only a little brighter than the sampled skin (under a stop) and partly
    toward white in the sun, it was neither the skin's colour nor lit enough to count as
    lit skin, and it lay past the zone where lit skin is looked for. Every retouch step
    works on the skin mask, so nothing evened it. It is skin; the ear beside it and the
    backdrop are not."""
    img, xx, yy = _wide_head()
    turn = 0.02
    marks = {"eye_left": (0.45, 0.45), "eye_right": (0.55, 0.45),
             "nose": (0.5 + turn, 0.52), "mouth_left": (0.47 + turn / 2, 0.58),
             "mouth_right": (0.53 + turn / 2, 0.58)}
    lit = (xx < 0.5 - 0.09) & (((xx - 0.5) / 0.3) ** 2 + ((yy - 0.5) / 0.3) ** 2 <= 1)
    grey = luminance(img)[..., None]
    sun = np.where(lit[..., None], 1.75 * (0.65 * img + 0.35 * grey), img)  # +0.8 stop
    masks = portrait_masks(sun.astype(np.float32), [Face.from_landmarks(marks)])
    for x, y in ((0.37, 0.42), (0.38, 0.40), (0.38, 0.45)):  # 1.2-1.3 iod out
        assert _at(masks["face"], xx, yy, x, y) > 0.5, (x, y)
        assert _at(masks["skin"], xx, yy, x, y) > 0.6, (x, y)
    assert _at(masks["skin"], xx, yy, 0.12, 0.2) < 0.05  # the backdrop
