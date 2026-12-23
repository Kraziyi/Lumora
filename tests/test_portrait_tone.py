"""Issue #153: portrait tonal measurements (skin key, lighting ratio, shine, evenness,
subject/background separation), as evidence for the AI and the rule checks."""

import cv2
import numpy as np
import pytest

from lumora.masks.portrait import Face, portrait_masks
from lumora.single.portrait_tone import measure_portrait_tone
from tests.synthetic import portrait_scene


def _measure(**kw):
    img, truth = portrait_scene(**kw)
    masks = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    return measure_portrait_tone(img, masks), img, truth, masks


def test_no_face_no_numbers():
    img, _ = portrait_scene()
    assert measure_portrait_tone(img, {}) is None


def test_lighting_ratio_and_key_side():
    m, *_ = _measure(light_ev=1.5)
    assert m["lighting_ratio_ev"] == pytest.approx(1.5, abs=0.15)
    assert m["key_side"] == "left"
    even, *_ = _measure(light_ev=0.0)
    assert abs(even["lighting_ratio_ev"]) < 0.1 and even["key_side"] == "even"


def test_skin_zone_is_one_stop_per_zone():
    m, img, truth, masks = _measure(light_ev=0.0)
    darker = measure_portrait_tone(img * 0.5, masks)
    assert m["skin_zone"]["p50"] - darker["skin_zone"]["p50"] == pytest.approx(1.0, abs=0.05)
    assert 4 < m["skin_zone"]["p50"] < 8


def test_unevenness_sees_blotches_not_texture():
    flat, *_ = _measure(light_ev=0.0)
    blotchy, *_ = _measure(light_ev=0.0, blotches=0.25)
    assert blotchy["skin_unevenness_ev"] > 3 * max(flat["skin_unevenness_ev"], 0.005)
    img, truth = portrait_scene(light_ev=0.0)
    masks = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    noisy = img * np.random.default_rng(3).normal(1, 0.05, img.shape[:2])[..., None]
    n = measure_portrait_tone(noisy.astype(np.float32), masks)
    assert n["skin_unevenness_ev"] < 2 * max(flat["skin_unevenness_ev"], 0.01)
    assert n["skin_texture_ev"] > 3 * flat["skin_texture_ev"]


def test_shine_share_and_warning():
    m, img, truth, masks = _measure(hotspot=True)
    face_area = float((masks["face"] > 0.5).sum())
    assert m["largest_hotspot_pct_of_face"] == pytest.approx(
        100 * truth["shine"].sum() / face_area, rel=0.15)
    assert any("clipped" in w for w in m["warnings"])
    clean, *_ = _measure()
    assert clean["skin_clipped_pct"] < 0.1 and not clean["warnings"]


def test_separation_from_background():
    m, img, truth, masks = _measure(light_ev=0.0)
    dark_bg = img.copy()
    dark_bg[truth["background"]] *= 0.25
    d = measure_portrait_tone(dark_bg, masks)
    assert d["separation_ev"] - m["separation_ev"] == pytest.approx(2.0, abs=0.2)


def test_preview_size_invariance():
    img, truth = portrait_scene(h=512, w=512, light_ev=1.0, blotches=0.2)
    face = Face.from_landmarks(truth["landmarks"])
    big = measure_portrait_tone(img, portrait_masks(img, [face]))
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    sm = measure_portrait_tone(small, portrait_masks(small, [face]))
    for k in ("lighting_ratio_ev", "skin_unevenness_ev", "separation_ev"):
        assert sm[k] == pytest.approx(big[k], rel=0.1, abs=0.03), k
    assert sm["skin_zone"]["p50"] == pytest.approx(big["skin_zone"]["p50"], abs=0.05)


def test_request_stats_carry_portrait_numbers():
    from lumora.ai.request import build_request
    from lumora.core.params import EditParams

    img, truth = portrait_scene()
    masks = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    req = build_request(img, EditParams(), masks=masks)
    assert "portrait" in req.stats and "lighting_ratio_ev" in req.stats["portrait"]
    plain = build_request(img, EditParams())
    assert "portrait" not in plain.stats


def test_tool_without_detector_weights_reports_no_face(tmp_path, monkeypatch):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, truth = portrait_scene()
    src = tmp_path / "p.tif"
    write_tiff16(img, src)
    monkeypatch.setattr(portrait, "yunet_path", lambda: tmp_path / "missing.onnx")
    out = run_tool("measure_portrait_tone", {"input_path": str(src)})
    assert out["faces"] == 0 and out["portrait"] is None
    assert out["face_detection"]["ran"] is False and out["reason"]  # #183: says why
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    res = run_tool("measure_portrait_tone", {"input_path": str(src)})
    assert res["faces"] == 1 and 4 < res["portrait"]["skin_zone"]["p50"] < 8


def test_skin_colour_ignores_sunglasses_and_a_backlit_rim():
    """Real-photo round 2: sunglasses inside the skin sample read as "leans magenta, hue
    251", and a bright backlit rim as hue 3."""
    from lumora.core.color import srgb_to_work
    from lumora.core.image import srgb_to_linear
    from lumora.single.portrait_tone import measure_skin

    img, truth = portrait_scene(400, 400)
    clean = measure_skin(img, truth["skin"])
    assert clean["lean"] is None
    lm = truth["landmarks"]
    yy, xx = np.mgrid[0:400, 0:400] / 400
    lens = np.zeros((400, 400), bool)
    for k in ("eye_left", "eye_right"):
        lens |= ((xx - lm[k][0]) / 0.09) ** 2 + ((yy - lm[k][1]) / 0.065) ** 2 <= 1
    rim = truth["skin"] & ~(cv2.erode(truth["skin"].astype(np.uint8),
                                      np.ones((41, 41), np.uint8)) > 0)
    img = img.copy()
    img[lens] = srgb_to_work(srgb_to_linear(np.array([[[0.16, 0.08, 0.22]]], np.float32)))[0, 0]
    img[rim] = srgb_to_work(srgb_to_linear(np.array([[[1.0, 0.97, 0.95]]], np.float32)))[0, 0]
    got = measure_skin(img, truth["skin"] | lens)
    assert got["lean"] is None, got
    assert abs(got["hue_deg"] - clean["hue_deg"]) < 5
