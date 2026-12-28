"""Issue #154: dodge & burn light sculpting on portraits (light only, never shape)."""

import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.core.params import DodgeBurn, EditParams, RetouchParams
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.portrait_tone import measure_portrait_tone
from lumora.single.render import render
from tests.synthetic import portrait_scene


def _scene(**kw):
    img, truth = portrait_scene(**kw)
    return img, truth, portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])


def _chromaticity(x):
    return x / np.maximum(x.sum(axis=2, keepdims=True), 1e-6)


def test_defaults_bit_identical():
    img, _, masks = _scene()
    assert RetouchParams().micro_dodge_burn == 0 and RetouchParams().dodge_burn == []
    np.testing.assert_array_equal(render(img, EditParams(retouch=RetouchParams()), masks=masks),
                                  render(img, EditParams(), masks=masks))


def test_micro_evens_blotches_and_keeps_texture():
    img, truth, masks = _scene(light_ev=0.0, blotches=0.25, h=320, w=320)
    rng = np.random.default_rng(5)
    img = (img * rng.normal(1, 0.03, img.shape[:2])[..., None]).astype(np.float32)  # pores
    out = render(img, EditParams(retouch={"micro_dodge_burn": 1.0}), masks=masks)
    before = measure_portrait_tone(img, masks)
    after = measure_portrait_tone(out, masks)
    assert after["skin_unevenness_ev"] <= 0.6 * before["skin_unevenness_ev"]
    assert after["skin_texture_ev"] == pytest.approx(before["skin_texture_ev"], rel=0.05)
    # light only: chromaticity unchanged everywhere, nothing outside the skin moves
    np.testing.assert_allclose(_chromaticity(out), _chromaticity(render(img, EditParams(),
                                                                       masks=masks)),
                               atol=1e-4)
    np.testing.assert_allclose(out[truth["background"]], img[truth["background"]], atol=1e-5)


def test_macro_changes_luminance_only_in_its_region_within_cap():
    img, truth, masks = _scene(light_ev=0.0)
    p = EditParams(retouch={"dodge_burn": [{"region": "cheekbones", "ev": 0.4},
                                           {"region": "jaw", "ev": -0.4}]})
    out = render(img, p, masks=masks)
    base = render(img, EditParams(), masks=masks)
    ev = np.log2(np.maximum(luminance(out), 1e-6) / np.maximum(luminance(base), 1e-6))
    assert ev[masks["cheekbones"] > 0.9].mean() == pytest.approx(0.4, abs=0.05)
    assert ev[masks["jaw"] > 0.9].mean() < -0.25
    assert ev.max() <= 0.4 + 1e-3 and ev.min() >= -0.4 - 1e-3
    far = (masks["cheekbones"] < 1e-6) & (masks["jaw"] < 1e-6)
    assert np.abs(ev[far]).max() < 1e-4
    np.testing.assert_allclose(_chromaticity(out), _chromaticity(base), atol=1e-4)


def test_macro_cap():
    with pytest.raises(ValueError):
        DodgeBurn(region="cheekbones", ev=0.8)


def test_macro_side_follows_the_face_axis():
    img, truth, masks = _scene(light_ev=0.0, roll_deg=15)
    p = EditParams(retouch={"dodge_burn": [{"region": "cheekbones", "ev": 0.3,
                                            "side": "left"}]})
    out = render(img, p, masks=masks)
    base = render(img, EditParams(), masks=masks)
    ev = np.log2(np.maximum(luminance(out), 1e-6) / np.maximum(luminance(base), 1e-6))
    lm = truth["landmarks"]
    h, w = img.shape[:2]
    lx, ly = lm["eye_left"][0] * w, lm["eye_left"][1] * h
    rx, ry = lm["eye_right"][0] * w, lm["eye_right"][1] * h
    yy, xx = np.mgrid[0:h, 0:w]
    near_left = (np.hypot(xx - lx, yy - ly) < np.hypot(xx - rx, yy - ry)) & (
        masks["cheekbones"] > 0.9)
    near_right = ~near_left & (masks["cheekbones"] > 0.9)
    assert ev[near_left].mean() > 0.25 and ev[near_right].mean() < 0.05


def test_guard_drops_dodging_on_the_shadow_side():
    from lumora.ai.light_guard import guard_dodge_burn

    metrics = {"key_side": "left", "lighting_ratio_ev": 1.2}
    p = EditParams(retouch={"dodge_burn": [
        {"region": "cheekbones", "ev": 0.3, "side": "left"},
        {"region": "cheekbones", "ev": 0.3, "side": "right"},
        {"region": "cheekbones", "ev": -0.2, "side": "right"},
        {"region": "forehead", "ev": 0.2}]})
    kept, rep = guard_dodge_burn(p, metrics, locks=[])
    sides = [(d.side, d.ev) for d in kept.retouch.dodge_burn]
    assert ("right", 0.3) not in sides
    assert ("left", 0.3) in sides and ("right", -0.2) in sides and ("both", 0.2) in sides
    assert rep and "shadow side" in rep["reason"]
    even = {"key_side": "even", "lighting_ratio_ev": 0.1}
    assert guard_dodge_burn(p, even, locks=[])[1] is None


def test_tiled_matches_whole():
    img, _, masks = _scene(h=300, w=280, light_ev=1.0, blotches=0.2)
    p = EditParams(retouch={"micro_dodge_burn": 0.7, "dodge_burn": [
        {"region": "cheekbones", "ev": 0.3, "side": "left"}, {"region": "under_eyes",
                                                              "ev": 0.2}]})
    np.testing.assert_allclose(render(img, p, masks=masks, tile=64),
                               render(img, p, masks=masks, tile=0), atol=1e-4)


def test_missing_masks_warn_and_skip():
    img, _, _ = _scene()
    p = EditParams(retouch={"micro_dodge_burn": 0.5,
                            "dodge_burn": [{"region": "cheekbones", "ev": 0.3}]})
    with pytest.warns(UserWarning):
        out = render(img, p)
    np.testing.assert_array_equal(out, render(img, EditParams()))


def test_session_drops_shadow_side_dodge_and_renders_retouch(tmp_path, monkeypatch):
    """Through prepare/submit: portrait stats reach the request, retouch renders with the
    session's masks, and a dodge on the shadow side is dropped and reported."""
    import json

    from lumora.ai.edit import prepare_edit, submit_edit
    from lumora.core.io import write_tiff16
    from lumora.masks import portrait

    img, truth = portrait_scene(light_ev=1.5, h=320, w=320)
    src = tmp_path / "portrait.tif"
    write_tiff16(img, src)
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path, *_: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    req = prepare_edit(src)
    meta = json.loads((req / "request.json").read_text(encoding="utf-8"))
    assert {"skin", "cheekbones"} <= set(meta["request"]["available_masks"])
    res = submit_edit(req, {"adjustments": {"retouch": {"dodge_burn": [
        {"region": "cheekbones", "ev": 0.3, "side": "right"},
        {"region": "cheekbones", "ev": 0.2, "side": "left"}]}}}, out=tmp_path / "out.jpg")
    kept = res["params"]["retouch"]["dodge_burn"]
    assert [d["side"] for d in kept] == ["left"]
    assert any("shadow side" in c["reason"] for c in res["clamped"])


def test_micro_keeps_a_hard_edge_of_light():
    """yi 2026-12-28 (9369, commercial): a sunlit half face's light/shade boundary came out
    uneven and harder-shaped. micro evens blotches against a coarse blur of the skin, and
    that blur mixes the lit and the shaded side, so the lit side by the edge was darkened
    and the shaded side lifted, along a band shaped by the mask. The step stays."""
    n = 400
    img, truth, masks = _scene(light_ev=0.0, blotches=0.15, h=n, w=n)
    lm = truth["landmarks"]
    iod = np.hypot(lm["eye_right"][0] - lm["eye_left"][0],
                   lm["eye_right"][1] - lm["eye_left"][1]) * n
    ex = lm["eye_right"][0] * n
    xx = np.mgrid[0:n, 0:n][1].astype(np.float32)
    step = 1 / (1 + np.exp(-(xx - ex) / 1.0))
    img = (img * (1 - 0.6 * step * truth["skin"])[..., None]).astype(np.float32)
    out = render(img, EditParams(retouch={"micro_dodge_burn": 0.45}), masks=masks)
    y0 = np.log2(luminance(img) + 1e-6)
    y1 = np.log2(luminance(out) + 1e-6)
    rows = slice(int(lm["eye_right"][1] * n + 0.4 * iod), int(lm["eye_right"][1] * n
                                                               + 0.7 * iod))
    for d in (0.05, 0.15, 0.3):
        a, b = int(ex - d * iod), int(ex + d * iod)
        assert truth["skin"][rows, a].all() and truth["skin"][rows, b].all()
        s0 = float(np.median(y0[rows, a] - y0[rows, b]))
        s1 = float(np.median(y1[rows, a] - y1[rows, b]))
        assert s1 == pytest.approx(s0, rel=0.1), f"step at +-{d} iod: {s0:.2f} -> {s1:.2f}"


def test_micro_keeps_the_lighting_ratio():
    """Coordinator, round 4 (9390, 9362): commercial and refined lifted the shaded side of
    a softly lit face, so it read flatter than the original. Evening blotches must keep the
    light's fall-off across the face."""
    n = 320
    img, truth, masks = _scene(light_ev=0.0, blotches=0.15, h=n, w=n)
    lm = truth["landmarks"]
    cx = (lm["eye_left"][0] + lm["eye_right"][0]) / 2 * n
    fs = float(np.sqrt(truth["face"].sum()))
    xx = np.mgrid[0:n, 0:n][1].astype(np.float32)
    fall = 1 / (1 + np.exp(-(xx - cx) / (0.06 * fs)))  # the face turning from the light
    img = (img * np.exp2(-1.2 * fall * truth["skin"])[..., None]).astype(np.float32)
    out = render(img, EditParams(retouch={"micro_dodge_burn": 0.45}), masks=masks)
    before = measure_portrait_tone(img, masks)["lighting_ratio_ev"]
    after = measure_portrait_tone(out, masks)["lighting_ratio_ev"]
    assert after == pytest.approx(before, rel=0.05), (before, after)
    # and the fall-off itself: the shaded side next to it is not lifted, the lit side not
    # lowered (columns' median over the skin)
    y0, y1 = np.log2(luminance(img) + 1e-6), np.log2(luminance(out) + 1e-6)
    sk = truth["skin"] & (masks["eyes"] < 0.1) & (masks["brows"] < 0.1)
    for d in (-0.15, -0.08, 0.08, 0.15):
        c = int(cx + d * fs)
        col = sk[:, c - 1:c + 2]
        lift = float(np.median((y1 - y0)[:, c - 1:c + 2][col]))
        assert abs(lift) < 0.04, (d, lift)
