"""Issue #132: noise reduction and sharpening inside a local adjustment's mask."""

import numpy as np
import pytest

from lumora.core.params import DetailParams, EditParams, LocalAdjustment
from lumora.single.render import render
from tests.synthetic import gradient_sky_scene

pytestmark = pytest.mark.xfail(strict=True, reason="#132 not implemented yet")

H, W = 96, 128


def _sky_mask() -> np.ndarray:
    m = np.zeros((H, W), np.float32)
    m[: H // 2] = 1
    return m


def _noisy() -> np.ndarray:
    img = gradient_sky_scene(H, W)
    rng = np.random.default_rng(1)
    img[: H // 2] *= 1 + rng.normal(0, 0.08, (H // 2, W, 1)).astype(np.float32)
    return np.maximum(img, 0)


def _hf(x: np.ndarray) -> float:
    import cv2

    y = x.mean(axis=2)
    return float(np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.0)).mean())


def test_denoise_only_sky():
    img = _noisy()
    p = EditParams(local=[LocalAdjustment(mask="sky", detail=DetailParams(
        noise_luminance=0.8, noise_color=0.5))])
    out = render(img, p, masks={"sky": _sky_mask()})
    ref = render(img, EditParams())
    sky, ground = slice(4, H // 2 - 6), slice(H // 2 + 6, H - 4)
    assert _hf(out[sky]) < 0.6 * _hf(ref[sky])
    assert abs(_hf(out[ground]) - _hf(ref[ground])) <= 0.01 * _hf(ref[ground])


def test_feathered_edge_has_no_brightness_step():
    rng = np.random.default_rng(2)
    img = np.full((H, W, 3), 0.18, np.float32) * (1 + rng.normal(0, 0.05, (H, W, 1)))
    img = img.astype(np.float32)
    p = EditParams(local=[LocalAdjustment(mask="sky", feather_px=6, detail=DetailParams(
        noise_luminance=1.0, sharpen_amount=0.8))])
    out = render(img, p, masks={"sky": _sky_mask()})
    assert _hf(out[: H // 2 - 10]) < 0.7 * _hf(img[: H // 2 - 10])  # denoise did act
    rows = out.mean(axis=(1, 2))
    assert np.abs(np.diff(rows[H // 2 - 15: H // 2 + 15])).max() < 0.004


def test_identity_local_detail_is_bit_exact_and_tiles_agree():
    img = _noisy()
    masks = {"sky": _sky_mask()}
    plain = render(img, EditParams(), masks=masks)
    la = LocalAdjustment(mask="sky", detail=DetailParams())
    assert la.detail == DetailParams()
    ident = render(img, EditParams(local=[la]), masks=masks)
    assert np.array_equal(plain, ident)
    p = EditParams(local=[LocalAdjustment(mask="sky", feather_px=4, detail=DetailParams(
        noise_luminance=0.6, noise_color=0.4, sharpen_amount=0.7, sharpen_masking=0.3))])
    whole = render(img, p, masks=masks, tile=0)
    tiled = render(img, p, masks=masks, tile=40)
    assert np.abs(whole - tiled).max() <= 1e-3


def test_plan_can_set_local_detail():
    from lumora.ai.plan import EditPlan, apply_plan

    plan = EditPlan.model_validate({"local": [{"target": "sky", "adjustments": {
        "detail": {"noise_luminance": 0.5}}}]})
    params, warnings = apply_plan(EditParams(), plan, {"sky"})
    assert params.local[0].detail.noise_luminance == 0.5
    assert not any("detail" in w for w in warnings)
