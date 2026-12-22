"""Denoise, deblur and sharpen a bird apart from its background (issue #120)."""

import cv2
import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb
from lumora.core.params import DeblurParams, DetailParams, EditParams, LocalAdjustment
from lumora.cull.measure import focus_map
from lumora.single.deblur import MAX_LENGTH, deblur, measure_motion, motion_kernel
from lumora.single.detail import apply_detail
from lumora.single.render import render
from tests.synthetic import bird_scene


def _disp(img):
    return linear_to_srgb(np.clip(luminance(img), 0, 1)).astype(np.float32)


def _local(mask, **detail):
    return LocalAdjustment(mask=mask, detail=DetailParams(**detail))


def _masks(truth):
    ex, ey, er = truth["eye"]
    yy, xx = np.mgrid[:truth["bird"].shape[0], :truth["bird"].shape[1]]
    return {"bird": truth["bird"], "background": 1 - truth["bird"],
            "bird_eye": (np.hypot(xx - ex, yy - ey) < 1.5 * er).astype(np.float32)}


@pytest.fixture(scope="module")
def noisy_bird():
    img, truth = bird_scene()
    img = cv2.GaussianBlur(img, (0, 0), 0.9)
    img = img + np.random.default_rng(2).normal(0, 0.004, img.shape)
    return np.clip(img, 0, None).astype(np.float32), _masks(truth), truth


def _fine(y, on):
    return float(np.std((y - cv2.GaussianBlur(y, (0, 0), 1.5))[on]))


def test_sharpening_the_bird_sharpens_all_of_it_and_no_noise(noisy_bird):
    img, masks, truth = noisy_bird
    before = _disp(img)
    after = _disp(render(img, EditParams(local=[_local("bird", sharpen_amount=0.8)]), masks))
    back = cv2.erode(1 - truth["bird"], np.ones((25, 25))) > 0.99
    assert _fine(after, back) <= 1.05 * _fine(before, back)
    body = cv2.erode(truth["body"], np.ones((15, 15))) > 0.99
    h, w = body.shape
    rows = 0
    for y in range(0, h - 47, 48):
        for x in range(0, w - 47, 48):
            t = np.s_[y:y + 48, x:x + 48]
            if body[t].all():
                rows += 1
                assert _fine(after[t], body[t]) > 1.1 * _fine(before[t], body[t])
    assert rows >= 6


def test_sharpening_only_the_eye_leaves_the_body_alone(noisy_bird):
    img, masks, truth = noisy_bird
    after = render(img, EditParams(local=[_local("bird_eye", sharpen_amount=1.0)]), masks)
    far = (truth["body"] > 0.5) & (masks["bird_eye"] == 0)
    np.testing.assert_allclose(after[far], render(img, EditParams(), masks)[far], atol=1e-5)


@pytest.mark.parametrize("radius", [0.5, 1.0, 3.0])
@pytest.mark.parametrize("sigma", [0.6, 1.5])
def test_no_halo_at_full_strength(radius, sigma):
    y = np.full((80, 120), 0.25, np.float32)
    y[:, 60:] = 0.7
    from lumora.core.image import srgb_to_linear

    lin = srgb_to_linear(cv2.GaussianBlur(y, (0, 0), sigma)).astype(np.float32)
    out = apply_detail(np.repeat(lin[..., None], 3, 2),
                       DetailParams(sharpen_amount=1.5, sharpen_radius=radius))
    d = _disp(out)
    assert d.max() <= 0.7 + 0.08 * 0.45 and d.min() >= 0.25 - 0.08 * 0.45


def test_background_denoise_keeps_the_feathers(noisy_bird):
    img, masks, truth = noisy_bird
    flat = np.where(truth["bird"][..., None] > 0, img, 0.05
                    + np.random.default_rng(3).normal(0, 0.004, img.shape)).astype(np.float32)
    p = EditParams(local=[_local("background", noise_luminance=0.9, noise_color=0.6),
                          _local("bird", noise_luminance=0.05)])
    a, b = _disp(flat), _disp(render(flat, p, masks))
    back = cv2.erode(1 - truth["bird"], np.ones((25, 25))) > 0.99
    body = cv2.erode(truth["body"], np.ones((9, 9))) > 0.99
    assert _fine(b, back) <= 0.5 * _fine(a, back)
    assert _fine(b, body) ** 2 >= 0.8 * _fine(a, body) ** 2


# ---- movement ------------------------------------------------------------------------------------

def _plumage(h=360, w=540, seed=0):
    """Feather-like texture of several sizes, with an outline."""
    rng = np.random.default_rng(seed)
    tex = sum(cv2.GaussianBlur(rng.normal(0, 1, (h, w)), (0, 0), s) * s * k
              for s, k in ((0.8, 1.0), (2.0, 1.2), (6.0, 1.5)))
    yy, xx = np.mgrid[:h, :w]
    m = np.clip(20 * (1 - np.hypot((xx - w / 2) / (0.4 * w), (yy - h / 2) / (0.38 * h))), 0, 1)
    y = m * 0.25 * np.clip(1 + 0.55 * tex, 0.1, 3) + (1 - m) * 0.06
    return np.repeat(y[..., None], 3, 2).astype(np.float32), m.astype(np.float32)


def _moved(img, length, deg):
    out = cv2.filter2D(img, -1, motion_kernel(length, deg), borderType=cv2.BORDER_REFLECT)
    noise = np.random.default_rng(5).normal(0, 0.0015, img.shape)
    return np.clip(out + noise, 0, None).astype(np.float32)


@pytest.mark.parametrize("length,deg", [(6, 30), (9, 0), (14, 120)])
def test_measures_length_and_direction(length, deg):
    img, m = _plumage()
    got = measure_motion(_disp(_moved(img, length, deg)), m)
    assert abs(got.length_px - length) <= 0.2 * length
    assert abs((got.deg - deg + 90) % 180 - 90) <= 12


def _psnr(a, b, on):
    return -10 * np.log10(np.mean((_disp(a) - _disp(b))[on] ** 2))


def test_deblur_brings_the_feathers_back():
    img, m = _plumage()
    soft = _moved(img, 9, 0)
    k = measure_motion(_disp(soft), m)
    out = deblur(soft, m, k.length_px, k.deg)
    assert _psnr(out, img, m > 0.5) >= _psnr(soft, img, m > 0.5) + 2
    assert np.array_equal(out[m == 0], soft[m == 0])


def test_a_wrong_kernel_does_little_harm():
    img, m = _plumage()
    out = deblur(img, m, 20, 45)
    assert _psnr(out, img, m > 0.5) > 25


def test_session_measures_the_movement_and_refuses_a_long_one(tmp_path, monkeypatch):
    from lumora.ai.session import EditSession
    from lumora.core.io import write_output

    img, m = _plumage()
    for length, ok in ((9, True), (32, False)):
        p = tmp_path / f"b{length}.png"
        write_output(_moved(img, length, 0), p)
        s = EditSession.open(p)
        monkeypatch.setattr(s, "masks", lambda: {"bird": m})
        root = s._ensure_root()
        params = root.params.model_copy(update={"deblur": DeblurParams(amount=0.7)})
        n = s.add_node("ai", params=params, by="test", parent=root.id, label="x")
        d = n.params.deblur
        if ok:
            assert d.amount == 0.7 and d.length * 540 == pytest.approx(9, abs=2)
        else:
            assert d.amount == 0 and any("rejected" in w for w in n.warnings)
    assert MAX_LENGTH == 25


def test_a_plan_sets_only_the_strength():
    from lumora.ai.plan import EditPlan, apply_plan

    p, warnings = apply_plan(EditParams(), EditPlan(adjustments={
        "deblur": {"amount": 0.6, "length": 0.04, "mask": "sky"}}))
    assert p.deblur == DeblurParams(amount=0.6) and len(warnings) == 2


def test_defaults_change_nothing(noisy_bird):
    img, masks, _ = noisy_bird
    assert np.array_equal(render(img, EditParams(), masks), render(img, EditParams()))
    assert focus_map(_disp(img))[0].max() > 0
