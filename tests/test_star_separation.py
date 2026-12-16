"""Star separation (issue #65): split a night-sky image into a starless layer and a star
layer, grade the starless layer, and add the stars back with their own controls."""

from __future__ import annotations

import cv2
import numpy as np

from lumora.ai.plan import EditPlan, apply_plan
from lumora.core.params import EditParams
from lumora.single.render import render
from lumora.single.stars import separate_stars

STAR_COLORS = [(1.0, 0.75, 0.55), (0.6, 0.8, 1.0), (1.0, 1.0, 1.0), (1.0, 0.9, 0.7)]


def coloured_field(h: int = 160, w: int = 160, n: int = 70, fwhm: float = 2.5,
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Gaussian stars of several colours on a smooth red nebula.

    Returns (image, nebula, stars, [(cy, cx, colour)])."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    neb_l = 0.03 + 0.05 * np.exp(-(((yy - h * 0.5) / (h * 0.3)) ** 2
                                   + ((xx - w * 0.45) / (w * 0.35)) ** 2))
    nebula = neb_l[..., None] * np.array([1.0, 0.35, 0.4], np.float32)
    stars = np.zeros((h, w, 3), np.float32)
    sigma = fwhm / 2.355
    where = []
    for i in range(n):
        cy, cx = rng.uniform(6, h - 6), rng.uniform(6, w - 6)
        amp = rng.uniform(0.1, 0.8)
        col = np.array(STAR_COLORS[i % len(STAR_COLORS)], np.float32)
        g = amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
        stars += g[..., None] * col
        where.append((cy, cx, col))
    noise = rng.normal(0, 0.0005, (h, w, 1)).astype(np.float32)
    img = np.clip(nebula + stars + noise, 0, None).astype(np.float32)
    return img, nebula.astype(np.float32), stars, where


def _hue(rgb: np.ndarray) -> float:
    hsv = cv2.cvtColor(np.clip(rgb, 0, 1).reshape(1, 1, 3).astype(np.float32),
                       cv2.COLOR_RGB2HSV)
    return float(hsv[0, 0, 0])


def _hue_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def test_layers_add_back_to_the_input():
    img, *_ = coloured_field()
    starless, stars = separate_stars(img)
    assert starless.shape == img.shape and stars.shape == img.shape
    assert starless.dtype == np.float32 and stars.dtype == np.float32
    assert np.max(np.abs(starless + stars - img)) < 1e-4
    assert starless.min() >= 0 and stars.min() >= 0


def test_layers_hold_their_own_light():
    img, nebula, stars_true, _ = coloured_field()
    starless, stars = separate_stars(img)
    star_flux = float(stars_true.sum())
    left = float(np.clip(starless - nebula, 0, None).sum())
    assert left < 0.05 * star_flux, left / star_flux
    # nebula light that ended up in the star layer
    leaked = float(np.clip(stars - stars_true, 0, None).sum())
    assert leaked < 0.02 * float(nebula.sum()), leaked / float(nebula.sum())


def _star_colour(img: np.ndarray, y: int, x: int) -> np.ndarray:
    """Star core minus the local sky (median of a ring 6-8 px around it)."""
    yy, xx = np.mgrid[y - 8:y + 9, x - 8:x + 9]
    ring = (np.hypot(yy - y, xx - x) >= 6) & (np.hypot(yy - y, xx - x) <= 8)
    sky = np.median(img[y - 8:y + 9, x - 8:x + 9][ring], axis=0)
    return np.clip(img[y, x] - sky, 1e-6, None)


def _star_hues(out: np.ndarray, ref: np.ndarray, where) -> list[float]:
    diffs = []
    for cy, cx, col in where:
        y, x = int(round(cy)), int(round(cx))
        if not (8 <= y < ref.shape[0] - 8 and 8 <= x < ref.shape[1] - 8):
            continue
        b = _star_colour(ref, y, x)
        if b.max() < 0.25 or np.ptp(col) < 0.2:  # bright, coloured star cores only
            continue
        a = _star_colour(out, y, x)
        diffs.append(_hue_diff(_hue(a / a.max()), _hue(b / b.max())))
    return diffs


def test_strong_red_saturation_keeps_star_colour_only_with_separation():
    img, _, _, where = coloured_field()
    grade = {"color": {"saturation": 0.8},
             "hsl": {"red": {"saturation": 1.0, "hue": 0.3},
                     "orange": {"saturation": 1.0}}}
    sep = render(img, EditParams.model_validate({**grade, "stars": {"separate": True}}))
    plain = render(img, EditParams.model_validate(grade))
    d_sep = _star_hues(sep, img, where)
    d_plain = _star_hues(plain, img, where)
    assert len(d_sep) >= 10
    assert max(d_sep) < 5.0, max(d_sep)
    assert max(d_plain) > 5.0  # without separation the stars take on the nebula grade


def test_separation_off_is_todays_output():
    img, *_ = coloured_field()
    grade = {"color": {"saturation": 0.5}, "tone": {"contrast": 0.3}}
    a = render(img, EditParams.model_validate(grade))
    b = render(img, EditParams.model_validate({**grade, "stars": {"separate": False,
                                                                   "brightness": 0.5}}))
    assert np.array_equal(a, b)


def test_tone_only_edit_is_the_same_with_and_without_separation():
    img, *_ = coloured_field()
    grade = {"tone": {"contrast": 0.4, "shadows": 0.3}, "curve": {"master": [[0, 0],
                                                                            [0.5, 0.6],
                                                                            [1, 1]]}}
    a = render(img, EditParams.model_validate(grade))
    b = render(img, EditParams.model_validate({**grade, "stars": {"separate": True}}))
    assert np.max(np.abs(a - b)) < 1e-4


def test_star_controls_act_on_stars_only():
    img, nebula, _, where = coloured_field()
    base = render(img, EditParams.model_validate({"stars": {"separate": True}}))
    assert np.max(np.abs(base - img)) < 1e-4
    dim = render(img, EditParams.model_validate({"stars": {"separate": True,
                                                            "reduction": 0.6}}))
    bright = render(img, EditParams.model_validate({"stars": {"separate": True,
                                                               "brightness": 1.0}}))
    _, stars = separate_stars(img)
    far = stars.max(axis=2) < 1e-6  # pixels with no star light
    assert np.allclose(dim[far], img[far], atol=1e-6)
    assert np.allclose(bright[far], img[far], atol=1e-6)
    cy, cx, _ = max(where, key=lambda s: img[int(round(s[0])), int(round(s[1]))].sum())
    y, x = int(round(cy)), int(round(cx))
    assert dim[y, x].sum() < img[y, x].sum() < bright[y, x].sum()
    grey = render(img, EditParams.model_validate({"stars": {"separate": True,
                                                             "saturation": -1.0}}))
    st = grey - (img - stars)
    assert np.max(np.abs(st - st.mean(axis=2, keepdims=True))) < 0.02


def test_tiled_separation_matches_one_tile():
    img, *_ = coloured_field(200, 260)
    p = EditParams.model_validate({"stars": {"separate": True, "saturation": 0.5},
                                   "color": {"saturation": 0.6},
                                   "presence": {"clarity": 0.4}})
    whole = render(img, p, tile=0)
    tiled = render(img, p, tile=64)
    assert np.max(np.abs(whole - tiled)) < 1e-4


def test_a_grading_plan_may_turn_separation_on():
    plan = EditPlan(adjustments={"stars": {"separate": True, "reduction": 5.0},
                                 "hsl": {"red": {"saturation": 0.6}}})
    params, warnings = apply_plan(EditParams(), plan)
    assert params.stars.separate is True
    assert params.stars.reduction == 0.9
    assert any("stars.reduction" in w for w in warnings)
