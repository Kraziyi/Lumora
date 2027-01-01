"""yi 2026-12-29 (IMG_9477): the pores should be pressed further, as commercial retouching
does, but the nose kept its light, shade and edges. skin_refine evens only skin rougher
than the face's own, so a face coarse all over kept its pores; the Mac's stack of skin
locals took the nose's modelling with them. retouch.pore_refine presses the pore band
only; retouch.skin_grain lays a fine, even grain on the skin only."""

import cv2
import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.core.params import EditParams, RetouchParams
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.portrait_tone import portrait_kept
from lumora.single.render import render
from lumora.single.retouch.pore_refine import KEEP, PORE
from tests.synthetic import portrait_scene

N = 1024


def _scene():
    """Coarse pores all over the skin (dark holes and bright glints), a nose with a
    soft-edged shaded side and a highlight on its tip."""
    img, truth = portrait_scene(N, N, light_ev=0.0)
    lm = truth["landmarks"]
    iod = (lm["eye_right"][0] - lm["eye_left"][0]) * N
    rng = np.random.default_rng(9)
    pores = cv2.GaussianBlur(rng.normal(0, 1, (N, N)).astype(np.float32), (0, 0), 1.2)
    pores *= 0.09 / pores.std()
    pores += rng.normal(0, 0.02, (N, N)).astype(np.float32)  # the skin's finest grain
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    nx, ny = lm["nose"][0] * N, lm["nose"][1] * N
    top = lm["eye_left"][1] * N + 0.15 * iod
    ridge = ((yy > top) & (yy < ny)).astype(np.float32)
    side = 1 / (1 + np.exp(-(xx - nx - 0.06 * iod) / 2.5)) * (xx < nx + 0.3 * iod)
    tip = np.exp(-((xx - nx) ** 2 + (yy - ny + 0.05 * iod) ** 2) / (2 * (0.05 * iod) ** 2))
    relief = (pores - 0.45 * side * ridge + 0.4 * tip) * truth["skin"]
    img = (img * np.exp(relief)[..., None]).astype(np.float32)
    masks = portrait_masks(img, [Face.from_landmarks(lm)])
    cheek = np.hypot(xx - lm["eye_left"][0] * N, yy - lm["eye_left"][1] * N - 0.6 * iod) \
        < 0.15 * iod
    nose = dict(nx=nx, ny=ny, iod=iod, tip=tip > 0.5, around=(tip > 0.05) & (tip < 0.2))
    return img, truth, masks, cheek & truth["skin"], nose


def _ly(x):
    return np.log2(np.maximum(luminance(x), 1e-6))


def _band(y, lo, hi):
    return cv2.GaussianBlur(y, (0, 0), max(0.4, lo)) - cv2.GaussianBlur(y, (0, 0), hi)


def _fs(masks):
    return float(np.sqrt((masks["face"] > 0.5).sum()))


def test_default_is_identity():
    img, _, masks, *_ = _scene()
    assert RetouchParams().pore_refine == 0 and RetouchParams().skin_grain == 0
    np.testing.assert_array_equal(
        render(img, EditParams(retouch={"pore_refine": 0.0, "skin_grain": 0.0}), masks=masks),
        render(img, EditParams(), masks=masks))


def test_pores_are_pressed_and_the_fine_grain_kept():
    img, _, masks, cheek, _ = _scene()
    fs = _fs(masks)
    base = render(img, EditParams(), masks=masks)
    out = render(img, EditParams(retouch={"pore_refine": 1.0}), masks=masks)
    y0, y1 = _ly(base), _ly(out)
    p0, p1 = (_band(y, max(1.0, KEEP * fs), PORE * fs)[cheek].std() for y in (y0, y1))
    f0, f1 = ((y - cv2.GaussianBlur(y, (0, 0), 0.5))[cheek].std() for y in (y0, y1))
    assert p1 < 0.6 * p0  # the pores pressed down (the finest grain stays in this band)
    assert f1 > 0.8 * f0  # the finest grain stays: clear, not blurred
    half = render(img, EditParams(retouch={"pore_refine": 0.5}), masks=masks)
    ph = _band(_ly(half), max(1.0, KEEP * fs), PORE * fs)[cheek].std()
    assert p1 < ph < p0


def test_the_nose_keeps_its_light_shade_and_edges():
    """yi: "after the smoothing the nose's light, shade and edges are gone"."""
    img, _, masks, _, nose = _scene()
    base = render(img, EditParams(), masks=masks)
    out = render(img, EditParams(retouch={"pore_refine": 1.0}), masks=masks)
    kept = portrait_kept(base, out, masks)
    assert kept["modelling_lost_pct"] < 5
    y0, y1 = (cv2.GaussianBlur(_ly(x), (0, 0), 3) for x in (base, out))
    hl0 = y0[nose["tip"]].mean() - y0[nose["around"]].mean()
    hl1 = y1[nose["tip"]].mean() - y1[nose["around"]].mean()
    assert hl1 > 0.95 * hl0  # the tip's highlight
    nx, ny, iod = nose["nx"], nose["ny"], nose["iod"]
    rows = slice(int(ny - 0.4 * iod), int(ny - 0.2 * iod))
    lit, dark = int(nx - 0.05 * iod), int(nx + 0.17 * iod)

    def step(y):
        return float(y[rows, lit - 2:lit + 3].mean() - y[rows, dark - 2:dark + 3].mean())
    assert step(y1) > 0.95 * step(y0)  # its shaded side
    # ... and the edge itself stays as steep
    e0, e1 = (np.abs(np.diff(y[rows, lit:dark], axis=1)).max(axis=1).mean() for y in (y0, y1))
    assert e1 > 0.9 * e0


def test_grain_is_fine_and_only_on_the_skin():
    img, truth, masks, cheek, _ = _scene()
    base = render(img, EditParams(), masks=masks)
    out = render(img, EditParams(retouch={"skin_grain": 1.0}), masks=masks)
    d = _ly(out) - _ly(base)
    off = ~cv2.dilate(truth["skin"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    assert np.abs(d[off]).max() < 1e-4
    assert 0.01 < d[cheek].std() < 0.03
    assert abs(float(d[cheek].mean())) < 0.003  # no change of light
    again = render(img, EditParams(retouch={"skin_grain": 1.0}), masks=masks)
    np.testing.assert_array_equal(out, again)


def test_a_model_sets_pores_through_the_plan():
    from lumora.ai.plan import EditPlan, apply_plan

    plan = EditPlan.model_validate({"adjustments": {"retouch": {"pore_refine": 0.6,
                                                                "skin_grain": 2}}})
    params, _ = apply_plan(EditParams(), plan)
    assert params.retouch.pore_refine == pytest.approx(0.6)
    assert params.retouch.skin_grain == 1.0


def test_pore_regions_are_apart_from_skin_refine_regions():
    """Mac, 9477: the nose tip's highlight lost 13 % to skin_refine and 2 % to pore_refine;
    with one shared region strength, keeping the tip left the nose's pores."""
    img, _, masks, *_ = _scene()
    both = render(img, EditParams(retouch={"pore_refine": 0.8}), masks=masks)
    other = render(img, EditParams(retouch={"pore_refine": 0.8,
                                            "skin_refine_regions": {"nose": 0.2}}), masks=masks)
    np.testing.assert_array_equal(both, other)  # skin_refine's regions leave pores alone
    low = render(img, EditParams(retouch={"pore_refine": 0.8,
                                          "pore_refine_regions": {"nose": 0.0}}), masks=masks)
    nose = masks["nose"] > 0.5
    base = render(img, EditParams(), masks=masks)
    assert np.abs(_ly(low) - _ly(base))[nose].mean() < 0.3 * np.abs(
        _ly(both) - _ly(base))[nose].mean()
