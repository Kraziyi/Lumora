"""Tilt measurement from the horizon and from vertical lines."""

import cv2
import numpy as np
import pytest

from lumora.single.level import estimate_level


def seascape(h=400, w=600, horizon=0.55, seed=0):
    rng = np.random.default_rng(seed)
    yy = np.mgrid[0:h, 0:w][0].astype(np.float32) / h
    sky = 0.25 + 0.3 * (1 - yy)
    sea = 0.05 + 0.03 * rng.normal(size=(h, w)).astype(np.float32)
    img = np.where(yy < horizon, sky, cv2.GaussianBlur(sea, (0, 0), 1.0))
    return np.repeat(img[..., None], 3, axis=2).astype(np.float32)


def buildings(h=400, w=600, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 0.3, np.float32)
    for _ in range(12):
        x = int(rng.uniform(0, w - 40))
        bw = int(rng.uniform(15, 40))
        top = int(rng.uniform(0.05 * h, 0.4 * h))
        c = float(rng.uniform(0.02, 0.15))
        cv2.rectangle(img, (x, top), (x + bw, h), (c, c, c), -1)
    return img


def tilt(img, deg_clockwise):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -deg_clockwise, 1.25)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


@pytest.mark.parametrize("deg", [-4.0, -1.5, 0.0, 2.0, 3.0, 6.0])
def test_horizon_tilt_is_measured(deg):
    res = estimate_level(tilt(seascape(), deg))
    assert res["source"] == "horizon"
    assert res["rotate_deg"] == pytest.approx(deg, abs=0.2)
    assert res["confidence"] > 0.5
    assert res["horizon_y"] == pytest.approx(0.55, abs=0.1)


@pytest.mark.parametrize("deg", [-3.0, 2.5])
def test_vertical_lines_are_measured(deg):
    res = estimate_level(tilt(buildings(), deg))
    assert res["verticals_deg"] == pytest.approx(deg, abs=0.3)


def test_correction_levels_the_image_with_apply_geometry():
    from lumora.core.params import GeometryParams
    from lumora.single.lens import apply_geometry

    tilted = tilt(seascape(), 3.0)
    fixed = apply_geometry(tilted, GeometryParams(rotate_deg=estimate_level(tilted)["rotate_deg"]))
    assert abs(estimate_level(fixed)["rotate_deg"]) < 0.3


def test_no_lines_no_answer():
    flat = np.full((200, 300, 3), 0.2, np.float32)
    res = estimate_level(flat)
    assert res["source"] is None and res["rotate_deg"] == 0.0 and res["confidence"] == 0.0
