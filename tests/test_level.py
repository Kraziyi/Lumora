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


@pytest.mark.parametrize("deg", [-1.5, -0.7, 0.7, 1.5])
def test_small_tilts_survive_noise(deg):
    """A nearly level line is a staircase of whole pixels; its angle and confidence must not
    depend on which steps the line search happens to pick up."""
    img = tilt(seascape(), deg)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        noisy = np.clip(img + rng.normal(0, 1e-4, img.shape), 0, None).astype(np.float32)
        res = estimate_level(noisy)
        assert res["source"] == "horizon" and res["confidence"] > 0.8
        assert res["rotate_deg"] == pytest.approx(deg, abs=0.1)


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


def railing(deg, h=400, w=600, posts=False, lines=6):
    """A level scene with parallel handrail / stair edges at DEG degrees, no horizon (#180)."""
    img = np.full((h, w, 3), 0.25, np.float32)
    t = np.tan(np.radians(deg))
    for i in range(lines):
        y0 = 0.25 * h + i * 0.13 * h
        cv2.line(img, (-10, int(y0 - t * w / 2)), (w + 10, int(y0 + t * w / 2)),
                 (0.05,) * 3, 5, cv2.LINE_AA)
    if posts:
        for x in range(60, w, 130):
            cv2.line(img, (x, 0), (x, h), (0.6,) * 3, 5, cv2.LINE_AA)
    return img


@pytest.mark.parametrize("deg", [8.0, 12.0, -15.0, 30.0])
@pytest.mark.parametrize("posts", [False, True])
def test_railing_diagonals_are_not_a_tilted_horizon(deg, posts):
    from lumora.ai.framing import RULE_MIN_CONFIDENCE

    res = estimate_level(railing(deg, posts=posts))
    assert abs(res["rotate_deg"]) < 1.0 or res["confidence"] < min(RULE_MIN_CONFIDENCE, 0.3)


@pytest.mark.parametrize("posts", [False, True])
def test_railings_give_no_tilt_warning(posts):
    from lumora.ai.checks import geometry_metrics
    from lumora.core.io import to_display

    m = geometry_metrics(to_display(railing(10.0, posts=posts)))
    assert m.get("tilt_deg", 0.0) < 1.0


def test_level_verticals_outvote_a_disagreeing_diagonal():
    """One long diagonal (a hillside, a single handrail) against true verticals."""
    res = estimate_level(railing(9.0, posts=True, lines=1))
    assert abs(res["rotate_deg"]) < 1.0 or res["confidence"] < 0.3


@pytest.mark.parametrize("size", [(400, 600), (401, 601), (333, 500)])
def test_any_image_size_is_measured(size):
    res = estimate_level(tilt(seascape(*size), 2.0))
    assert res["rotate_deg"] == pytest.approx(2.0, abs=0.2)


def test_a_sloping_shore_alone_is_not_a_horizon():
    """A lake shore running at 16 degrees was reported as tilt (real photo, 2026-12-22)."""
    yy, xx = np.mgrid[0:400, 0:600].astype(np.float32)
    img = np.full((400, 600, 3), 0.3, np.float32)
    img[yy > 180 + np.tan(np.radians(14)) * (xx - 300)] = 0.05
    assert estimate_level(img)["confidence"] < 0.3
    img[:] = 0.3
    img[yy > 180 + np.tan(np.radians(3)) * (xx - 300)] = 0.05
    assert estimate_level(img)["confidence"] > 0.5
