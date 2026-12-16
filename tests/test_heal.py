"""Issue #126: heal/remove spots and strokes, and sensor dust detection."""

import numpy as np
import pytest

from lumora.core.params import EditParams
from lumora.single.render import render
from tests.synthetic import detail_scene

try:  # the API does not exist before #126; each test then fails (strict xfail)
    from lumora.single.heal import HealSpot, detect_sensor_dust
except ImportError:
    pass

pytestmark = pytest.mark.xfail(strict=True, reason="#126 not implemented yet")

H, W = 128, 160
SPOTS = [(0.3, 0.4), (0.7, 0.6)]
R = 0.04  # radius, fraction of width


def _dust(img: np.ndarray, spots, r_px: float, depth: float = 0.35) -> np.ndarray:
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    out = img.copy()
    for x, y in spots:
        d2 = (xx - x * img.shape[1]) ** 2 + (yy - y * img.shape[0]) ** 2
        out *= (1 - depth * np.exp(-d2 / (2 * (r_px / 2) ** 2)))[..., None]
    return out


def _hf(x: np.ndarray) -> float:
    import cv2

    y = x.mean(axis=2)
    return float(np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.0)).mean())


def test_heal_spots_match_surroundings():
    clean = detail_scene(H, W)
    img = _dust(clean, SPOTS, R * W)
    p = EditParams(heal=[HealSpot(points=[s], radius=R) for s in SPOTS])
    out = render(img, p)
    for x, y in SPOTS:
        cx, cy, r = int(x * W), int(y * H), int(R * W)
        spot = out[cy - r // 2: cy + r // 2, cx - r // 2: cx + r // 2]
        ring = np.concatenate([out[cy - 2 * r: cy - r, cx - r: cx + r].reshape(-1, 3),
                               out[cy + r: cy + 2 * r, cx - r: cx + r].reshape(-1, 3)])
        assert abs(spot.mean() - ring.mean()) < 0.02 * ring.mean() + 0.02 * clean.mean()
        ref = clean[cy - r // 2: cy + r // 2, cx - r // 2: cx + r // 2]
        assert 0.5 * _hf(ref) < _hf(spot) < 1.5 * _hf(ref)  # texture, not a smudge


def test_stroke_removes_a_wire():
    clean = detail_scene(H, W)
    img = clean.copy()
    img[60:62, 20:140] *= 0.3
    p = EditParams(heal=[HealSpot(type="stroke", points=[(20 / W, 61 / H), (140 / W, 61 / H)],
                                  radius=4 / W)])
    out = render(img, p)
    assert abs(out[60:62, 30:130].mean() - clean[56:66, 30:130].mean()) < 0.03


def test_sensor_dust_found_in_every_frame_not_noise():
    rng = np.random.default_rng(5)
    frames = []
    for i in range(5):
        f = _dust(detail_scene(H, W, seed=i + 10), SPOTS, R * W, depth=0.25)
        for _ in range(3):  # random one-off dark specks
            x, y = rng.uniform(0.1, 0.9, 2)
            f = _dust(f, [(x, y)], R * W, depth=0.4)
        frames.append(f)
    found = detect_sensor_dust(frames)
    assert len(found) == len(SPOTS)
    for x, y in SPOTS:
        assert any(abs(s.points[0][0] - x) < 0.02 and abs(s.points[0][1] - y) < 0.02
                   for s in found)


def test_empty_heal_is_bit_exact_and_tiles_agree():
    img = _dust(detail_scene(H, W), SPOTS, R * W)
    assert EditParams().heal == []
    assert np.array_equal(render(img, EditParams(heal=[])), render(img, EditParams()))
    p = EditParams(heal=[HealSpot(points=[s], radius=R) for s in SPOTS])
    assert np.abs(render(img, p, tile=0) - render(img, p, tile=48)).max() <= 1e-3
