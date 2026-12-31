"""Issue #126: heal/remove spots and strokes, and sensor dust detection."""

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.params import EditParams
from lumora.single.heal import HealSpot, detect_sensor_dust, heal
from lumora.single.render import render
from tests.synthetic import detail_scene, gradient_sky_scene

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
        spot, ref = (a[cy - r: cy + r, cx - r: cx + r] for a in (out, clean))
        # within 2% of full scale of what the dust hid (the texture is copied from nearby,
        # so it is not pixel-identical), and still textured rather than smudged
        assert abs(spot.mean() - ref.mean()) < 0.02
        assert abs(img[cy - r: cy + r, cx - r: cx + r].mean() - ref.mean()) > 0.015  # was off
        assert 0.5 * _hf(ref) < _hf(spot) < 1.5 * _hf(ref)


def test_stroke_removes_a_wire():
    clean = detail_scene(H, W)
    img = clean.copy()
    img[60:62, 20:140] *= 0.3
    p = EditParams(heal=[HealSpot(type="stroke", points=[(20 / W, 61 / H), (140 / W, 61 / H)],
                                  radius=4 / W)])
    out = render(img, p)
    assert abs(out[60:62, 30:130].mean() - clean[60:62, 30:130].mean()) < 0.02


def test_sensor_dust_found_in_every_frame_not_noise():
    """Dust shows in smooth areas (sky); the same spots in 5 frames, plus one-off specks."""
    rng = np.random.default_rng(5)
    dust = [(0.3, 0.2), (0.7, 0.32)]
    frames = []
    for i in range(5):
        f = _dust(gradient_sky_scene(H, W, seed=i), dust, R * W, depth=0.2)
        for _ in range(3):  # random one-off dark specks, also in the sky
            x, y = rng.uniform(0.1, 0.9), rng.uniform(0.05, 0.45)
            f = _dust(f, [(x, y)], R * W, depth=0.4)
        frames.append(f)
    found = detect_sensor_dust(frames)
    assert len(found) == len(dust)
    for x, y in dust:
        assert any(abs(s.points[0][0] - x) < 0.02 and abs(s.points[0][1] - y) < 0.02
                   for s in found)


def test_empty_heal_is_bit_exact_and_tiles_agree():
    img = _dust(detail_scene(H, W), SPOTS, R * W)
    assert EditParams().heal == []
    assert np.array_equal(render(img, EditParams(heal=[])), render(img, EditParams()))
    p = EditParams(heal=[HealSpot(points=[s], radius=R) for s in SPOTS])
    assert np.abs(render(img, p, tile=0) - render(img, p, tile=48)).max() <= 1e-3


def test_detect_sensor_dust_tool(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_tiff16

    paths = []
    for i in range(4):
        p = tmp_path / f"f{i}.tif"
        write_tiff16(_dust(gradient_sky_scene(H, W, seed=i), [(0.5, 0.2)], R * W, 0.2), p)
        paths.append(str(p))
    res = run_tool("detect_sensor_dust", {"input_paths": paths})
    assert len(res["heal"]) == 1 and res["heal"][0]["by"] == "detect"
    EditParams(heal=res["heal"])  # ready to apply


def test_a_heal_does_not_copy_a_spot_in_its_source():
    """2026 batch (DSC00117, IMG_6115): the source a heal found for itself matched the
    skin round the hole well, but held a small dark dot of its own, and the heal pasted
    it in. The source patch itself must be free of spots."""
    n, r = 200, 8
    rng = np.random.default_rng(3)
    clean = (np.array([0.30, 0.17, 0.11], np.float32)
             * rng.normal(1, 0.015, (n, n, 1))).astype(np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2

    def dot(x, y, depth=0.5, s=2.0):
        return np.exp(-depth * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s)))

    r_px = round(r * 1.2)
    marked = clean.copy()
    for k in range(16):  # a dot in every source the search would try first, but one
        a = 2 * np.pi * k / 16
        if k != 5:
            marked *= dot(c + 2.5 * r_px * np.cos(a), c + 2.5 * r_px * np.sin(a))[..., None]
    marked *= dot(c, c)[..., None]  # the mark
    out = heal(marked.astype(np.float32), [HealSpot(points=[(0.5, 0.5)], radius=r / n,
                                                    by="user")])
    low = lambda x: cv2.GaussianBlur(np.log(luminance(x)), (0, 0), 1.0)  # noqa: E731
    hole = (xx - c) ** 2 + (yy - c) ** 2 <= r_px ** 2
    assert (low(out) - low(clean))[hole].min() > -0.1


def test_a_heal_with_only_spotted_sources_still_heals():
    """... and where every source holds a spot, the best match is still taken: the heal
    is never left undone."""
    n, r = 200, 8
    rng = np.random.default_rng(3)
    clean = (np.array([0.30, 0.17, 0.11], np.float32)
             * rng.normal(1, 0.015, (n, n, 1))).astype(np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    dots = np.zeros((n, n), np.float32)
    for gy in range(4, n, 9):  # spots everywhere
        for gx in range(4, n, 9):
            dots += np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * 1.5 ** 2))
    c = n / 2
    marked = clean * np.exp(-0.4 * dots - 1.0 * np.exp(-((xx - c) ** 2 + (yy - c) ** 2)
                                                         / (2 * 3.0 ** 2)))[..., None]
    out = heal(marked.astype(np.float32), [HealSpot(points=[(0.5, 0.5)], radius=r / n,
                                                    by="user")])
    assert np.abs(out - marked).max() > 0.01  # healed


def test_a_heal_does_not_copy_a_faint_dot_either():
    """IMG_6115 (2026 batch): the dot in the source was faint (0.08 log), no deeper than
    some clean skin's grain, but plain beside the skin round the hole. A source that
    matches about as well and holds none is taken instead."""
    n, r = 200, 8
    rng = np.random.default_rng(3)
    clean = (np.array([0.30, 0.17, 0.11], np.float32)
             * rng.normal(1, 0.01, (n, n, 1))).astype(np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n / 2
    r_px = round(r * 1.2)
    marked = clean.copy()
    for k in range(16):
        a = 2 * np.pi * k / 16
        if k != 8:
            x, y = c + 2.5 * r_px * np.cos(a), c + 2.5 * r_px * np.sin(a)
            marked *= np.exp(-0.12 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 4.5))[..., None]
    marked *= np.exp(-0.5 * np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / 8.0))[..., None]
    out = heal(marked.astype(np.float32), [HealSpot(points=[(0.5, 0.5)], radius=r / n,
                                                    by="user")])
    low = lambda x: cv2.GaussianBlur(np.log(luminance(x)), (0, 0), 1.0)  # noqa: E731
    hole = (xx - c) ** 2 + (yy - c) ** 2 <= r_px ** 2
    assert (low(out) - low(clean))[hole].min() > -0.025
