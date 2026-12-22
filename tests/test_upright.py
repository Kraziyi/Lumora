"""Perspective correction: keystone parameters, measuring leaning verticals, and the framing
decision that uses them (#131)."""

import json

import cv2
import numpy as np
import pytest

from lumora.core.params import EditParams, GeometryParams
from lumora.single.lens import apply_geometry, geometry_matrix, map_points, source_points
from lumora.single.level import estimate_upright
from lumora.single.render import render

W, H = 900, 600


def facade():
    """A house front: vertical window edges and floors, camera straight."""
    img = np.full((H, W, 3), 0.55, np.float32)
    for x in range(120, 800, 110):
        for y in range(40, 560, 130):
            img[y:y + 90, x:x + 50] = 0.08
    return img


def looked_up(img, v, roll=0.0):
    """The same scene from a camera tilted so that (roll, v) undoes it."""
    m = geometry_matrix(GeometryParams(rotate_deg=roll, perspective_v=v), W, H)
    return cv2.warpPerspective(img, np.linalg.inv(m), (W, H), flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_REPLICATE)


def lean(img):
    """Angle to the vertical of each long vertical edge, in degrees."""
    y8 = (np.clip(cv2.GaussianBlur(img[..., 1], (0, 0), 1), 0, 1) * 255).astype(np.uint8)
    found = []
    for x in np.flatnonzero(np.abs(np.diff(y8[H // 2].astype(int))) > 20):
        ys, xs, at = [], [], float(x)
        for y in range(H // 2, H // 2 + 60):
            lo = int(at) - 4
            if lo < 0 or lo + 10 > W:
                break
            g = np.abs(np.diff(y8[y, lo:lo + 10].astype(float)))
            if g.sum() < 40:
                break
            at = lo + float((g * np.arange(len(g))).sum() / g.sum())
            ys.append(y)
            xs.append(at)
        if len(ys) > 30:
            found.append(np.degrees(np.arctan(np.polyfit(ys, xs, 1)[0])))
    return np.array(found)


@pytest.mark.parametrize("v,roll", [(0.5, 0.0), (-0.3, 0.0), (0.4, 2.0), (0.2, -3.0)])
def test_measured_correction_makes_verticals_vertical(v, roll):
    img = looked_up(facade(), v, roll)
    m = estimate_upright(img)
    assert m["confidence"] > 0.5
    assert m["perspective_v"] == pytest.approx(v, abs=0.04)
    out = apply_geometry(img, GeometryParams(rotate_deg=m["rotate_deg"],
                                             perspective_v=m["perspective_v"]))
    left = lean(out)
    assert len(left) >= 6 and np.abs(left).max() < 0.3


def test_a_straight_facade_needs_nothing_and_no_lines_mean_no_answer():
    m = estimate_upright(facade())
    assert abs(m["perspective_v"]) < 0.02 and abs(m["rotate_deg"]) < 0.1
    assert estimate_upright(np.full((H, W, 3), 0.2, np.float32))["confidence"] == 0


def test_two_edges_of_one_pole_do_not_show_perspective():
    img = np.full((H, W, 3), 0.55, np.float32)
    cv2.line(img, (440, 20), (470, 580), (0.05, 0.05, 0.05), 18)
    m = estimate_upright(img)
    assert m["perspective_v"] == 0 and m["confidence"] < 0.5


def test_a_tapering_tower_is_not_perspective():
    img = np.full((H, W, 3), 0.3, np.float32)
    cv2.fillPoly(img, [np.array([[400, 80], [500, 80], [580, 560], [320, 560]])], (0.9, 0.9, 0.9))
    assert estimate_upright(img)["confidence"] < 0.5


@pytest.mark.parametrize("geo", [
    GeometryParams(perspective_v=0.6), GeometryParams(perspective_h=-0.5, perspective_v=0.3),
    GeometryParams(rotate_deg=-4, perspective_v=-0.8), GeometryParams(rotate_deg=3)])
def test_frame_stays_filled_and_points_map_back(geo):
    frame = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], float)
    back = map_points(np.linalg.inv(geometry_matrix(geo, W, H)), frame)
    assert (back >= -1.5).all() and (back <= [W + 0.5, H + 0.5]).all()

    img = np.zeros((H, W, 3), np.float32)
    cv2.circle(img, (400, 330), 6, (1, 1, 1), -1)
    out = apply_geometry(img, geo.model_copy(update={"crop": (0.1, 0.1, 0.8, 0.8),
                                                     "flip_h": True}))[..., 1]
    ys, xs = np.nonzero(out > 0.5)
    h, w = out.shape
    p = source_points(np.array([[xs.mean() / w, ys.mean() / h]]), geo.model_copy(
        update={"crop": (0.1, 0.1, 0.8, 0.8), "flip_h": True}), W, H)[0]
    np.testing.assert_allclose(p * (W, H), (400, 330), atol=2)


def test_render_matches_apply_geometry_at_any_tile_size():
    geo = GeometryParams(rotate_deg=1.5, perspective_v=0.4, perspective_h=0.1,
                         crop=(0.05, 0.1, 0.8, 0.85), flip_h=True)
    img = looked_up(facade(), 0.4)
    want = apply_geometry(img, geo)
    for tile in (0, 200):
        np.testing.assert_allclose(render(img, EditParams(geometry=geo), tile=tile), want,
                                   atol=0.02)


# ---- the framing decision ----------------------------------------------------------------

def test_rule_corrects_perspective_only_when_asked():
    from lumora.ai.framing import FRAMING_TASK, build_framing_request

    img = looked_up(facade(), 0.5, 1.0)
    req = build_framing_request(img)
    assert req.upright["perspective_v"] == pytest.approx(0.5, abs=0.04)
    assert FRAMING_TASK.fallback(req).perspective_v is None
    plan = FRAMING_TASK.fallback(build_framing_request(img, upright=True))
    assert plan.perspective_v == pytest.approx(0.5, abs=0.04)
    assert plan.rotate_deg == pytest.approx(1.0, abs=0.2)
    held = build_framing_request(img, upright=True, locked=["perspective_v"])
    assert FRAMING_TASK.fallback(held).perspective_v is None


def test_locked_perspective_is_refused():
    from lumora.ai.framing import FRAMING_TASK, build_framing_request
    from lumora.ai.task import TaskError

    req = build_framing_request(facade(), locked=["perspective_v"])
    with pytest.raises(TaskError):
        FRAMING_TASK.parse(req, json.dumps({"perspective_v": 0.3}))
    assert FRAMING_TASK.parse(req, json.dumps({"perspective_h": 0.1})).perspective_h == 0.1


def test_tools_correct_and_lock(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.ai.session import EditSession
    from lumora.core.io import write_linear_tiff

    path = tmp_path / "house.tif"
    write_linear_tiff(looked_up(facade(), 0.4), path)
    res = run_tool("auto_framing", {"input_path": str(path), "upright": True})
    assert res["geometry"]["perspective_v"] == pytest.approx(0.4, abs=0.04)
    mine = run_tool("set_geometry", {"input_path": str(path), "perspective_v": 0.1})
    assert mine["locked"] == ["perspective_v"] and mine["metrics"]["geometry"][
        "frame_lost_pct"] > 1
    again = run_tool("auto_framing", {"input_path": str(path), "upright": True})
    assert again["geometry"]["perspective_v"] == 0.1
    assert EditSession.open(path).current().geometry.perspective_v == 0.1
    level = run_tool("measure_level", {"input_path": str(path)})
    assert level["upright"]["perspective_v"] == pytest.approx(0.4, abs=0.04)
