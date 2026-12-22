"""What a crop does to people (#139): faces stay whole, headroom, joints, looking room."""

import json

import numpy as np
import pytest

from lumora.ai.framing import FRAMING_TASK, FramingRequest
from lumora.ai.people_framing import JOINTS, advice, cut_faces, locate
from lumora.ai.task import TaskError
from lumora.core.params import GeometryParams

W, H = 600, 900


def person(cx=0.5, chin_y=0.2, head=0.1, turn=0.0):
    """Landmarks of a face whose head is `head` of the height, chin at chin_y."""
    iod = head * H / 2 / 1.67  # chin 1.67 eye distances below the eyes
    ex, ey = cx * W, chin_y * H - 1.67 * iod
    pts = {"eye_left": (-0.5, 0), "eye_right": (0.5, 0), "nose": (turn, 0.6),
           "mouth_left": (-0.33, 1.05), "mouth_right": (0.33, 1.05)}
    return {k: ((ex + x * iod) / W, (ey + y * iod) / H) for k, (x, y) in pts.items()}


def notes(crop, **kw):
    return " | ".join(advice(locate([person(**kw)], W, H), crop))


def test_head_and_joints_follow_the_face():
    p = locate([person()], W, H)[0]
    assert p.head[1] == pytest.approx(0.1, abs=0.005) and p.head[3] == pytest.approx(0.2, abs=0.005)
    assert p.joints["knees"] == pytest.approx(0.2 + 0.1 * JOINTS["knees"], abs=0.01)
    assert p.gaze == 0 and locate([person(turn=0.4)], W, H)[0].gaze > 0


@pytest.mark.parametrize("joint", sorted(JOINTS))
def test_lower_edge_at_a_joint_is_flagged(joint):
    y = 0.2 + 0.1 * JOINTS[joint]
    for off in (-0.02, 0.0, 0.02):
        assert joint in notes((0, 0.05, 1, y + off - 0.05))
    assert joint not in notes((0, 0.05, 1, y + 0.05 - 0.05))


def test_headroom():
    assert "above the head" in notes((0, 0.099, 1, 0.5))
    assert "empty above" in notes((0, 0, 1, 0.75), chin_y=0.5, head=0.15)
    assert notes((0, 0.05, 1, 0.395)) == ""  # between elbows and wrists
    assert "above the head" not in notes((0.2, 0.12, 0.6, 0.3), chin_y=0.35, head=0.25)  # tight


def test_looking_room():
    assert "in front of the face" in notes((0.1, 0.05, 0.5, 0.4), turn=0.4)
    assert "in front of the face" not in notes((0.1, 0.05, 0.5, 0.4), turn=-0.4)
    assert "in front of the face" not in notes((0.1, 0.05, 0.5, 0.4))


def test_cut_face_is_refused_and_leaving_someone_out_is_not():
    two = [person(0.3), person(0.7)]
    req = FramingRequest(width=W, height=H, level={"rotate_deg": 0.0}, faces=two)

    def answer(x, w):
        return json.dumps({"crop": {"x": x, "y": 0.0, "w": w, "h": 0.44}})

    with pytest.raises(TaskError, match="face 2"):
        FRAMING_TASK.parse(req, answer(0.0, 0.7))
    FRAMING_TASK.parse(req, answer(0.0, 0.5))
    FRAMING_TASK.parse(req, answer(0.0, 1.0))
    text, _ = FRAMING_TASK.message(req)
    assert "eye_left" not in text and len(json.loads(text)["people"]) == 2


@pytest.mark.parametrize("deg", [-8.0, 5.0])
def test_faces_are_located_after_the_rotation(deg):
    """The estimate must land where the rendered pixels land."""
    from lumora.single.lens import apply_geometry

    marks = person(0.3, 0.4)
    img = np.zeros((H, W, 3), np.float32)
    x, y = (marks["eye_left"][0] + marks["eye_right"][0]) / 2, marks["eye_left"][1]
    img[round(y * H) - 3:round(y * H) + 4, round(x * W) - 3:round(x * W) + 4] = 1
    out = apply_geometry(img, GeometryParams(rotate_deg=deg))[..., 0]
    yy, xx = np.mgrid[0:H, 0:W]
    p = locate([marks], W, H, GeometryParams(rotate_deg=deg))[0]
    from lumora.single.lens import geometry_matrix, map_points

    ex, ey = map_points(geometry_matrix(GeometryParams(rotate_deg=deg), W, H),
                        np.array([[x * W, y * H]]))[0]
    assert (out * xx).sum() / out.sum() == pytest.approx(ex, abs=1)
    assert (out * yy).sum() / out.sum() == pytest.approx(ey, abs=1)
    assert p.roll_deg == pytest.approx(-deg, abs=0.1)
    assert not cut_faces([p], None)


def test_session_reports_people_and_keeps_a_locked_crop(tmp_path, monkeypatch):
    from lumora.agent.tools import run_tool
    from lumora.core.image import Frame
    from lumora.core.io import write_output
    from lumora.masks import portrait
    from tests.synthetic import portrait_scene

    img, t = portrait_scene(300, 300)
    path = tmp_path / "p.tif"
    write_output(Frame(img), path)
    face = portrait.Face.from_landmarks(t["landmarks"])
    monkeypatch.setattr(portrait, "detect_faces", lambda *a, **k: ([face], "given"))
    bad = run_tool("auto_framing", {"input_path": str(path), "plan": {
        "crop": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0}}})
    assert bad["rejected"] and "face 1" in bad["reason"]
    res = run_tool("set_geometry", {"input_path": str(path), "crop": [0.0, 0.0, 0.5, 1.0]})
    assert any("face 1" in c for c in res["checks"])  # the person may; it is only pointed out
    kept = run_tool("auto_framing", {"input_path": str(path)})
    assert kept["geometry"]["crop"] == [0.0, 0.0, 0.5, 1.0]
