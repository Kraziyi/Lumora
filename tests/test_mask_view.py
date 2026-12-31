"""What the close-ups show the AI: the masks the skin steps follow, before they are used, and
areas given in the photo's coordinates at their own place in an enlarged look."""

import cv2
import numpy as np
import pytest

from lumora.agent.tools import REGISTRY, run_tool
from lumora.ai.session import EditSession
from lumora.core.io import write_tiff16
from lumora.masks import portrait
from lumora.masks.portrait import Face
from tests.synthetic import portrait_scene

SIDE = 800
X0, Y0, SCENE = 260, 200, 512  # the head is off the middle: a crop is not the whole photo


@pytest.fixture
def shot(tmp_path, monkeypatch):
    img, truth = portrait_scene(SCENE, SCENE, pores=0.04, blemishes=10)
    pad = ((Y0, SIDE - SCENE - Y0), (X0, SIDE - SCENE - X0))
    img = np.pad(img, (*pad, (0, 0)), mode="edge")
    truth = {k: np.pad(v, pad) for k, v in truth.items() if np.ndim(v) == 2} | {
        "landmarks": {k: ((x * SCENE + X0) / SIDE, (y * SCENE + Y0) / SIDE)
                      for k, (x, y) in truth["landmarks"].items()}}
    src = tmp_path / "portrait.tif"
    write_tiff16(img, src)
    weights = tmp_path / "y.onnx"
    weights.write_bytes(b"x")
    monkeypatch.setattr(portrait, "yunet_path", lambda: weights)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path, *_: [
        Face.from_landmarks(truth["landmarks"], source="model")])
    return EditSession.open(src), truth


def _box(s):
    """The part of the photo a face close-up shows, as fractions."""
    bx, by, bw, bh = s.faces()[0].box
    side = max(bw, bh) * 1.5
    cx, cy = bx + bw / 2, by + bh / 2
    return max(0, cx - side / 2), max(0, cy - side / 2), min(1, cx + side / 2), \
        min(1, cy + side / 2)


def _read(path):
    return cv2.imread(str(path)).astype(np.float32)[..., ::-1]


def _in_closeup(s, m, shape):
    """A mask of the whole photo as the close-up frames it."""
    x0, y0, x1, y1 = (int(v * SIDE) for v in _box(s))
    return cv2.resize(m[y0:y1, x0:x1].astype(np.float32), shape[1::-1],
                      interpolation=cv2.INTER_AREA)


def _mask_view(s, **kw):
    out = run_tool("edit_face_closeups", {"input_path": str(s.image), "view": "masks", **kw})
    return _read(out["images"][0]), out


def _red(img):
    return img[..., 0] - img[..., 2]


def test_the_mask_view_tints_skin_red_and_what_is_kept_blue(shot):
    s, truth = shot
    img, out = _mask_view(s)
    red = _red(img)
    skin = _in_closeup(s, truth["skin"], img.shape) > 0.99
    eyes = _in_closeup(s, truth["eyes"], img.shape) > 0.99
    wall = _in_closeup(s, truth["background"], img.shape) > 0.99
    assert np.median(red[skin]) > 25 and np.median(red[eyes]) < -15
    assert abs(np.median(red[wall])) < 6  # untouched: the plain picture in grey
    assert "red" in out["legend"] and "blue" in out["legend"]


def test_the_mask_view_shows_the_edits_own_cut_and_is_never_stale(shot):
    s, _ = shot
    lm = shot[1]["landmarks"]
    x, y = lm["nose"][0] - 0.065, lm["nose"][1] + 0.02
    before, _ = _mask_view(s)
    outline = [[x + a * .025, y + b * .025] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    s.tweak({"retouch.not_face": [outline]}, lock=False)
    after, _ = _mask_view(s)
    x0, y0, x1, y1 = _box(s)
    px = int((x - x0) / (x1 - x0) * after.shape[1]), int((y - y0) / (y1 - y0) * after.shape[0])
    at = np.s_[px[1] - 4:px[1] + 5, px[0] - 4:px[0] + 5]
    assert _red(before)[at].mean() > 25 and abs(_red(after)[at].mean()) < 8

    s._masks = {**s.masks(), "skin": np.zeros((SIDE, SIDE), np.float32)}
    again = _read(s.closeups(view="masks")[0])  # same state, another mask
    assert _red(again).max() < 15


def _change(a, b):
    d = np.abs(a - b).sum(2)
    return cv2.GaussianBlur(d, (0, 0), 2)


@pytest.mark.parametrize("what", ["skin_rebuild", "radial"])
def test_an_area_shows_at_its_own_place_in_an_enlarged_look(shot, what):
    s, truth = shot
    x, y = truth["landmarks"]["nose"][0] - 0.065, truth["landmarks"]["nose"][1] + 0.02
    box = _box(s)
    crop = (box[0], box[1], box[2] - box[0], box[3] - box[1])
    s.tweak({"tone.exposure_ev": 0.0}, lock=False)
    base = s.closeups(max_side=512)[0], s.preview_crop(None, crop, 512)
    if what == "skin_rebuild":
        s.tweak({"retouch.skin_rebuild": [{"x": x, "y": y, "radius": 0.025}]}, lock=False)
    else:
        s.tweak({"local": [{"mask": {"components": [{"shape": {
            "type": "radial", "cx": x, "cy": y, "rx": 0.025, "ry": 0.025}}]},
            "tone": {"exposure_ev": 1.0}}]}, lock=False)
    for was, now in zip(base, (s.closeups(max_side=512)[0], s.preview_crop(None, crop, 512)),
                        strict=True):
        a, b = _read(was), _read(now)
        d = _change(a, b)
        hh, ww = d.shape
        yy, xx = np.mgrid[:hh, :ww]
        near = np.hypot(xx / ww * crop[2] + crop[0] - x, yy / hh * crop[3] + crop[1] - y) < 0.04
        assert d[near].max() > 10
        assert d[near].sum() > 0.8 * d.sum()


def test_the_tools_tell_the_ai_to_look_at_the_masks():
    assert "Inspect the image only" not in REGISTRY["compute_masks"].description
    from lumora.ai.prompts import portrait_guide

    assert "view: 'masks'" in portrait_guide()


def test_a_kept_mark_shows_at_its_own_place_in_the_mask_view(shot):
    s, truth = shot
    lm = truth["landmarks"]
    x, y = lm["nose"][0] - 0.065, lm["nose"][1] + 0.02
    before, _ = _mask_view(s)
    s.tweak({"retouch.keep_marks": [[x, y, 0.012]]}, lock=False)
    after, _ = _mask_view(s)
    x0, y0, x1, y1 = _box(s)
    px = int((x - x0) / (x1 - x0) * after.shape[1]), int((y - y0) / (y1 - y0) * after.shape[0])
    at = np.s_[px[1] - 2:px[1] + 3, px[0] - 2:px[0] + 3]
    assert _red(before)[at].mean() > 25 and _red(after)[at].mean() < 0.5 * _red(before)[at].mean()
