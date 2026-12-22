"""Choosing among bird photos: a keeper has a sharp eye and a sharp body (issue #119)."""

import json

import cv2
import numpy as np
import pytest

from lumora.ai.cull import _rule_set, build_group_request
from lumora.cull.bird import bird_metrics, usable
from lumora.cull.catalog import Catalog
from lumora.masks import bird as bird_module
from lumora.masks import objects
from lumora.masks.bird import Bird, detect_birds
from tests.synthetic import bird_scene
from tests.test_cull_workflow import write


@pytest.fixture(autouse=True)
def detector(monkeypatch):
    box = bird_scene()[1]["box"]
    found = ([objects.Found("bird", 0.9, box)], "model")
    monkeypatch.setattr(bird_module, "detect_objects", lambda img, backend="auto": found)


def _find(img) -> Bird:
    return detect_birds(img)[0][0]


def _blur(img, sigma, where=None):
    soft = cv2.GaussianBlur(img, (0, 0), sigma)
    return soft if where is None else img * (1 - where[..., None]) + soft * where[..., None]


def _streak(img, length, deg):
    k = np.zeros((2 * length + 1,) * 2, np.float32)
    c, d = length, np.deg2rad(deg)
    p = [(int(round(c + t * np.cos(d))), int(round(c + t * np.sin(d))))
         for t in (-length / 2, length / 2)]
    cv2.line(k, p[0], p[1], 1.0, 1)
    return cv2.filter2D(img, -1, k / k.sum())


def test_eye_sharpness_falls_with_blur():
    img, _ = bird_scene(1440, 2160)
    b = _find(img)
    v = [bird_metrics(x, b) for x in (img, _blur(img, 1), _blur(img, 2), _streak(img, 15, 0))]
    eyes = [m["eye_sharpness"] for m in v]
    assert eyes[0] > eyes[1] > eyes[2] and eyes[3] < eyes[1]
    assert v[0]["eye_visible"] and v[0]["catchlight"]


def test_background_blur_does_not_touch_the_eye():
    img, truth = bird_scene()
    b = _find(img)
    a, c = bird_metrics(img, b), bird_metrics(_blur(img, 3, 1 - truth["bird"]), b)
    assert c["eye_sharpness"] == pytest.approx(a["eye_sharpness"], rel=0.02)
    assert c["background_sharpness"] is None \
        or c["background_sharpness"] < 0.8 * a["background_sharpness"]


def test_noise_is_not_sharpness():
    img, _ = bird_scene()
    b = _find(img)
    img = _blur(img, 1.0)
    noisy = np.clip(img + np.random.default_rng(1).normal(0, 0.012, img.shape), 0, None)
    assert bird_metrics(noisy.astype(np.float32), b)["eye_sharpness"] \
        <= 1.05 * bird_metrics(img, b)["eye_sharpness"]


def test_a_sharp_eye_on_a_blurred_body_is_not_sharp():
    img, truth = bird_scene()
    b = _find(img)
    only_body = np.clip(truth["body"] - truth["head"], 0, 1)
    good, bad = bird_metrics(img, b), bird_metrics(_blur(img, 2, only_body), b)
    assert bad["eye_sharpness"] > 0.85 * good["eye_sharpness"]
    assert bad["subject_sharp_frac"] < 0.5 < good["subject_sharp_frac"]
    assert usable(good) and not usable(bad)


@pytest.mark.parametrize("deg", [0, 30, 90, 135])
def test_motion_direction(deg):
    img, _ = bird_scene()
    m = bird_metrics(_streak(img, 15, deg), _find(img))["motion"]
    off = abs((m["deg"] + deg + 90) % 180 - 90)
    assert off <= 15 and m["strength"] > 0.5


def test_blown_feathers_are_measured():
    img, truth = bird_scene()
    white = np.where(truth["body"][..., None] > 0.5, 1.2, img).astype(np.float32)
    m = bird_metrics(white, _find(img))
    assert m["white_clip_pct"] > 50 and not usable(m)


def _burst(folder, frames):
    folder.mkdir()
    for i, img in enumerate(frames):
        write(folder / f"b{i}.jpg", img, 0.2 * i)
    cat = Catalog(folder)
    cat.scan(detect=lambda im: [])
    return cat


def test_the_rule_picks_the_sharp_frame_of_a_burst(tmp_path):
    img, truth = bird_scene()
    shut, _ = bird_scene(eye=False)
    body = np.clip(truth["body"] - truth["head"], 0, 1)
    cat = _burst(tmp_path / "b", [_blur(img, 2), shut, img, _blur(img, 2.5, body),
                                  _streak(img, 11, 0)])
    assert all("bird" in p["metrics"] for p in cat.photos.values())
    (group,) = [g["id"] for g in cat.groups]
    req = build_group_request(cat, [group])
    (s,) = req.sets
    pick = _rule_set(s)
    kept = {f.file for f, p in zip(s.frames, pick.frames, strict=True) if p.keep}
    assert kept == {"b2.jpg"}
    row = json.dumps([f.metrics for f in s.frames])
    assert "sharp_part" in row and "not found" in row
    assert len(req.thumbnails) == 1  # the heads only, never whole photos
    for jpeg in req.thumbnails:
        assert max(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape) <= 1024
