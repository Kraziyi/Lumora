"""Mac round 6 (9362, 100 %): a finger resting on the face got a grey rim round the thumb
nail and dark blotches along its edge; the face steps treated it as face skin and spread
the face's shade correction onto it. A bright finger over the shaded face keeps its own
light and colour in every face step, and the face round it is still treated."""

import cv2
import numpy as np
import pytest

from lumora.core.params import EditParams
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.render import render
from tests.synthetic import portrait_scene

N = 512


def _finger_scene():
    img, truth = portrait_scene(N, N, light_ev=0.0)
    rng = np.random.default_rng(2)
    img = img * np.exp(rng.normal(0, 0.03, (N, N)) * truth["skin"])[..., None]
    lm = truth["landmarks"]
    ex, ey = lm["eye_left"][0] * N, lm["eye_left"][1] * N
    iod = (lm["eye_right"][0] - lm["eye_left"][0]) * N
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    # the face below the eye in shade, as beside a hand (9362)
    shade = np.exp(-(((xx - ex) / (0.6 * iod)) ** 2 + ((yy - ey - 0.5 * iod) / (0.6 * iod))
                     ** 2))
    img = img * (1 - 0.6 * shade * truth["skin"])[..., None]
    # a finger, its tip resting just under the eye, lit, a thin shadow along it, the hand
    # beyond the face
    a = np.radians(60)
    u, v = (xx - (ex + 0.05 * iod)) * np.cos(a) + (yy - (ey + 0.25 * iod)) * np.sin(a), \
        -(xx - (ex + 0.05 * iod)) * np.sin(a) + (yy - (ey + 0.25 * iod)) * np.cos(a)
    finger = (np.abs(v) < 0.09 * iod) & (u > -0.05 * iod) & (u < 3.0 * iod) | \
        (np.hypot(u + 0.05 * iod, v) < 0.09 * iod)
    gap = cv2.dilate(finger.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~finger
    skin_col = np.median(img[truth["skin"]], axis=0)
    img[gap] *= 0.35
    img[finger] = skin_col * 1.6 * np.exp(rng.normal(0, 0.02, (int(finger.sum()), 1)))
    img = img.astype(np.float32)
    masks = portrait_masks(img, [Face.from_landmarks(lm)])
    return img, truth, masks, finger, shade


@pytest.mark.parametrize("step", ["under_eye", "micro_dodge_burn", "skin_color_evening",
                                  "smile_lines", "skin_refine"])
def test_a_finger_on_the_face_keeps_its_own_light(step):
    img, truth, masks, finger, shade = _finger_scene()
    base = render(img, EditParams(), masks=masks)
    out = render(img, EditParams(retouch={step: 1.0}), masks=masks)
    d = np.abs(np.log(np.maximum(out, 1e-5)) - np.log(np.maximum(base, 1e-5)))
    on_face = finger & truth["face"]  # the hand beyond the face is the body's skin
    rim = on_face & ~cv2.erode(finger.astype(np.uint8), np.ones((7, 7), np.uint8)
                               ).astype(bool)
    # neither its light nor its colour moves, at its edge least of all
    assert float(np.percentile(d[rim].max(axis=1), 95)) < 0.03, step
    assert float(np.percentile(d[on_face].max(axis=1), 95)) < 0.03, step
    face = truth["skin"] & ~cv2.dilate(finger.astype(np.uint8), np.ones((15, 15), np.uint8)
                                       ).astype(bool)
    if step in ("micro_dodge_burn", "skin_refine", "skin_color_evening"):
        assert float(d[face].max()) > 0.01, step  # the face round it is still treated


def test_the_hand_is_marked_and_the_face_is_not():
    img, truth, masks, finger, _ = _finger_scene()
    assert masks["hands"][finger & truth["face"]].mean() > 0.8
    assert masks["face"][finger & truth["face"]].mean() < 0.1
    for kw in ({}, {"light_ev": 1.5}, {"roll_deg": 20.0}, {"smile_lines": 0.3}):
        img, truth = portrait_scene(N, N, **kw)
        m = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
        assert m["hands"].max() < 0.05, kw
