"""Mac round 6 (9362, 100 %): a finger resting on the face got a grey rim round the thumb
nail and dark blotches along its edge; the face steps carried the face's shade correction
across its outline. A bright finger over the shaded face keeps its own light and colour
in every face step, and the face round it is still treated (no hand detection: a lit
cheek beyond a hard outline must not be mistaken for a hand, Mac 9369)."""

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



def _nail_scene():
    """9362: a thumb tip in front of the lower lid, its nail pink in the middle with a
    paler free edge, the tip's rim brighter still."""
    img, truth = portrait_scene(N, N, light_ev=0.0)
    lm = truth["landmarks"]
    ex, ey = lm["eye_left"][0] * N, lm["eye_left"][1] * N
    iod = (lm["eye_right"][0] - lm["eye_left"][0]) * N
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    shade = np.exp(-(((xx - ex) / (0.6 * iod)) ** 2 + ((yy - ey - 0.4 * iod) / (0.6 * iod))
                     ** 2))
    img = img * (1 - 0.8 * shade * truth["skin"])[..., None]
    tx, ty = ex + 0.05 * iod, ey + 0.24 * iod  # the tip, on the under-eye
    a = np.radians(70)
    u = (xx - tx) * np.cos(a) + (yy - ty) * np.sin(a)
    v = -(xx - tx) * np.sin(a) + (yy - ty) * np.cos(a)
    r = 0.11 * iod
    thumb = ((np.abs(v) < r) & (u > 0) & (u < 3.0 * iod)) | (np.hypot(u, v) < r)
    nail = (np.hypot(u - 0.12 * iod, v / 0.8) < 0.12 * iod) & thumb
    rim = thumb & ~cv2.erode(thumb.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    skin_col = np.median(img[truth["skin"]], axis=0)
    # a shadow line only along the tip: further down the thumb runs into the lit face with
    # no hard outline, so thumb and face are one stretch of skin (9362)
    gap = cv2.dilate(thumb.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~thumb
    img[gap & (u < 1.0 * iod)] *= 0.4
    img[thumb] = skin_col * 1.3
    img[nail] = skin_col * np.array([1.7, 1.0, 1.0], np.float32)  # pink nail bed
    img[nail & (u < 0.04 * iod)] = skin_col * 1.9  # its pale free edge
    img[rim & (u < 0.1 * iod)] = skin_col * 2.2  # the lit rim of the tip
    img = img.astype(np.float32)
    masks = portrait_masks(img, [Face.from_landmarks(lm)])
    return img, truth, masks, thumb & (u < 0.4 * iod)


@pytest.mark.parametrize("step", ["under_eye", "micro_dodge_burn", "skin_color_evening",
                                  "smile_lines", "skin_refine", "eye_brighten"])
def test_a_thumb_nail_by_the_eye_keeps_its_colour(step):
    """Mac round 7 (9362, 200 %): a thin pale line stayed round the nail in front of the
    eye in commercial and refined: a band inside the tip turned grey while the outline
    was left as it is."""
    img, truth, masks, tip = _nail_scene()
    base = render(img, EditParams(), masks=masks)
    out = render(img, EditParams(retouch={step: 1.0}), masks=masks)
    d = np.abs(np.log(np.maximum(out, 1e-5)) - np.log(np.maximum(base, 1e-5))).max(axis=2)
    near_tip = tip & truth["face"]  # the tip, where its outline is hard
    rim = near_tip & ~cv2.erode(tip.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    # no band round the tip moves (the line the Mac saw), and the tip as a whole stays
    assert float(np.percentile(d[rim], 99)) < 0.03, step
    assert float(np.median(d[near_tip])) < 0.03, step
