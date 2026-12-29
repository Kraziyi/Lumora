"""Mac rounds 6-8 (9362): a finger lying across the face counted as face and as skin, so
the face's retouch ran over it (a greyish nail tip, the check flagged it). Telling a hand
from the face by rule failed twice (a missed thumb, a false strip on a lit cheek), so the
model, which sees the photo, outlines it: retouch.not_face. A split by light could not
follow it either (the finger's outline is broken where it meets the face), so the drawn
outline is snapped to the hand's edge; what it holds leaves the face, skin and parts."""

import cv2
import numpy as np

from lumora.core.params import EditParams
from lumora.masks.portrait import Face, portrait_masks, without_not_face
from lumora.single.render import render
from tests.synthetic import portrait_scene

N = 512


def _finger_scene():
    img, truth = portrait_scene(N, N, pores=0.03, seed=3)
    masks = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    lm = truth["landmarks"]
    iod = (lm["eye_right"][0] - lm["eye_left"][0]) * N
    # a sunlit fingertip lying on the right cheek, rounded at both ends
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    x0, tip = lm["eye_right"][0] * N, lm["eye_right"][1] * N + 0.35 * iod
    half, end = 0.14 * iod, lm["eye_right"][1] * N + 0.8 * iod
    bar = (np.abs(xx - x0) < half) & (yy > tip) & (yy < end)
    bar |= (xx - x0) ** 2 + (yy - tip) ** 2 < half ** 2
    bar |= (xx - x0) ** 2 + (yy - end) ** 2 < half ** 2
    out = img.copy()
    out[bar] = img[bar] * np.float32(2.6)
    # drawn loosely round it, as a model would from a preview
    m = 1.35 * half
    loose = [((x0 + dx) / N, (yv) / N) for dx, yv in
             ((-m, tip - m), (m, tip - m), (m, end + m), (-m, end + m))]
    return out, masks, bar, loose, lm


def test_the_skin_under_a_not_face_point_leaves_the_face_masks():
    img, masks, bar, at, lm = _finger_scene()
    assert masks["face"][bar].mean() > 0.5  # the rule masks take it for face
    cut = without_not_face(img, masks, [at])
    core = cv2.erode(bar.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for k in ("face", "skin", "cheekbones"):
        if k in masks:
            assert cut[k][core].max() < 0.05, k
    away = masks["face"] > 0.5
    ys, xs = np.nonzero(bar)
    away[ys.min() - 30:ys.max() + 30, xs.min() - 30:xs.max() + 30] = False  # clear of it
    assert np.abs(cut["face"][away] - masks["face"][away]).max() < 1e-6
    assert cut["background"] is masks["background"]  # other masks untouched


def test_the_outline_drawn_is_snapped_to_the_finger():
    img, masks, bar, at, lm = _finger_scene()
    cut = without_not_face(img, masks, [at])
    inside = np.zeros((N, N), np.uint8)
    cv2.fillPoly(inside, [np.round(np.array(at) * N).astype(np.int32)], 1)
    beside = (inside > 0) & (cv2.dilate(bar.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    assert beside.sum() > 200  # face skin the loose outline holds beside the finger
    assert cut["face"][beside].mean() > 0.9  # it stays face


def test_the_face_retouch_leaves_a_finger_marked_not_face_alone():
    img, masks, bar, at, lm = _finger_scene()
    p = EditParams.model_validate({"retouch": {"skin_refine": 1.0, "micro_dodge_burn": 0.8,
                                               "skin_color_evening": 0.8}})
    none = render(img, EditParams(), masks=masks)
    plain = render(img, p, masks=masks)
    kept = render(img, p.model_copy(update={"retouch": p.retouch.model_copy(
        update={"not_face": [at]})}), masks=masks)
    core = cv2.erode(bar.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    assert np.abs(plain - none)[core].max() > 1e-3  # the retouch did reach the finger
    assert np.abs(kept - none)[core].max() < 1e-3
