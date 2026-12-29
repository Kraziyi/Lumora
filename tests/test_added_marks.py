"""yi 2026-12-29 (9362): a dark oval appeared on the nose wing in the commercial and the
refined cleanup, with the crease beside it paler; the original is clean there. No check
caught it. metrics.portrait counts marks the retouch made that the photo does not have:
compact dark or light spots on the face's skin, at the size of a blemish."""

import numpy as np

from lumora.ai.checks import run_checks
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.portrait_tone import portrait_kept
from tests.synthetic import portrait_scene

N = 512


def _scene():
    img, truth = portrait_scene(N, N, pores=0.03, blemishes=4, seed=2)
    masks = portrait_masks(img, [Face.from_landmarks(truth["landmarks"])])
    return img, truth, masks


def _spot(img, x, y, sig, gain):
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig))
    return (img * np.exp(gain * g)[..., None]).astype(np.float32)


def _cheek(truth):
    lm = truth["landmarks"]
    iod = (lm["eye_right"][0] - lm["eye_left"][0]) * N
    return lm["eye_left"][0] * N, lm["eye_left"][1] * N + 0.7 * iod, iod


def test_a_dark_mark_made_by_the_retouch_is_found_where_it_is():
    img, truth, masks = _scene()
    x, y, iod = _cheek(truth)
    after = _spot(img, x, y, 0.04 * iod, -0.35)
    k = portrait_kept(img, after, masks)
    assert k["added_marks"] == 1
    (ax, ay), = k["added_at"]
    assert abs(ax * N - x) < 0.1 * iod and abs(ay * N - y) < 0.1 * iod
    assert any("mark" in w for w in run_checks({"portrait": k}))


def test_a_light_mark_counts_too():
    img, truth, masks = _scene()
    x, y, iod = _cheek(truth)
    assert portrait_kept(img, _spot(img, x, y, 0.05 * iod, 0.3), masks)["added_marks"] == 1


def test_healing_a_spot_and_even_changes_add_none():
    img, truth, masks = _scene()
    x, y, iod = _cheek(truth)
    spotted = _spot(img, x, y, 0.04 * iod, -0.35)
    k = portrait_kept(spotted, img, masks)  # the spot healed
    assert k["added_marks"] == 0
    assert portrait_kept(img, img * np.float32(1.15), masks)["added_marks"] == 0
    assert portrait_kept(img, img, masks)["added_marks"] == 0
    assert not run_checks({"portrait": portrait_kept(img, img, masks)})


def test_a_rebuilt_area_is_the_edit_not_an_added_mark():
    img, truth, masks = _scene()
    x, y, iod = _cheek(truth)
    after = _spot(img, x, y, 0.04 * iod, -0.35)
    assert portrait_kept(img, after, masks, [(x / N, y / N, 0.3 * iod / N)])[
        "added_marks"] == 0
