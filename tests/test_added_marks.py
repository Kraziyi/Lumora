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


def test_a_heal_that_moves_light_past_its_spot_is_found_at_full_size(monkeypatch):
    """9362: an AI heal on the nose wing's crease moved its shade 2-3 heal radii out (a dark
    oval). The whole-face check runs on a small view where a heal is a few pixels, so heals
    are judged at full size, spot by spot."""
    import lumora.single.heal as heal_mod
    from lumora.core.params import HealSpot
    from lumora.single.portrait_tone import heal_spread

    img, truth, _ = _scene()
    x, y, iod = _cheek(truth)
    r = 0.03 * iod
    spotted = _spot(img, x, y, r / 2, -0.4)
    spot = HealSpot(points=[(x / N, y / N)], radius=r / N, by="ai")
    k = heal_spread(spotted, [spot])  # a real pimple, healed in place: nothing past it
    assert k == {"heal_spread": 0, "heal_spread_at": []}

    def moves_light(crop, spots):  # what the 9362 heal did: shade put down 2.5 radii out
        (px, py), = spots[0].points
        ch, cw = crop.shape[:2]
        rr = spots[0].radius * cw
        return _shifted(crop, px * cw + 2.5 * rr, py * ch, rr)

    monkeypatch.setattr(heal_mod, "heal", moves_light)
    k = heal_spread(spotted, [spot])
    assert k["heal_spread"] == 1 and k["heal_spread_at"] == [[round(x / N, 4), round(y / N, 4)]]
    assert any("past their spot" in w for w in run_checks({"portrait": k}))
    # the photographer's own heals and dust are judged by eye, not here
    assert heal_spread(spotted, [spot.model_copy(update={"by": "user"})])["heal_spread"] == 0


def _shifted(crop, x, y, sig):
    h, w = crop.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig))
    return (crop * np.exp(-0.4 * g)[..., None]).astype(np.float32)


def test_a_rebuilt_area_is_the_edit_not_an_added_mark():
    img, truth, masks = _scene()
    x, y, iod = _cheek(truth)
    after = _spot(img, x, y, 0.04 * iod, -0.35)
    assert portrait_kept(img, after, masks, [(x / N, y / N, 0.3 * iod / N)])[
        "added_marks"] == 0
