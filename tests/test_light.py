"""Light shaping (issue #125): sculpt, rays, glow. Only light that is there gets shaped."""

import cv2
import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.core.params import EditParams, LightParams, LightRays, LocalAdjustment, ToneParams
from lumora.masks.spec import LinearGradientMask, MaskSpec
from lumora.single.render import render

H, W = 240, 360


def _hills(h=H, w=W):
    """A bright sky over land with a lit slope, a shaded gully and fine texture."""
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w]).reshape(2, 1, 1)
    sky = 0.45 + 0.1 * yy
    land = 0.05 + 0.08 * np.exp(-(((xx - 0.6) / 0.12) ** 2 + ((yy - 0.75) / 0.1) ** 2))
    land = land - 0.03 * np.exp(-(((xx - 0.25) / 0.08) ** 2 + ((yy - 0.75) / 0.1) ** 2))
    land = land * (1 + 0.1 * np.sin(xx * 300) * np.sin(yy * 260))
    y = np.where(yy < 0.5 + 0.05 * np.sin(xx * 9), sky, land)
    return np.stack([y * 1.05, y, y * 0.92], -1).astype(np.float32)


def _gap(h=H, w=W, gap=0.9):
    """Dark clouds with one bright gap near the top: where a beam would come from."""
    img = np.full((h, w, 3), 0.05, np.float32)
    img[int(0.18 * h):int(0.24 * h), int(0.45 * w):int(0.55 * w)] = (gap, gap * 0.8, gap * 0.5)
    return img


def _light(**kw):
    return EditParams(light=LightParams(**kw))


def test_nothing_set_changes_nothing():
    img = _hills()
    assert np.array_equal(render(img, _light(glow_radius=0.08, glow_threshold=0.2)), img)


def test_sculpt_lifts_what_is_lit_and_deepens_shade():
    img = _hills()
    a, b = luminance(img), luminance(render(img, _light(sculpt=0.8)))
    ev = np.log2(b / a)
    lit, shade = ev[int(0.75 * H), int(0.6 * W)], ev[int(0.75 * H), int(0.25 * W)]
    assert lit > 0.15 and shade < -0.05
    more = np.log2(luminance(render(img, _light(sculpt=0.4))) / a)
    assert 0 < more[int(0.75 * H), int(0.6 * W)] < lit


def test_sculpt_keeps_hue_and_leaves_no_rim_at_the_skyline():
    img = _hills()
    out = render(img, _light(sculpt=1.0))
    assert np.allclose(out[..., 0] / out[..., 1], img[..., 0] / img[..., 1], rtol=1e-3)
    ev = np.log2(luminance(out) / luminance(img))
    x = int(0.1 * W)
    edge = int((0.5 + 0.05 * np.sin(0.1 * 9)) * H)
    assert abs(ev[edge - 3, x] - ev[edge - 25, x]) < 0.15


def test_sculpt_burns_no_hole_into_a_white_scene():
    """Snow, fog, white sand: the brightest part had less room to white than sculpt gave it."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    mound = np.exp(-(((x - 0.5 * W) / (0.16 * W)) ** 2 + ((y - 0.5 * H) / (0.16 * H)) ** 2))
    ripples = 1 + 0.03 * np.sin(x * 0.9)
    img = np.repeat(((0.38 + 0.42 * mound) * ripples)[..., None], 3, 2).astype(np.float32)
    out = render(img, _light(sculpt=1.0))
    top = np.s_[int(0.45 * H):int(0.55 * H), int(0.44 * W):int(0.56 * W), 1]
    assert img[top].max() < 0.85 and out[top].max() < 0.97
    assert out[top].mean() > img[top].mean()  # still lifted
    assert np.log(out[top]).std() > 0.35 * np.log(img[top]).std()  # the ripples are there


def test_rays_fall_away_from_the_opening_and_nowhere_else():
    img = _gap()
    rays = LightRays(x=0.5, y=0.0, strength=0.8, length=0.7)
    add = luminance(render(img, _light(rays=[rays])) - img)
    below, side = add[int(0.45 * H), W // 2], add[int(0.45 * H), int(0.05 * W)]
    assert below > 0.02 and side < 0.2 * below
    assert add[int(0.05 * H), W // 2] < 0.2 * below  # not between the source and the gap
    assert add[int(0.9 * H), W // 2] < add[int(0.35 * H), W // 2]  # they fade
    assert add.min() > -1e-5


def test_rays_need_an_opening():
    img = np.full((H, W, 3), 0.05, np.float32)
    rays = LightRays(x=0.5, y=0.0, strength=1.0)
    assert np.allclose(render(img, _light(rays=[rays])), img, atol=1e-4)


def test_rays_keep_the_colour_of_the_light():
    img = _gap()
    out = render(img, _light(rays=[LightRays(x=0.5, y=0.0, strength=0.8)])) - img
    r, g, b = out[int(0.4 * H), W // 2]
    assert r > g > b


def test_glow_spreads_from_highlights_only():
    img = _gap()
    add = luminance(render(img, _light(glow=0.8, glow_radius=0.03)) - img)
    assert add[int(0.28 * H), W // 2] > 0.005 > add[int(0.9 * H), int(0.05 * W)]
    dark = np.full((H, W, 3), 0.05, np.float32)
    assert np.allclose(render(dark, _light(glow=1.0)), dark, atol=1e-4)


@pytest.mark.parametrize("light", [
    dict(sculpt=1.0), dict(glow=1.0, glow_threshold=0.3),
    dict(rays=[LightRays(x=0.5, y=0.0, strength=1.0)])])
def test_no_new_clipping(light):
    for img in (_hills(), _gap()):
        out = render(img, _light(**light))
        assert (out > 1).mean() <= (img > 1).mean()


def test_tiles_agree_with_the_whole():
    rng = np.random.default_rng(0)
    img = _hills(700, 900) * rng.uniform(0.9, 1.1, (700, 900, 1)).astype(np.float32)
    p = EditParams(
        light=LightParams(sculpt=0.7, glow=0.5, glow_threshold=0.4,
                          rays=[LightRays(x=0.3, y=-0.1, strength=0.5)]),
        local=[LocalAdjustment(mask=MaskSpec.of(LinearGradientMask()),
                               tone=ToneParams(exposure_ev=-0.5))])
    assert np.abs(render(img, p, tile=256) - render(img, p, tile=0)).max() < 1e-4


def test_small_preview_matches_the_full_picture():
    import cv2

    img = _hills(960, 1440)
    p = _light(sculpt=0.8, glow=0.5, glow_threshold=0.4,
               rays=[LightRays(x=0.5, y=0.0, strength=0.6)])
    small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    full = cv2.resize(render(img, p), (W, H), interpolation=cv2.INTER_AREA)
    assert np.abs(full - render(small, p)).mean() < 0.006


def _depth(h=H, w=W):
    yy = np.mgrid[0:h, 0:w][0] / h
    sky = (yy < 0.5).astype(np.float32)
    return {"sky": sky, "depth": np.where(sky > 0, 1, 1 - (yy - 0.5) * 2).astype(np.float32)}


def test_haze_grows_with_distance_and_leaves_sky_and_near_land():
    img = np.full((H, W, 3), 0.02, np.float32)
    img[: H // 2] = (0.6, 0.4, 0.3)
    out = render(img, _light(haze=0.6), _depth())
    add = luminance(out - img)
    far, mid, near = (add[int(y * H), W // 2] for y in (0.53, 0.7, 0.97))
    assert far > 1.5 * mid > 0 and near < 0.02 * far
    assert np.allclose(out[: H // 2 - 4], img[: H // 2 - 4], atol=1e-4)
    air = (out - img)[int(0.53 * H), W // 2]
    assert air[0] > air[1] > air[2]  # colour of the sky behind it


def test_haze_without_depth_changes_nothing_and_says_so():
    img = _hills()
    with pytest.warns(UserWarning, match="haze"):
        assert np.array_equal(render(img, _light(haze=0.6)), img)


def test_haze_and_masked_rays_agree_in_tiles():
    img = cv2.resize(_gap(), (900, 600))
    masks = _depth(600, 900)
    p = _light(haze=0.5, rays=[LightRays(x=0.5, y=0.0, strength=0.6, mask=MaskSpec.model_validate(
        {"components": [{"shape": {"type": "linear", "x0": 0.5, "y0": 0.6, "x1": 0.5,
                                   "y1": 0.8}}], "grow": -0.01}))])
    assert np.abs(render(img, p, masks, tile=256) - render(img, p, masks, tile=0)).max() < 1e-4


def test_glow_keeps_dark_neighbours_dark_and_their_colour():
    """Yellow bloom over a blue-grey cloud must not turn it into grey-green fog."""
    img = _gap()
    img[int(0.24 * H):] = (0.018, 0.02, 0.03)
    out = render(img, _light(glow=0.3))
    at = (int(0.27 * H), W // 2)
    assert out[at][2] > out[at][1] and luminance(out)[at] < 2 * luminance(img)[at]
    haze = img.copy()
    haze[int(0.24 * H):] = (0.2, 0.16, 0.12)  # bright haze next to the gap does glow
    assert luminance(render(haze, _light(glow=0.3)))[at] > 1.15 * luminance(haze)[at]


def _cone(**kw):
    img = _gap()
    return luminance(render(img, _light(rays=[LightRays(x=0.5, y=0.0, strength=0.8, length=0.7,
                                                       **kw)])) - img)


def test_rays_can_be_aimed():
    y, left, right = int(0.45 * H), int(0.43 * W), int(0.57 * W)
    free, aimed = _cone(), _cone(aim_deg=60, spread_deg=40)  # down and to the right
    assert free[y, left] > 0.01
    assert aimed[y, right] > 3 * max(aimed[y, left], 1e-4)


def test_rays_stay_inside_their_mask():
    img = _gap()
    left = np.zeros((H, W), np.float32)
    left[:, : W // 2] = 1
    p = _light(rays=[LightRays(x=0.5, y=0.0, strength=0.8, length=0.7, mask="left")])
    add = luminance(render(img, p, {"left": left}) - img)
    y = int(0.45 * H)
    assert add[y, int(0.47 * W)] > 0.01 and abs(add[y, int(0.53 * W)]) < 1e-5


def test_beam_is_deeper_in_colour_where_it_is_faint():
    """Thin amber light over blue shade used to add up to grey (seen on a real hill)."""
    img = _gap()
    out = render(img, _light(rays=[LightRays(x=0.5, y=0.0, strength=0.8, length=0.7)])) - img
    row = out[int(0.45 * H)]
    y = luminance(row)
    strong, faint = y > 0.8 * y.max(), (y > 0.05 * y.max()) & (y < 0.2 * y.max())
    warm = [float((row[m][:, 0] / row[m][:, 2]).mean()) for m in (strong, faint)]
    assert warm[1] > 1.08 * warm[0]
    white = _gap()
    white[white > 0.06] = 0.9
    add = render(white, _light(rays=[LightRays(x=0.5, y=0.0, strength=0.8)])) - white
    assert np.allclose(add[..., 0], add[..., 2], atol=2e-3)  # white light stays white
