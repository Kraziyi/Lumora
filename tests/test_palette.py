"""PaletteParams: a big colour grade that stays natural (2026-12-25: the violet-gold palette
was right, the amount too high, and hue bands left patches with edges in the clouds)."""

import numpy as np
import pytest

from lumora.core.color import rgb_to_lab, srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import EditParams, PaletteParams
from lumora.single.palette import apply_palette, from_oklab, oklab_hue, to_oklab
from lumora.single.render import render, render_global_color


def _work(srgb) -> np.ndarray:
    return srgb_to_work(srgb_to_linear(np.asarray(srgb, np.float32).reshape(1, -1, 3)))


def _hue(img: np.ndarray) -> np.ndarray:
    lab = to_oklab(img)
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360


PINK, BLUE, LEAF, GREY = (0.95, 0.6, 0.65), (0.4, 0.5, 0.68), (0.55, 0.62, 0.2), (0.5, 0.5, 0.5)
VIOLET_GOLD = PaletteParams(amount=1)


def _apart(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def test_warm_light_goes_gold_and_cool_light_violet():
    img = _work([PINK, BLUE])
    pink, blue = _hue(apply_palette(img, VIOLET_GOLD))[0]
    was = _hue(img)[0]
    gold, violet = oklab_hue(28), oklab_hue(276)
    assert _apart(pink, gold) < 0.5 * _apart(was[0], gold)
    assert _apart(blue, violet) < 0.5 * _apart(was[1], violet)


def test_greys_leaves_and_lightness_stay():
    img = _work([PINK, BLUE, LEAF, GREY])
    a, b = rgb_to_lab(img)[0], rgb_to_lab(apply_palette(img, VIOLET_GOLD))[0]
    assert np.abs(a[3] - b[3]).max() < 0.2
    assert np.hypot(*(a[2] - b[2])[1:]) < 6
    assert np.abs(a[:, 0] - b[:, 0]).max() < 3


@pytest.mark.parametrize("warm,cool", [(28, 276), (30, 192), (335, 225)])
def test_a_smooth_sky_gets_no_edges(warm, cool):
    """Any smooth path through the colours stays smooth: no step grows much."""
    p = PaletteParams(amount=1, warm_hue_deg=warm, cool_hue_deg=cool, saturation=0.3)
    t = np.linspace(0, 1, 2000)[:, None]
    ends = [PINK, BLUE, (0.97, 0.85, 0.6), (0.5, 0.45, 0.6), LEAF, (0.35, 0.6, 0.65)]
    for i, a in enumerate(ends):
        for b in ends[i + 1:]:
            img = _work((1 - t) * np.array(a) + t * np.array(b))
            before = np.linalg.norm(np.diff(rgb_to_lab(img)[0], axis=0), axis=1)
            after = np.linalg.norm(np.diff(rgb_to_lab(apply_palette(img, p))[0], axis=0), axis=1)
            assert after.max() < 4 * before.max(), (a, b)


def test_amount_zero_is_the_photo_and_more_goes_further_the_same_way():
    img = _work([PINK, BLUE])
    assert apply_palette(img, PaletteParams(amount=0, saturation=1)) is img
    steps = [_hue(apply_palette(img, PaletteParams(amount=a)))[0] for a in (0, 0.3, 0.6, 1)]
    for i, target in enumerate((oklab_hue(28), oklab_hue(276))):
        left = [_apart(s[i], target) for s in steps]
        assert left == sorted(left, reverse=True) and left[-1] > 0


def test_balance_moves_where_warm_begins():
    """A blue dusk has hardly any warm colour; its pinkish greys are the warm light."""
    img = _work([(0.52, 0.5, 0.56)])
    cool, warm = (_hue(apply_palette(img, PaletteParams(amount=1, balance=b)))[0, 0]
                  for b in (-1, 1))
    gold = oklab_hue(28)
    assert _apart(warm, gold) < _apart(cool, gold) - 10


def test_highlights_above_white_and_tiles():
    rng = np.random.default_rng(0)
    img = (rng.random((300, 420, 3)) * 3).astype(np.float32)
    out = apply_palette(img, VIOLET_GOLD)
    assert np.isfinite(out).all() and out.max() > 1.5
    p = EditParams(palette=VIOLET_GOLD)
    np.testing.assert_allclose(render(img, p, tile=128), render(img, p, tile=0), atol=1e-5)
    # the baked LUT has it too
    small = _work([PINK, BLUE])
    assert np.abs(render_global_color(small, p) - render_global_color(small, EditParams())
                  ).max() > 0.01


def test_a_noisy_pink_cloud_does_not_split():
    """2026-12-25: at 0.7 a pink cloud broke into orange-red and violet along its noise."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 20000)[:, None]
    for hue in (-60, -35, -10, 15):
        at = np.radians(hue)
        lab = np.concatenate([np.full_like(t, .76), .10 * np.cos(at) + 0 * t,
                              .10 * np.sin(at) + 0 * t], axis=1)
        lab[:, 1:] += rng.normal(0, .008, (len(t), 2))
        img = from_oklab(lab[None].astype(np.float32)).astype(np.float32)
        a, b = to_oklab(img)[0], to_oklab(apply_palette(img, PaletteParams(amount=.7)))[0]
        assert b[:, 1:].std(axis=0).max() < 1.6 * a[:, 1:].std(axis=0).max(), hue


def test_pink_stays_pink_beside_the_gold():
    pink = from_oklab(np.array([[[.76, .110, -.019]]], np.float32)).astype(np.float32)
    assert _apart(_hue(apply_palette(pink, PaletteParams(amount=.7)))[0, 0], 0) < 10


def test_shade_takes_the_orange_out_of_dark_cloud_and_keeps_the_lit_gold():
    """2026-12-25: golden photos stayed orange-brown beside the violet dusk of the same set."""
    def cloud(light):  # one orange, lit and in the shade
        return from_oklab(np.array([[[light, .05, .08]]], np.float32)).astype(np.float32)

    p = PaletteParams(amount=.7, shade=1)
    lit, dark = (to_oklab(apply_palette(cloud(x), p))[0, 0] for x in (.96, .5))
    was = np.hypot(.05, .08)
    assert np.hypot(*lit[1:]) > .95 * was
    assert np.hypot(*dark[1:]) < .5 * was
    assert dark[2] < .3 * .08  # hardly yellow any more
    assert dark[0] == pytest.approx(.5, abs=.01)
    ramp = from_oklab(np.stack([np.linspace(.3, 1, 500), np.full(500, .05), np.full(500, .08)],
                               axis=1)[None].astype(np.float32)).astype(np.float32)
    steps = np.abs(np.diff(to_oklab(apply_palette(ramp, p))[0, :, 1:], axis=0))
    assert steps.max() < .001


def test_shade_leaves_blue_and_grey_alone():
    img = _work([BLUE, GREY, LEAF])
    np.testing.assert_allclose(apply_palette(img, PaletteParams(amount=1, shade=1)),
                               apply_palette(img, PaletteParams(amount=1)), atol=.02)
