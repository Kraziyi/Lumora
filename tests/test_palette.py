"""PaletteParams: a big colour grade that stays natural (2026-12-25: the violet-gold palette
was right, the amount too high, and hue bands left patches with edges in the clouds)."""

import numpy as np
import pytest

from lumora.core.color import rgb_to_lab, srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import EditParams, PaletteParams
from lumora.single.palette import apply_palette, oklab_hue, to_oklab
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
    p = PaletteParams(amount=1, warm_hue=warm, cool_hue=cool, saturation=0.3)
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
