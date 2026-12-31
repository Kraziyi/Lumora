"""Film stocks, and grain and halation that belong to the photo rather than to its pixels."""

import cv2
import numpy as np
import pytest

from lumora.core.params import EditParams, FilmParams
from lumora.single.film import STOCKS, add_grain, apply_film, photo_scale
from lumora.single.render import render


def _grey(h, w, v=0.18):
    return np.full((h, w, 3), v, np.float32)


@pytest.mark.parametrize("stock", ["rvp", "rdp"])
def test_slide_film_keeps_greys_and_adds_contrast(stock):
    steps = np.array([0.02, 0.18, 0.6, 1.0], np.float32)
    out = apply_film(np.repeat(steps[None, :, None], 3, 2), FilmParams(stock=stock))[0]
    assert np.ptp(out[1]) < 1e-3 and np.ptp(out[3]) < 1e-3
    assert out[3].mean() == pytest.approx(1, abs=1e-3)
    assert out[1].mean() == pytest.approx(STOCKS[stock]["mid"], abs=2e-3)
    assert out[0].mean() < 0.02 and out[2].mean() > 0.6  # an S-curve
    assert np.ptp(out[0]) < 0.004  # the film's tint in the shadows stays a trace


def test_velvia_is_richer_than_provia_and_orange_stays_orange():
    px = np.array([[[0.10, 0.25, 0.08], [0.10, 0.2, 0.45], [0.7, 0.35, 0.1]]], np.float32)

    def colourful(x):
        return (x.max(-1) - x.min(-1)) / x.max(-1)

    rvp, rdp = (apply_film(px, FilmParams(stock=s)) for s in ("rvp", "rdp"))
    assert (colourful(rvp) > colourful(rdp) + 0.02).all()
    assert (colourful(rdp) > colourful(px)).all()
    # not lemon yellow: green against red hardly rises
    assert rvp[0, 2, 1] / rvp[0, 2, 0] < 0.5 + 0.03


def test_every_stock_says_what_it_is():
    from lumora.ai.prompts import parameter_guide

    guide = "\n".join(parameter_guide()) if not isinstance(parameter_guide(), str) \
        else parameter_guide()
    for name, s in STOCKS.items():
        assert s["about"] in guide, name


def test_grain_in_the_preview_is_the_grain_of_the_export_seen_small():
    p = EditParams(film=FilmParams(stock="rdp", grain=0.5))
    full = render(_grey(1200, 4800), p)
    preview = render(_grey(256, 1024), p)
    seen = cv2.resize(full, (1024, 256), interpolation=cv2.INTER_AREA)
    assert preview.std() == pytest.approx(seen.std(), rel=0.25)
    assert full.std() > 2 * preview.std()


def test_halation_covers_the_same_part_of_the_photo_at_any_size():
    def spread(w):
        img = _grey(w // 2, w, 0.02)
        r = w // 40
        img[w // 4 - r:w // 4 + r, w // 2 - r:w // 2 + r] = 1.0
        on, off = (render(img, EditParams(film=FilmParams(stock="cool-slide", halation=h)))
                   for h in (1.0, 0.0))
        return ((on - off)[..., 0] > 0.002).mean()

    assert spread(600) == pytest.approx(spread(2400), rel=0.15)


def test_a_cut_of_the_photo_has_the_grain_of_the_photo():
    p = FilmParams(stock="rdp", grain=0.5)
    whole = add_grain(_grey(400, 1800), p)
    alone = add_grain(_grey(400, 400), p)
    with photo_scale(1800):
        cut = add_grain(_grey(400, 400), p)
    assert cut.std() == pytest.approx(whole.std(), rel=0.05)
    assert alone.std() < 0.5 * whole.std()


def test_sharpening_leaves_grain_alone_and_skin_gets_it_too():
    film = FilmParams(stock="rdp", grain=0.5)
    img = _grey(200, 3600)
    plain = render(img, EditParams(film=film))
    sharp = render(img, EditParams.model_validate({
        "film": film.model_dump(), "detail": {"sharpen_amount": 0.8}}))
    np.testing.assert_allclose(sharp, plain, atol=1e-4)
    skin = np.zeros((200, 3600), np.float32)
    skin[:, :1800] = 1
    kept = render(img, EditParams.model_validate({
        "film": film.model_dump(), "protect": {"skin": 1.0}}), masks={"skin": skin})
    assert kept[:, 100:1700].std() == pytest.approx(kept[:, 1900:3500].std(), rel=0.05)


def test_coarse_grain_has_no_tile_seams():
    p = EditParams(film=FilmParams(stock="rvp", grain=1.0, halation=0.5))
    img = np.tile(np.linspace(0.02, 1, 600, dtype=np.float32)[None, :, None], (400, 1, 3))
    with photo_scale(9000):
        np.testing.assert_allclose(render(img, p, tile=160), render(img, p, tile=0), atol=2e-3)


def test_wanted_grain_is_not_reported_as_damage(tmp_path):
    from lumora.ai.session import EditSession
    from lumora.core.io import write_preview

    photo = tmp_path / "grey.png"
    ramp = np.linspace(0.15, 0.3, 1200, dtype=np.float32)[None, :, None]
    write_preview(np.tile(ramp, (800, 1, 3)), photo)
    s = EditSession.open(photo)

    def gain(film):
        node = s.tweak({f"film.{k}": v for k, v in film.items()})
        m = s.measure(getattr(node, "id", None))["metrics"]
        return next(g["noise_gain"] for g in m.values()
                    if isinstance(g, dict) and "noise_gain" in g)

    clean = gain({"stock": "rdp"})
    assert gain({"stock": "rdp", "grain": 1.0}) == pytest.approx(clean, abs=0.01)
