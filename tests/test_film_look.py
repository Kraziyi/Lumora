"""Film stocks, and grain and halation that belong to the photo rather than to its pixels."""

import cv2
import numpy as np
import pytest

from lumora.core.params import EditParams, FilmParams
from lumora.single.film import (
    GRAINS,
    STOCKS,
    add_grain,
    apply_film,
    grain_density,
    photo_scale,
)
from lumora.single.render import render


def _grey(h, w, v=0.18):
    return np.full((h, w, 3), v, np.float32)


def test_slide_film_keeps_greys_and_adds_contrast(stock="rvp"):
    steps = np.array([0.02, 0.18, 0.6, 1.0], np.float32)
    out = apply_film(np.repeat(steps[None, :, None], 3, 2), FilmParams(stock=stock))[0]
    assert np.ptp(out[1]) < 1e-3 and np.ptp(out[3]) < 1e-3
    assert out[3].mean() == pytest.approx(1, abs=1e-3)
    assert out[1].mean() == pytest.approx(STOCKS[stock].mid, abs=2e-3)
    assert out[0].mean() < 0.02 and out[2].mean() > 0.6  # an S-curve
    assert np.ptp(out[0]) < 0.004  # the film's tint in the shadows stays a trace


def test_velvia_has_the_colours_its_maker_published():
    """Chart colours (sRGB) and their a*, b* on Velvia 100: Fujifilm Research & Development 49
    (2004), fig. 2. A matrix and a curve come this near, no nearer."""
    from lumora.core.color import srgb_to_work, work_to_srgb
    from lumora.core.image import linear_to_srgb, srgb_to_linear

    chart = {(56, 61, 150): (30, -59), (70, 148, 73): (-45, 33.5), (175, 54, 60): (63.5, 44),
             (231, 199, 31): (2.7, 78.5), (187, 86, 149): (54, -16), (8, 133, 161): (-19, -37)}
    px = srgb_to_work(srgb_to_linear(np.float32([list(chart)]) / 255)).astype(np.float32)
    out = np.clip(work_to_srgb(apply_film(px, FilmParams(stock="rvp"))), 0, 1)
    ab = cv2.cvtColor(linear_to_srgb(out).astype(np.float32), cv2.COLOR_RGB2LAB)[0, :, 1:]
    want = np.array(list(chart.values()))
    assert np.abs(ab - want).max() < 13
    hue = np.degrees(np.angle(np.exp(1j * (np.arctan2(*ab.T[::-1]) - np.arctan2(*want.T[::-1])))))
    assert np.abs(hue).max() < 14


def test_every_stock_says_what_it_is():
    from lumora.ai.prompts import parameter_guide

    guide = "\n".join(parameter_guide()) if not isinstance(parameter_guide(), str) \
        else parameter_guide()
    for name, s in STOCKS.items():
        assert s.about in guide, name


def test_grain_in_the_preview_is_the_grain_of_the_export_seen_small():
    p = EditParams(film=FilmParams(stock="cool-slide", grain=0.5))
    full = render(_grey(1200, 4800), p)
    preview = render(_grey(256, 1024), p)
    seen = cv2.resize(full, (1024, 256), interpolation=cv2.INTER_AREA)
    assert preview.std() == pytest.approx(seen.std(), rel=0.25)
    assert full.std() > 1.5 * preview.std()  # dye clouds are larger than a pixel of the export


def test_halation_covers_the_same_part_of_the_photo_at_any_size():
    def spread(w):
        img = _grey(w // 2, w, 0.02)
        r = w // 40
        img[w // 4 - r:w // 4 + r, w // 2 - r:w // 2 + r] = 1.0
        on, off = (render(img, EditParams(film=FilmParams(stock="cool-slide", halation=h)))
                   for h in (1.0, 0.0))
        return ((on - off)[..., 0] > 0.002).mean()

    assert spread(600) == pytest.approx(spread(2400), rel=0.15)


@pytest.mark.parametrize(("um", "r", "g", "b"), [
    (11.65, 0.0145, 0.0140, 0.0098), (18.18, 0.0120, 0.0117, 0.0085)])
def test_grain_is_as_strong_as_on_the_measured_negative(um, r, g, b):
    # a scan of Kodak Gold 400 averaged to this many micrometres per pixel
    with photo_scale(36000 / um):
        n = grain_density(500, 500, seed=3)
    assert n.std((0, 1)) == pytest.approx([r, g, b], rel=0.15)
    c = np.corrcoef(n.reshape(-1, 3).T)
    assert c[0, 1] == pytest.approx(0.53, abs=0.08) and c[1, 2] == pytest.approx(0.67, abs=0.08)
    # neighbours belong together, pixels further away do not
    x = n[..., 1]
    near, far = ((x[:, k:] * x[:, :-k]).mean() / x.var() for k in (1, 4))
    assert 0.1 < near < 0.7 and abs(far) < 0.08


def test_grain_shows_in_mid_tones_and_hardly_in_white():
    p = FilmParams(grain=1.0)

    def seen(v):
        with photo_scale(2400):
            out = add_grain(_grey(300, 300, v), p)
        return (np.clip(out, 0, 1) ** (1 / 2.2)).mean(axis=2).std() * 255  # lightness

    dark, mid, light, white = (seen(v) for v in (0.004, 0.18, 0.6, 1.0))
    assert mid > 2 * dark and mid > 1.4 * light and light > 2 * white
    assert 2.5 < mid < 6  # levels of 255, as in lab scans


def test_each_film_has_its_own_grain_and_says_where_it_comes_from():
    with photo_scale(2400):
        n = {k: grain_density(300, 300, 1, k) for k in GRAINS}
    std = {k: v.mean(axis=2).std() for k, v in n.items()}
    assert std["ektar-100"] < 0.6 * std["gold-400"]
    assert std["ektar-100"] < std["gold-100"] < std["gold-400"]
    r, _, b = n["gold-100"].std((0, 1))
    assert r > 2 * b  # not the pattern of gold-400
    assert {v["basis"] for v in GRAINS.values()} <= {"measured", "estimated"}
    assert GRAINS["ektar-100"]["basis"] == "estimated"
    assert all(v["source"] for v in GRAINS.values())
    with pytest.raises(ValueError, match="gold-400"):
        add_grain(_grey(8, 8), FilmParams(grain=1, grain_film="nope"))


def test_grain_is_not_a_colourful_speckle():
    from lumora.core.color import work_to_srgb

    with photo_scale(2000):
        out = work_to_srgb(add_grain(_grey(300, 300, 0.3), FilmParams(grain=1.0)))
    c = np.corrcoef(out.reshape(-1, 3).T)
    assert c[0, 1] == pytest.approx(0.53, abs=0.08) and c[1, 2] == pytest.approx(0.67, abs=0.08)


def test_black_and_white_film_has_grey_grain():
    out = add_grain(_grey(100, 100), FilmParams(stock="mono-classic", grain=1.0))
    assert np.ptp(out, axis=2).max() < 1e-5 and out.std() > 0


def test_softness_takes_the_digital_edge_off_the_same_way_at_any_size():
    def edge(w):
        img = _grey(64, w, 0.1)
        img[:, w // 2:] = 0.8
        out = render(img, EditParams(film=FilmParams(softness=1.0)))
        row = out[32, :, 0]
        return ((row > 0.17) & (row < 0.73)).sum() / w

    assert edge(12000) == pytest.approx(edge(6000), rel=0.35)
    assert edge(12000) > 0


def test_softness_has_no_tile_seams():
    img = np.random.default_rng(0).random((300, 420, 3), np.float32)
    p = EditParams(film=FilmParams(softness=1.0, grain=0.7))
    with photo_scale(6000):
        np.testing.assert_allclose(render(img, p, tile=128), render(img, p, tile=0), atol=2e-3)


def test_a_cut_of_the_photo_has_the_grain_of_the_photo():
    p = FilmParams(stock="cool-slide", grain=0.5)
    whole = add_grain(_grey(400, 1800), p)
    alone = add_grain(_grey(400, 400), p)
    with photo_scale(1800):
        cut = add_grain(_grey(400, 400), p)
    assert cut.std() == pytest.approx(whole.std(), rel=0.05)
    assert alone.std() < 0.5 * whole.std()


def test_sharpening_leaves_grain_alone_and_skin_gets_it_too():
    film = FilmParams(stock="cool-slide", grain=0.5)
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
    p = EditParams(film=FilmParams(stock="cool-slide", grain=1.0, halation=0.5))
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

    clean = gain({"stock": "cool-slide"})
    assert gain({"stock": "cool-slide", "grain": 1.0}) == pytest.approx(clean, abs=0.01)


def _guide(query):
    from lumora.playbooks import compose, grading_hints, load, lookup

    frags, _ = load()
    ids = lookup(frags, query)["ids"]
    return ids, "\n".join(grading_hints(compose(frags, ids)))


@pytest.mark.parametrize("query", [
    "snow scene as film", "雪地做成胶片感", "雾景 胶片颗粒", "人像 胶片感", "portrait, film look",
    "日落 胶片风格"])
def test_the_film_guide_joins_the_guide_of_the_scene(query):
    # whichever of the two matches better, the grading request gets both
    ids, hints = _guide(query)
    assert "look/film" in ids and len(ids) > 1, ids
    assert "own colours" in hints and "grain 0.7-0.8" in hints, hints


def test_the_film_guide_names_only_films_that_exist():
    import re

    from lumora.playbooks import load

    f = load()[0]["look/film"]
    text = " ".join([f.grading, f.notes, *f.pitfalls, *(s["why"] for s in f.steps)])
    named = set(re.findall(r"\b[a-z]+-(?:\d+|slide|negative|matte|classic|blue)\b", text))
    assert set(GRAINS) <= named <= set(GRAINS) | set(STOCKS), named


def test_snow_in_flat_light_may_keep_the_colour_of_the_sky():
    assert "flat light" in _guide("雪地")[1]


@pytest.mark.parametrize("query", ["Kodak Gold 400", "Pro 400H", "柯达 400", "富士 RDP", "胶片"])
def test_naming_a_film_finds_the_film_guide(query):
    assert _guide(query)[0] == ["look/film"]


def test_the_two_grains_say_which_one_is_for_film():
    from lumora.ai.prompts import parameter_guide

    line = next(x for x in parameter_guide().splitlines()
                if x.lstrip("- ").startswith("effects.grain:"))
    assert "film.grain" in line
    assert "lumora.single" not in parameter_guide()


def test_a_weaker_look_does_not_weaken_the_grain():
    def grain(strength):
        on, off = (render(_grey(400, 600), EditParams(film=FilmParams(
            stock="cool-slide", strength=strength, grain=g))) for g in (1.0, 0.0))
        return (on / off - 1).std()

    assert grain(0.3) == pytest.approx(grain(1.0), rel=0.1)
    assert "not the grain" in FilmParams.model_fields["strength"].description
