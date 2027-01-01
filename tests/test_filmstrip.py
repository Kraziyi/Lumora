"""Photos joined into strips of 35 mm film."""

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.multi import film_letters
from lumora.multi import filmstrip as fs


@pytest.fixture
def photos(tmp_path):
    """Four flat wide photos, each in its own colour."""
    return [_photo(tmp_path / f"p{i}.png", 400, 600, (60 + 40 * i, 120, 200 - 30 * i))
            for i in range(4)]


def _photo(path, h, w, bgr):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bgr
    cv2.imwrite(str(path), img)
    return str(path)


def _strips(photos, tmp_path, name="s.png", **kw):
    out = tmp_path / name
    res = run_tool("make_film_strips", {"files": photos, "output_path": str(out),
                                        "films": ["RVP 50"], "long_side": 1800, "grain": 0, **kw})
    return res, cv2.imread(str(out))


def _middles(n, px, frame="full"):
    """Where the middle of each picture lies along the film, in pixels."""
    w, _, step = fs.FRAMES[frame]
    return [(fs.END + (step - w if frame == "half" else 0) / 2 + i * step + w / 2) * px
            for i in range(n)]


def test_rows_are_even_and_in_order():
    assert fs.split_rows(6, 2) == [[0, 1, 2], [3, 4, 5]]
    assert fs.split_rows(5, 2) == [[0, 1, 2], [3, 4]]
    assert fs.split_rows(2, 5) == [[0], [1]]


def test_wide_photos_join_into_one_level_strip(photos, tmp_path):
    res, img = _strips(photos, tmp_path, strength=0)
    h, w = img.shape[:2]
    assert w == 1800 and len(res["strips"]) == 1 and "notes" not in res
    px = w / fs.strip_length(4)
    top = fs.MARGIN * px
    for x, f in zip(_middles(4, px), photos, strict=True):
        got = img[int(top + fs.FILM_H / 2 * px), int(x)].astype(int)
        assert np.abs(got - cv2.imread(f)[0, 0]).max() <= 2
    # dark film between the pictures, no wider than on real film
    line = img[int(top + fs.FILM_H / 2 * px)].max(-1) < 60  # no picture is below 120
    edges = np.flatnonzero(np.diff(line.astype(int)))
    gaps = np.diff(edges)[1::2] / px
    assert len(gaps) == 3 and (1 < gaps).all() and (gaps < 2.4).all()
    # the film goes on past both ends of the sheet, and its holes never lose their rhythm
    assert line[0] and line[-1]
    holes = img[int(top + (fs.PERF_EDGE + fs.PERF_H / 2) * px)].min(-1) > 235
    starts = np.flatnonzero(np.diff(holes.astype(int)) == 1) / px
    assert np.allclose(np.diff(starts), fs.PERF_PITCH, atol=2 / px)
    assert len(starts) >= 8 * 4


def test_film_on_a_light_table_is_never_flat_black(photos, tmp_path):
    """Light from the holes and the table spills over the film; it is darkest far from both."""
    _, img = _strips(photos, tmp_path, strength=0)
    px = img.shape[1] / fs.strip_length(4)
    gap = (_middles(4, px)[0] + _middles(4, px)[1]) / 2
    row = int((fs.MARGIN + fs.PERF_EDGE + fs.PERF_H / 2) * px)
    line = img[row].astype(int).max(-1)
    between = np.array([line[max(0, int(x - .3 * px)):int(x + .3 * px)].min()
                        for x in np.arange(5, 150, fs.PERF_PITCH / 8) * px])
    between = between[between < 200]  # leaves the holes out
    deep = img[int((fs.MARGIN + fs.FILM_H / 2) * px), int(gap)].astype(int)
    assert 10 <= deep.max() < np.median(between) < 90
    assert line.max() > 245  # and the holes stay open, at their full size
    width = np.diff(np.flatnonzero(np.diff((line > 150).astype(int))))
    assert abs(np.median(width[width < 2.4 * px]) / px - fs.PERF_W) < 0.12


def test_each_film_has_its_own_base(photos, tmp_path):
    """Provia's unexposed film is navy on a light panel, Velvia 50's nearly neutral."""
    px = 1800 / fs.strip_length(4)
    at = np.s_[int((fs.MARGIN + fs.FILM_H / 2) * px), int(1 * px)]
    provia, velvia = (_strips(photos, tmp_path, films=[f])[1][at].astype(int)
                      for f in ("RDP III", "RVP 50"))
    assert provia[0] - provia[2] > 20 and velvia[0] - velvia[2] < 16


def test_upright_photos_join_into_a_strip_that_runs_down(tmp_path):
    photos = [_photo(tmp_path / f"u{i}.png", 600, 400, (60 + 60 * i, 120, 90)) for i in range(3)]
    res, img = _strips(photos, tmp_path, strength=0)
    h, w = img.shape[:2]
    assert h == 1800 > 2 * w
    px = h / fs.strip_length(3)
    for y, f in zip(_middles(3, px), photos, strict=True):
        got = img[int(y), w // 2].astype(int)
        assert np.abs(got - cv2.imread(f)[0, 0]).max() <= 2
    _, half = _strips(photos, tmp_path, "half.png", half_frame=True, strength=0)
    assert half.shape[1] == 1800 > half.shape[0]  # a half-frame camera: side by side


def test_upright_photos_are_not_turned_over(tmp_path):
    img = np.full((600, 400, 3), 60, np.uint8)
    img[:200] = (250, 120, 60)  # sky
    cv2.imwrite(str(tmp_path / "u.png"), img)
    _, got = _strips([str(tmp_path / "u.png")], tmp_path, strength=0)
    x, up, down = got.shape[1] // 2, got.shape[0] // 4, got.shape[0] * 3 // 4
    assert got[up, x, 0] > 200 and got[down, x].max() < 70


def test_the_film_named_decides_print_and_colour(photos, tmp_path):
    res, both = _strips(photos, tmp_path, films=["Velvia 50", "RDP"], rows=2)
    assert [s["edge_print"] for s in res["strips"]] == ["FUJI RVP50", "FUJI RDPIII"]
    assert "published" in res["strips"][0]["colour"] and "measured" in res["strips"][1]["colour"]
    assert res["strips"][1]["grain"].startswith("fujifilm-rdp/")
    res, hp5 = _strips(photos, tmp_path, "hp5.png", films=["HP5"])
    row = hp5[hp5.shape[0] // 2].astype(int)
    assert np.ptp(row, axis=-1).max() <= 6 and row[200].max() > 60  # no colour left
    res, _ = _strips(photos, tmp_path, "p.png", films=["Portra 400"])
    assert res["strips"][0]["colour"].startswith("none known") and "grade" in res["notes"][0]


def test_same_strip_at_every_size():
    film, edge = fs.find_edge("RDP")
    small, large = (fs.draw_sheet(
        [(film, edge, [np.full((*fs.picture_size(px, "full")[::-1], 3), .2, np.float32)] * 2)],
        px, 5) for px in (12, 36))
    seen = cv2.resize(large, small.shape[1::-1], interpolation=cv2.INTER_AREA)
    assert np.abs(small - seen).mean() < 0.01
    again = fs.draw_sheet([(film, edge, [np.full((*fs.picture_size(12, "full")[::-1], 3), .2,
                                                 np.float32)] * 2)], 12, 5)
    assert np.array_equal(small, again)


@pytest.mark.parametrize("film", [f for e in fs.EDGES.values() for f in e.films])
def test_every_film_prints_both_edges(film):
    from lumora.filmdata.schema import known_films

    name, edge = fs.find_edge(film)
    assert film in known_films()
    strip = fs._Film(name, edge, 2, 10, 20, "full")
    blank = strip.img.copy()
    strip.edge_print()
    inked = np.abs(strip.img - blank).max(-1) > 0.1
    n = round(fs.PERF_EDGE * 20)
    assert inked[:n].any() and inked[-n:].any()
    assert not inked[round(5.6 * 20):-round(5.6 * 20)].any()  # never on the pictures


def test_bar_code_reads_back():
    """DX edge code (ISO 1007): product, generation and frame number, with even parity."""
    blocks = fs.code_blocks(95, 7, 12, True)
    data = [int((6 + i, 1) in blocks) for i in range(22)]
    bits = "".join(map(str, data))
    assert int(bits[:7], 2) == 95 and int(bits[8:12], 2) == 7 and int(bits[12:18], 2) == 12
    assert bits[18] == "1" and sum(data) % 2 == 0


def test_letters_are_steps_on_lamp_print_and_smooth_elsewhere():
    steps = film_letters.draw("grid_chrome", "7", 70, 1 / 7, 1, 7)
    smooth = film_letters.draw("grid_chrome", "7", 70, 1 / 7, 1)
    assert steps.shape == (70, 60) or steps.shape[0] == 70
    lamps = steps[5::10, 5::10]
    assert set(np.unique(lamps)) <= {0.0, 1.0}
    assert np.array_equal(steps, np.kron(lamps, np.ones((10, 10)))[:, :steps.shape[1]])
    assert len(np.unique(smooth)) > 3


def test_crop_follows_the_chosen_point_and_signature_sits_below(tmp_path):
    img = np.full((800, 600, 3), 60, np.uint8)
    img[:150] = (40, 40, 220)
    square = str(tmp_path / "sq.png")
    cv2.imwrite(square, img[:600])
    logo = np.zeros((50, 80, 4), np.uint8)
    logo[10:40, 10:70, 3] = 255
    cv2.imwrite(str(tmp_path / "logo.png"), logo)
    res, top = _strips([square], tmp_path, centres=[[.5, 0]], strength=0,
                       signature_path=str(tmp_path / "logo.png"))
    _, low = _strips([square], tmp_path, "low.png", centres=[[.5, 1]], strength=0)
    px = 1800 / fs.strip_length(1)
    y, x = int((fs.MARGIN + 7) * px), 900
    assert top[y, x, 2] > 200 and low[y, x, 2] < 80
    below = top[int((fs.MARGIN + fs.FILM_H + 0.5) * px):]
    dark = np.argwhere(below.max(-1) < 40)
    assert len(dark) and dark[:, 1].min() > 900
    assert "enlarged" in res["notes"][-1]


def test_mixed_directions_lie_on_their_side_and_say_so(photos, tmp_path):
    photos[1] = _photo(tmp_path / "tall.png", 600, 400, (20, 200, 20))
    res, _ = _strips(photos, tmp_path)
    assert "on their side" in res["notes"][0]


def test_bad_input_is_refused(photos, tmp_path):
    with pytest.raises(ValueError, match="one film, or one for each"):
        _strips(photos, tmp_path, films=["RVP 50", "RDP", "HP5"], rows=2)
    with pytest.raises(ValueError, match="no edge print"):
        _strips(photos, tmp_path, films=["Phantom 3000"])
    with pytest.raises(ValueError, match="centres"):
        _strips(photos, tmp_path, centres=[[.5, .5]])
    with pytest.raises(ValueError, match="overwrite"):
        run_tool("make_film_strips", {"files": photos, "output_path": photos[0],
                                      "films": ["RVP 50"]})
