"""Photos laid out as strips of 35 mm film."""

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.multi.filmstrip import (
    FILM_H,
    FRAME_H,
    MARGIN,
    PERF_PITCH,
    plan_layout,
    split_rows,
)


@pytest.fixture
def photos(tmp_path):
    """Six flat photos, each in its own colour; the last one upright."""
    out = []
    for i in range(6):
        size = (400, 600) if i < 5 else (600, 400)
        img = np.zeros((*size, 3), np.uint8)
        img[:] = (30 + 30 * i, 120, 200 - 30 * i)
        p = tmp_path / f"p{i}.png"
        cv2.imwrite(str(p), img)
        out.append(str(p))
    return out


def _strips(photos, tmp_path, name="s.png", **kw):
    out = tmp_path / name
    res = run_tool("make_film_strips", {"files": photos, "output_path": str(out),
                                        "stocks": ["rvp"], "long_side": 1800, **kw})
    return res, cv2.imread(str(out))


def test_rows_are_even_and_in_order():
    assert split_rows(6, 2) == [[0, 1, 2], [3, 4, 5]]
    assert split_rows(5, 2) == [[0, 1, 2], [3, 4]]
    assert split_rows(2, 5) == [[0], [1]]


def test_layout_is_real_film():
    lay = plan_layout([1.5, 1.5, 0.8, 1.5, 1.5, 1.5], 2)
    assert lay.frames[0][2] == 36  # mm
    for x, _, length in lay.strips:
        assert length / PERF_PITCH == pytest.approx(round(length / PERF_PITCH))
        assert x >= MARGIN - 1e-6 and x + length <= lay.width - MARGIN + 1e-6
    for k, row in enumerate(lay.rows):
        x0, y0, length = lay.strips[k]
        ends = [x0]
        for i in row:
            x, y, w = lay.frames[i]
            assert x > ends[-1] and y == y0 + (FILM_H - FRAME_H) / 2
            ends.append(x + w)
        assert ends[-1] < x0 + length


def test_six_photos_two_strips_unchanged_colour(photos, tmp_path):
    res, img = _strips(photos, tmp_path, strength=0.0)
    assert max(res["size"]) == 1800 and [len(s["files"]) for s in res["strips"]] == [3, 3]
    lay = plan_layout([1.5] * 5 + [2 / 3], 2)
    px = 1800 / max(lay.width, lay.height)
    for i, (x, y, w) in lay.frames.items():
        got = img[int((y + FRAME_H / 2) * px), int((x + w / 2) * px)].astype(int)
        assert np.abs(got - cv2.imread(photos[i])[0, 0]).max() <= 2, i
    # a hole shows the table, the film between is nearly black
    x0, y0, _ = lay.strips[0]
    row = img[int((y0 + 3.4) * px)]
    assert row[int((x0 + PERF_PITCH / 2) * px)].min() > 235
    assert row[int((x0 + PERF_PITCH) * px)].max() < 25


def test_the_film_named_on_the_edge_colours_its_strip(photos, tmp_path):
    res, both = _strips(photos, tmp_path, stocks=["rvp", "rdp"])
    assert [s["edge_text"] for s in res["strips"]] == ["RVP 50", "RDP III"]
    _, rvp = _strips(photos, tmp_path, "a.png")
    half = both.shape[0] // 2 - 20
    assert np.array_equal(both[:half], rvp[:half])
    assert np.abs(both[half:].astype(int) - rvp[half:]).max() > 20
    _, text = _strips(photos, tmp_path, "b.png", edge_text="KRAZIYI 2026")
    assert not np.array_equal(text, rvp)


def test_crop_gives_real_frames_and_signature_sits_below(photos, tmp_path):
    logo = np.zeros((50, 80, 4), np.uint8)
    logo[10:40, 10:70, 3] = 255
    cv2.imwrite(str(tmp_path / "logo.png"), logo)
    square = np.full((500, 500, 3), 90, np.uint8)
    cv2.imwrite(photos[0], square)
    res, img = _strips(photos[:1], tmp_path, rows=1, fit="crop",
                       signature_path=str(tmp_path / "logo.png"))
    lay = plan_layout([500 / 333], 1, signature=True)
    px = 1800 / max(lay.width, lay.height)
    below = img[int((lay.strips[0][1] + FILM_H + 3) * px):]
    dark = np.argwhere(below.max(-1) < 40)
    assert len(dark) and dark[:, 1].min() > img.shape[1] / 2
    assert "enlarged" in res["notes"][-1]


def test_bad_input_is_refused(photos, tmp_path):
    with pytest.raises(ValueError, match="stocks"):
        _strips(photos, tmp_path, stocks=["rvp", "rdp", "rvp"])
    with pytest.raises(ValueError, match="unknown film stock"):
        _strips(photos, tmp_path, stocks=["nope"])
    with pytest.raises(ValueError, match="overwrite"):
        run_tool("make_film_strips", {"files": photos, "output_path": photos[0],
                                      "stocks": ["rvp"]})
