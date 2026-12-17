from datetime import datetime, timedelta

import numpy as np

from lumora.agent.tools import REGISTRY
from lumora.core.params import FilmParams
from lumora.cull.xmp import write_rating
from lumora.ingest.grouping import ShotInfo, group_shots
from lumora.single.film import apply_film
from lumora.single.gradient import remove_gradient


def test_grouping_bracket_and_timelapse():
    t0 = datetime(2026, 12, 12, 20)
    shots = [ShotInfo(f"b{i}", t0 + timedelta(seconds=i), ev=10 + 2 * i, exposure_s=0.01)
             for i in range(3)]
    t1 = t0 + timedelta(hours=1)
    shots += [ShotInfo(f"t{i}", t1 + timedelta(seconds=5 * i), ev=5, exposure_s=2)
              for i in range(40)]
    kinds = [g.kind for g in group_shots(shots)]
    assert kinds == ["bracket", "timelapse"]


def test_gradient_removal_flattens():
    h, w = 64, 96
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    img = np.ones((h, w, 3), np.float32) * 0.1 + 0.3 * x
    out = remove_gradient(img)
    assert out[:, -5:].mean() - out[:, :5].mean() < 0.03


def test_film_runs(scene):
    out = apply_film(scene, FilmParams(stock="warm-negative", grain=0.5, halation=0.3))
    assert out.shape == scene.shape and np.isfinite(out).all()


def test_xmp(tmp_path):
    p = tmp_path / "a.ARW"
    p.write_bytes(b"")
    side = write_rating(p, 4, label="Green", keywords=["milky way"])
    txt = side.read_text()
    assert 'xmp:Rating="4"' in txt and "milky way" in txt


def test_tool_schemas():
    assert {"render_image", "prepare_edit", "edit_render"} <= set(REGISTRY)
    assert "input_schema" in REGISTRY["prepare_edit"].schema()
