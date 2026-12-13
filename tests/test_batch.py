"""Batch work over many photos: sync one photo's look to others, export many at once."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from lumora.ai.session import EditSession
from tests.synthetic import gradient_sky_scene


@pytest.fixture
def photos(tmp_path):
    out = []
    for i in range(3):
        p = tmp_path / f"p{i}.png"
        img = (np.clip(gradient_sky_scene(48, 64, seed=i), 0, 1) ** (1 / 2.2) * 255)
        cv2.imwrite(str(p), cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR))
        out.append(p)
    return out


def _source(photo):
    s = EditSession.open(photo)
    s.tweak({"tone.contrast": 0.3, "color.vibrance": 0.2, "geometry.rotate_deg": 2.0},
            lock=False)
    return s


def test_sync_copies_sections_but_not_geometry(photos):
    from lumora.ai.batch import sync

    src = _source(photos[0])
    res = sync(photos[0], photos[1:])
    assert [r["image"] for r in res] == [str(p) for p in photos[1:]]
    for p in photos[1:]:
        t = EditSession.open(p)
        head = t.node()
        assert head.kind == "sync" and head.by == "user"
        assert head.extra["from"] == str(photos[0]) and head.extra["node"] == src.node().id
        assert t.current().tone.contrast == pytest.approx(0.3)
        assert t.current().color.vibrance == pytest.approx(0.2)
        assert t.current().geometry.rotate_deg == 0.0  # framing is per photo
        assert "tone" in head.extra["sections"] and "geometry" not in head.extra["sections"]


def test_sync_only_and_target_locks(photos):
    from lumora.ai.batch import sync

    _source(photos[0])
    t = EditSession.open(photos[1])
    t.tweak({"tone.contrast": -0.1})  # the photographer's own value, locked
    sync(photos[0], [photos[1]], only=["tone", "color"])
    t = EditSession.open(photos[1])
    assert t.current().tone.contrast == pytest.approx(-0.1)  # locked field kept
    assert t.current().color.vibrance == pytest.approx(0.2)
    assert "tone.contrast" in t.node().extra["kept_locked"]


def test_sync_rejects_unknown_section(photos):
    from lumora.ai.batch import sync

    _source(photos[0])
    with pytest.raises(ValueError, match="unknown section 'tonee'"):
        sync(photos[0], [photos[1]], only=["tonee"])


def test_export_many_continues_past_a_bad_file(photos, tmp_path):
    from lumora.ai.batch import export

    _source(photos[0])
    missing = tmp_path / "gone.png"
    res = export([photos[0], missing, photos[1]], tmp_path / "out", fmt="jpg", max_side=32)
    ok = [r for r in res if "output" in r]
    bad = [r for r in res if "error" in r]
    assert len(ok) == 2 and len(bad) == 1 and "gone.png" in bad[0]["error"]
    for r in ok:
        img = cv2.imread(r["output"])
        assert img is not None and max(img.shape[:2]) == 32
    assert (tmp_path / "out" / "p0.jpg").exists()


def test_export_never_overwrites_a_source(photos, tmp_path):
    from lumora.ai.batch import export

    res = export([photos[0]], photos[0].parent, fmt="png")
    assert "error" in res[0] and "source" in res[0]["error"]


def test_tools_registered():
    from lumora.agent.tools import REGISTRY

    assert REGISTRY["edit_sync"].category == "ai"
    assert REGISTRY["edit_export_many"].category == "export"
