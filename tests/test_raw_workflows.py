"""Tool workflows on RAW input (synthetic Bayer DNGs, no real photos).

The prepare_* tools read RAWs at half size and the executing tools at full size; these tests
make sure every multi-image and framing workflow survives that switch, LibRaw's decode
(demosaic, black/white levels, camera matrix) and file-based sequences end to end.
"""

import numpy as np
import pytest

from lumora.core.color import REC2020_TO_XYZ

pytest.importorskip("rawpy")

CAM = np.linalg.inv(REC2020_TO_XYZ)  # a camera whose native primaries are Rec.2020


def write_dngs(frames, tmp_path, stem):
    from tests.synthetic import write_synthetic_dng

    paths = []
    for i, f in enumerate(frames):
        h, w = f.shape[:2]
        f = f[: h - h % 2, : w - w % 2]  # whole Bayer quads
        xyz = np.clip(f, 0, 1) @ REC2020_TO_XYZ.T
        p = tmp_path / f"{stem}_{i}.dng"
        write_synthetic_dng(p, xyz.astype(np.float32), CAM)
        paths.append(str(p))
    return paths


@pytest.fixture
def night(tmp_path):
    from tests.synthetic import night_sequence

    frames, _ = night_sequence(n=5, h=120, w=160, sky=0.05, noise=0.002)
    return write_dngs(frames, tmp_path, "night")


def test_astro_stack_on_raws(night, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.raw import load

    info = run_tool("prepare_astro_stack", {"files": night})
    assert info["task"] == "astro_stack"
    res = run_tool("stack_astro", {"request": info["request"],
                                   "output_path": str(tmp_path / "stack.tif")})
    out = load(tmp_path / "stack.tif").data
    assert out.shape == load(night[0]).data.shape and np.isfinite(out).all()
    assert res["decided_by"] == "rule" and res["preview_path"]


def test_star_trails_on_raws(night, tmp_path):
    from lumora.agent.tools import run_tool

    info = run_tool("prepare_star_trails", {"files": night})
    res = run_tool("stack_star_trails", {"request": info["request"],
                                         "output_path": str(tmp_path / "trails.tif")})
    assert not res.get("rejected") and res["state"]["tool"] == "stack_star_trails"


def test_milky_way_and_framing_on_a_raw(tmp_path):
    from lumora.agent.tools import run_tool
    from tests.synthetic import milky_way_scene

    (path,) = write_dngs([milky_way_scene()[0]], tmp_path, "mw")
    info = run_tool("prepare_milky_way", {"input_path": path})
    res = run_tool("process_milky_way", {"request": info["request"],
                                         "output_path": str(tmp_path / "mw.tif")})
    assert res["next"]["input_path"] == str(tmp_path / "mw.tif")
    framed = run_tool("auto_framing", {"input_path": path,
                                       "output_path": str(tmp_path / "framed.jpg")})
    assert framed["decided_by"] == "rule" and (tmp_path / "framed.jpg").exists()


def test_hdr_on_raws(tmp_path):
    from lumora.agent.tools import run_tool
    from tests.synthetic import bracket, hdr_scene

    t = [0.25, 1.0, 4.0]
    files = write_dngs(bracket(hdr_scene(), t), tmp_path, "hdr")
    info = run_tool("prepare_hdr", {"files": files, "exposures": t})
    res = run_tool("merge_hdr", {"request": info["request"], "align": False,
                                 "output_path": str(tmp_path / "hdr.tif")})
    assert res["plan"]["mode"] == "radiance" and res["preview_path"]


def test_panorama_on_raws(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.raw import load
    from tests.synthetic import pano_frames, pano_world

    frames, _ = pano_frames(pano_world(), [0.0, 30.0, 60.0], size=(240, 320))
    files = write_dngs(frames, tmp_path, "pano")
    info = run_tool("prepare_panorama", {"files": files})  # cameras from half-size decodes
    res = run_tool("stitch_panorama", {"request": info["request"],
                                       "output_path": str(tmp_path / "pano.tif")})
    assert res["kept"] == [0, 1, 2]
    h, w = load(files[0]).data.shape[:2]
    assert res["size"][1] > 1.5 * w  # rendered at full resolution
