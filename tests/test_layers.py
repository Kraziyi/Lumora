"""Layered PSD export (#13): 16-bit, masks, groups; the stack shows the finished picture."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.ai.session import EditSession
from lumora.core.io import encode_display, write_linear_tiff
from lumora.core.params import EditParams
from lumora.core.psd import PsdLayer, write_layered_psd
from tests.synthetic import landscape_scene

psd_tools = pytest.importorskip("psd_tools")


def stack(path) -> np.ndarray:
    """Every visible layer over the one below, the way Photoshop mixes them (0..1)."""
    psd = psd_tools.PSDImage.open(path)
    out = np.zeros((psd.height, psd.width, 3))
    for x in psd.descendants():
        if x.is_group() or not x.visible or (x.parent is not psd and not x.parent.visible):
            continue
        px = x.numpy("color")
        m = np.ones(px.shape[:2])
        if x.has_mask():
            m = _mask(x)
        at = np.s_[x.top:x.top + px.shape[0], x.left:x.left + px.shape[1]]
        out[at] = out[at] * (1 - m[..., None]) + px * m[..., None]
    return out


def _mask(layer) -> np.ndarray:
    return layer.numpy("mask")[..., 0]


def edited(tmp_path, params: dict):
    src = write_linear_tiff(landscape_scene()[0], tmp_path / "lake.tif")
    s = EditSession.open(src)
    s._ensure_root()
    s.add_node("user", params=EditParams.model_validate(params), by="user")
    s.save()
    return src, s


LOCAL = [{"mask": "sky", "tone": {"exposure_ev": -0.7}},
         {"mask": {"components": [{"shape": {"type": "luminance", "lo": 0.0, "hi": 0.2}}]},
          "tone": {"exposure_ev": 0.6}, "amount": 0.5}]


@pytest.mark.parametrize("extra", [
    {}, {"geometry": {"rotate_deg": 2.0, "crop": [0.1, 0.1, 0.7, 0.8]},
         "lens": {"distortion": 0.3}}], ids=["plain", "straightened"])
def test_the_stack_is_the_finished_picture(tmp_path, extra):
    src, s = edited(tmp_path, {"tone": {"contrast": 0.2}, "local": LOCAL, **extra})
    r = run_tool("edit_export_layers", {"input_path": str(src),
                                        "output_path": str(tmp_path / "x.psd")})
    assert [x["name"] for x in r["layers"]] == ["Before the edit", "Edit", "1 sky",
                                                "2 luminance"]
    psd = psd_tools.PSDImage.open(r["output"])
    assert psd.depth == 16 and [g.name for g in psd if g.is_group()] == ["Local adjustments"]
    assert all(x.has_mask() for x in psd[2])
    from lumora.core.raw import load
    from lumora.single.render import render

    p = s.current()
    want = encode_display(render(load(src).data, p, masks=s._masks_for(p), device="cpu"),
                          np.uint16) / 65535
    np.testing.assert_allclose(psd.numpy()[..., :3], want, atol=2 / 65535)  # flattened picture
    diff = np.abs(stack(r["output"]) - want)
    assert diff.mean() < 0.002 and np.quantile(diff, 0.99) < 0.02
    assert np.abs(psd[1].numpy("color") - want).mean() > 0.01  # the masks do the rest


def test_cli_layers(tmp_path):
    from typer.testing import CliRunner

    from lumora.cli import app

    src, _ = edited(tmp_path, {})
    r = CliRunner().invoke(app, ["ai", "layers", str(src), str(tmp_path / "x.psd"),
                                 "--region", "sky", "--max-side", "80"])
    assert r.exit_code == 0, r.output
    assert psd_tools.PSDImage.open(tmp_path / "x.psd").size == (80, 60)


def test_regions_cut_the_picture_apart(tmp_path):
    src, _ = edited(tmp_path, {"tone": {"contrast": 0.2}})
    r = run_tool("edit_export_layers", {
        "input_path": str(src), "output_path": str(tmp_path / "x.psd"),
        "regions": ["sky", "foreground"], "color_space": "adobe-rgb"})
    group = psd_tools.PSDImage.open(r["output"])[-1]
    assert [x.name for x in group] == ["Sky", "Foreground"]
    sky, ground = (_mask(x) for x in group)
    assert sky[:20].mean() > 0.9 and sky[-20:].mean() < 0.1
    assert np.abs(sky + ground - 1).mean() < 0.05
    r = run_tool("edit_export_layers", {"input_path": str(src), "regions": ["cat"],
                                        "output_path": str(tmp_path / "x.psd")})
    assert r["rejected"] and "sky" in r["reason"]


def test_the_file_is_laid_out_like_photoshops(tmp_path):
    """Photoshop keeps 16-bit layers in an Lr16 block and leaves the 8-bit section empty."""
    img = landscape_scene()[0]
    p = write_layered_psd(iter([PsdLayer("A", img), PsdLayer("cut", img[10:50, 20:60], top=10,
                                                             left=20, visible=False)]),
                          tmp_path / "x.psd", img, space="display-p3")
    data = p.read_bytes()
    at = data.index(b"8BIMLr16")
    assert data[at - 8:at] == b"\0" * 8  # empty layer info, empty global mask
    psd = psd_tools.PSDImage.open(p)
    assert psd[1].bbox == (20, 10, 60, 50) and not psd[1].visible
    from psd_tools.constants import Resource

    from lumora.core.metadata import space_icc

    assert bytes(psd.image_resources.get_data(Resource.ICC_PROFILE)) == space_icc("display-p3")
    with pytest.raises(ValueError, match="max_side"):
        write_layered_psd([], tmp_path / "y.psd", np.zeros((1, 30_001, 3), np.float32))


def test_meteors_are_layers_of_their_own(tmp_path):
    from lumora.multi.meteors import composite_meteors_report
    from tests.test_meteors import _ratio_setup

    base, frames, mask, streaks = _ratio_setup()
    cuts = []
    out, report = composite_meteors_report(
        base, frames, streaks, mask, on_layer=lambda *a: cuts.append(a))
    assert [c[0] for c in cuts] == [m.id for m in report] and cuts
    again = base.astype(np.float32).copy()
    for _, top, left, px, m in cuts:
        h, w = m.shape
        assert h * w < base.shape[0] * base.shape[1]
        again[top:top + h, left:left + w][m > 0] = px[m > 0]
    np.testing.assert_array_equal(again, out)
    assert cv2.countNonZero(cuts[0][4]) > 0
