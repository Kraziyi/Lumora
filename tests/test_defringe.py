"""Purple/green fringe removal near high-contrast edges only (#127)."""

import numpy as np
import pytest

from lumora.core.color import luminance, rgb_to_lab
from lumora.core.params import EditParams, LensParams
from lumora.single.defringe import measure_fringing
from lumora.single.render import render

PURPLE = np.array([0.30, 0.08, 0.60], np.float32)
GREEN = np.array([0.06, 0.45, 0.16], np.float32)


def fringed(colour=PURPLE, width=2, h=200, w=300):
    """Dark branch and bright sky with a fringe between them, and a wide block of the same
    colour that is not a fringe (its own edge is a strong one too)."""
    img = np.full((h, w, 3), 0.9, np.float32)
    img[:, 100:110] = 0.02
    img[:, 100 - width:100] = colour
    img[:, 110:110 + width] = colour
    img[60:140, 200:270] = colour
    return img


def chroma(img):
    lab = rgb_to_lab(img)
    return np.hypot(lab[..., 1], lab[..., 2])


@pytest.mark.parametrize("colour,field", [(PURPLE, "defringe_purple"), (GREEN, "defringe_green")])
def test_fringe_loses_its_colour_and_wide_areas_keep_it(colour, field):
    img = fringed(colour)
    out = render(img, EditParams(lens=LensParams(**{field: 1.0})))
    fringe = np.s_[:, 98:100]
    assert chroma(out)[fringe].mean() < 0.3 * chroma(img)[fringe].mean()
    np.testing.assert_allclose(luminance(out), luminance(img), rtol=1e-3)
    block = np.s_[60:140, 200:270]
    assert np.abs(chroma(out)[block] / chroma(img)[block] - 1).mean() < 0.02
    half = render(img, EditParams(lens=LensParams(**{field: 0.5})))
    assert chroma(out)[fringe].mean() < chroma(half)[fringe].mean() < chroma(img)[fringe].mean()


def test_the_other_colour_and_zero_change_nothing():
    img = fringed()
    assert np.array_equal(render(img, EditParams(lens=LensParams())), img)
    np.testing.assert_allclose(render(img, EditParams(lens=LensParams(defringe_green=1.0))), img,
                               atol=1e-5)


def test_blue_sky_through_branches_keeps_its_colour():
    img = np.full((120, 200, 3), 0.01, np.float32)
    img[:, ::12] = img[:, 1::12] = img[:, 2::12] = (0.16, 0.32, 0.62)  # narrow gaps
    out = render(img, EditParams(lens=LensParams(defringe_purple=1.0, defringe_green=1.0)))
    assert np.abs(chroma(out) - chroma(img)).max() < 0.15 * chroma(img).max()


def test_only_inside_the_mask():
    img = fringed()
    mask = np.zeros(img.shape[:2], np.float32)
    mask[:100] = 1
    out = render(img, EditParams(lens=LensParams(defringe_purple=1.0, defringe_mask="top")),
                 masks={"top": mask})
    assert np.array_equal(out[101:], img[101:])
    assert chroma(out)[:99, 98:100].mean() < 0.3 * chroma(img)[:99, 98:100].mean()


def test_tiles_agree_with_the_whole_image():
    p = EditParams(lens=LensParams(defringe_purple=0.8, defringe_green=0.8, distortion=0.3))
    img = fringed()
    np.testing.assert_allclose(render(img, p, tile=64), render(img, p, tile=0), atol=1e-5)


def test_measurement_tells_fringes_from_purple_things():
    m = measure_fringing(fringed())
    assert m["purple"]["edge_pct"] > 10 and m["purple"]["chroma"] > 30
    assert m["green"]["edge_pct"] == 0 and m["green"]["worst"] == []
    x, _ = m["purple"]["worst"][0]
    assert abs(x - 0.35) < 0.08
    flower = np.full((200, 300, 3), 0.9, np.float32)
    flower[60:140, 100:200] = PURPLE
    assert measure_fringing(flower)["purple"]["edge_pct"] < 1


# ---- the decision --------------------------------------------------------------------------

def test_rule_follows_the_measurement():
    from lumora.ai.fringing import FRINGING_TASK, build_fringing_request

    plan = FRINGING_TASK.fallback(build_fringing_request(fringed()))
    assert plan.purple >= 0.5 and plan.green is None
    clean = np.full((200, 300, 3), 0.9, np.float32)
    clean[:, 100:110] = 0.02
    nothing = FRINGING_TASK.fallback(build_fringing_request(clean))
    assert nothing.purple is None and nothing.green is None
    held = build_fringing_request(fringed(), locked=["defringe_purple"])
    assert FRINGING_TASK.fallback(held).purple is None


def test_rule_leaves_faint_green_edges_of_foliage_alone():
    from lumora.ai.fringing import FRINGING_TASK, FringingRequest

    leaves = {"purple": {"edge_pct": 1.7, "chroma": 10.7}, "green": {"edge_pct": 5.5,
                                                                      "chroma": 16.7}}
    plan = FRINGING_TASK.fallback(FringingRequest(measured=leaves))
    assert plan.purple is None and plan.green is None


def test_tools_measure_decide_and_respect_the_photographer(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.ai.session import EditSession
    from lumora.core.io import write_linear_tiff

    path = tmp_path / "branch.tif"
    write_linear_tiff(fringed(), path)
    assert run_tool("measure_fringing", {"input_path": str(path)})["purple"]["edge_pct"] > 10
    auto = run_tool("auto_defringe", {"input_path": str(path)})
    assert auto["purple"] >= 0.5 and auto["decided_by"] == "rule"

    req = run_tool("prepare_defringe", {"input_path": str(path)})
    bad = run_tool("submit_defringe", {"request": req["request"], "plan": {
        "purple": 0.8, "mask": "nowhere"}})
    assert bad["rejected"] and "nowhere" in bad["reason"]
    ok = run_tool("submit_defringe", {"request": req["request"], "plan": {"purple": 0.8},
                                      "output_path": str(tmp_path / "out.jpg")})
    assert ok["purple"] == 0.8 and (tmp_path / "out.jpg").exists()

    EditSession.open(path).tweak({"lens.defringe_purple": 0.2})
    again = run_tool("auto_defringe", {"input_path": str(path)})
    assert again["purple"] == 0.2
