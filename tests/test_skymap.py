"""Sky alignment across cameras and lenses (lumora.multi.skymap) on rendered star fields."""

import json

import numpy as np
import pytest

from lumora.multi.skymap import (
    PROJECTIONS,
    Lens,
    SkyAlignment,
    align_sky,
    find_stars,
    match_rotation,
    rotation_angle_deg,
)
from tests.synthetic import render_sky, rotation_ypr, sky_catalog

CAT = sky_catalog()
FISH = Lens("equidistant", 216.5, 349.5, 349.5, 700, 700)  # 180 degree circular fisheye
W14 = Lens.from_focal_mm(14, 900, 600)
W35 = Lens.from_focal_mm(35, 900, 600)


@pytest.fixture(scope="module")
def three_cameras():
    """Fisheye at the zenith, a 14 mm and a 35 mm aimed at nearly the same patch of sky; the
    35 mm gathers more light (gain 2), the fisheye less."""
    cams = [(FISH, rotation_ypr(0, 90), 0.5), (W14, rotation_ypr(20, 35, 5), 1.0),
            (W35, rotation_ypr(28, 40, 15), 2.0)]
    stars = [find_stars(render_sky(lens, r, CAT, gain=g, seed=i))
             for i, (lens, r, g) in enumerate(cams)]
    return cams, stars


@pytest.mark.parametrize("projection", PROJECTIONS)
@pytest.mark.parametrize("k1", [0.0, -0.04])
def test_lens_round_trip(projection, k1):
    lens = Lens(projection, 300.0, 319.5, 239.5, 640, 480, k1=k1)
    rng = np.random.default_rng(1)
    xy = rng.uniform([0, 0], [639, 479], (200, 2))
    rays = lens.to_rays(xy)
    assert np.allclose(np.linalg.norm(rays, axis=1), 1)
    back, ok = lens.to_pixels(rays)
    assert ok.all()
    assert np.abs(back - xy).max() < 1e-6


def test_fisheye_reaches_90_degrees_at_the_circle_edge():
    edge = FISH.to_rays(np.array([[349.5 + 216.5 * np.pi / 2, 349.5]]))[0]
    assert edge[2] == pytest.approx(0.0, abs=1e-9) and edge[0] == pytest.approx(1.0)
    _, ok = W14.to_pixels(np.array([[0.0, 0.0, -1.0]]))
    assert not ok[0]  # behind a rectilinear lens


def test_find_stars_is_subpixel():
    lens = Lens("rectilinear", 600.0, 199.5, 149.5, 400, 300)
    stars = find_stars(render_sky(lens, rotation_ypr(10, 20), CAT, noise=0.0005))
    xy, ok = lens.to_pixels(CAT[0] @ rotation_ypr(10, 20).T)
    truth = xy[ok]
    d = np.linalg.norm(stars[:20, None, :2] - truth[None], axis=2).min(axis=1)
    assert np.median(d) < 0.25


def test_three_lenses_align_to_one_sky(three_cameras):
    cams, stars = three_cameras
    guesses = [FISH, Lens.from_focal_mm(14.4, 900, 600), Lens.from_focal_mm(34, 900, 600)]
    al = align_sky(stars, guesses)
    assert al.reference == 0  # the widest lens
    ref_r = cams[0][1]
    for f, (lens, r, _) in zip(al.frames, cams, strict=True):
        assert f.solved, f.note
        truth = ref_r @ r.T  # reference camera <- this camera
        # well under one pixel of the finest lens (0.04 deg/px for the 35 mm)
        assert rotation_angle_deg(f.R(), truth) < 0.02
        assert f.lens.focal_px == pytest.approx(lens.focal_px, rel=0.003)
        assert f.rms_px < 1.0
    assert al.frames[2].solved_against == 1  # the 35 mm attaches through the 14 mm
    assert al.frames[1].matched_stars >= 30 and al.frames[2].matched_stars >= 30


def test_alignment_maps_pixels_between_cameras(three_cameras):
    cams, stars = three_cameras
    al = align_sky(stars, [FISH, W14, W35])
    f35, ffish = al.frames[2], al.frames[0]
    xy35 = stars[2][:15, :2]
    xy_fish, ok = ffish.sky_to_pixels(f35.pixels_to_sky(xy35))
    assert ok.all()
    true_rays_world = W35.to_rays(xy35) @ cams[2][1]
    true_fish, _ = FISH.to_pixels(true_rays_world @ cams[0][1].T)
    assert np.abs(xy_fish - true_fish).max() < 0.3


def test_alignment_json_round_trip(three_cameras):
    _, stars = three_cameras
    al = align_sky(stars, [FISH, W14, W35])
    d = json.loads(json.dumps(al.to_json()))
    back = SkyAlignment.from_json(d)
    assert np.allclose(back.frames[2].R(), al.frames[2].R())
    assert back.frames[2].lens == al.frames[2].lens
    assert d["frames"][1]["pointing"] is not None


def test_untracked_fisheye_sequence_follows_the_sky():
    """A fixed fisheye 10 and 20 minutes later: the sky turned about the pole."""
    pole = rotation_ypr(0, 40)  # celestial pole 40 degrees up, straight ahead
    stars, truths = [], []
    for i, minutes in enumerate((0, 10, 20)):
        spin = rotation_ypr(0, 0, 0.25 * minutes)  # 15 degrees per hour about the pole axis
        sky_from_world = pole.T @ spin @ pole
        cam = rotation_ypr(0, 90) @ sky_from_world
        stars.append(find_stars(render_sky(FISH, cam, CAT, gain=0.5, seed=i)))
        truths.append(cam)
    al = align_sky(stars, [FISH] * 3, reference=0, fit_focal=False)
    for f, cam in zip(al.frames, truths, strict=True):
        assert f.solved
        assert rotation_angle_deg(f.R(), truths[0] @ cam.T) < 0.03


def test_lens_distortion_is_recovered():
    true = W14.with_(k1=-0.05)
    cams = [(FISH, rotation_ypr(0, 90)), (true, rotation_ypr(-30, 45, -8))]
    stars = [find_stars(render_sky(lens, r, CAT, seed=i), max_stars=400)
             for i, (lens, r) in enumerate(cams)]
    plain = align_sky(stars, [FISH, W14], reference=0, fit_k1=False)
    fitted = align_sky(stars, [FISH, W14], reference=0)
    assert fitted.frames[1].lens.k1 == pytest.approx(-0.05, abs=0.01)
    assert fitted.frames[1].rms_px < 1.3  # in 14 mm pixels, against coarser fisheye stars
    assert rotation_angle_deg(fitted.frames[1].R(), cams[0][1] @ cams[1][1].T) < 0.03
    # without the distortion term the fit is poor (rejected, or a clearly worse residual)
    assert not plain.frames[1].solved or plain.frames[1].rms_px > 2 * fitted.frames[1].rms_px


def test_frames_without_common_sky_stay_unsolved():
    a = find_stars(render_sky(W35, rotation_ypr(0, 30), CAT, seed=0))
    b = find_stars(render_sky(W35, rotation_ypr(180, 30), CAT, seed=1))
    al = align_sky([a, b], [W35, W35])
    assert al.frames[0].solved and not al.frames[1].solved
    assert "no star pattern" in al.frames[1].note
    assert match_rotation(a, W35, b, W35) is None


def test_align_sky_tool_writes_alignment(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_output

    fish_mm = FISH.focal_px * 36 / 700  # the focal length in mm that gives FISH
    cams = [(FISH, rotation_ypr(0, 90), 0.5, "equidistant", fish_mm),
            (W14, rotation_ypr(20, 35, 5), 1.0, None, 14.0),
            (W35, rotation_ypr(28, 40, 15), 2.0, None, 35.0)]
    frames = []
    for i, (lens, r, g, proj, focal) in enumerate(cams):
        p = write_output(render_sky(lens, r, CAT, gain=g, seed=i), tmp_path / f"cam{i}.tif")
        frames.append({"path": str(p), "focal_mm": focal,
                       **({"projection": proj} if proj else {})})
    out = tmp_path / "sky.json"
    res = run_tool("align_sky", {"frames": frames, "output_path": str(out)})
    assert res["solved"] == 3 and res["reference"] == 0
    doc = json.loads(out.read_text())
    al = SkyAlignment.from_json(doc)
    assert len(doc["files"]) == 3
    assert rotation_angle_deg(al.frames[2].R(), cams[0][1] @ cams[2][1].T) < 0.03
