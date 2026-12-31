"""Optional H-alpha / emission-nebula enhancement (issue #84): only the user's own pixels,
boosted where a guide says emission exists."""

import json

import cv2
import numpy as np
import pytest

from lumora.single.emission import enhance_emission
from tests.synthetic import emission_scene


def _red_excess(img):
    """R - (2G - B) on a starless, smoothed copy: the scene's continuum maps to 0."""
    k = np.ones((5, 5), np.uint8)
    s = np.dstack([cv2.GaussianBlur(cv2.morphologyEx(img[..., c], cv2.MORPH_OPEN, k),
                                    (0, 0), 3) for c in range(3)])
    return s[..., 0] - (2 * s[..., 1] - s[..., 2])


def _neb_core(parts):
    return parts["nebula"] > 0.5 * parts["nebula"].max()


# ---- acceptance tests from the issue --------------------------------------------------------

@pytest.mark.parametrize("use_guide", [True, False])
def test_only_the_nebula_changes(use_guide):
    img, parts = emission_scene()
    guide = parts["guide"] if use_guide else None
    out, add, rep = enhance_emission(img, 4.0, guide=guide)
    core = _neb_core(parts)
    gain = (_red_excess(out) - _red_excess(img))[core].mean()
    assert gain > 2.0 * parts["nebula"][core].mean()
    # warm star cloud and plain background: within tolerance
    lum_add = add.mean(axis=2)
    # with a guide the cloud is untouched; without one only the continuum fit separates it
    limit = 0.05 if use_guide else 0.15
    assert lum_add[parts["cloud"]].mean() < limit * lum_add[core].mean()
    far = parts["guide"] == 0 if use_guide else (parts["nebula"] < 1e-5) & ~parts["cloud"]
    assert np.abs(add[far]).mean() < (0.1 if use_guide else 0.25) * add[core].mean()
    if use_guide:
        assert np.abs(add[parts["guide"] == 0]).max() < 1e-4
    assert rep["snr"] > 5 and 330 < rep["hue_deg"] or rep["hue_deg"] < 15


def test_strength_zero_is_bit_identical():
    img, parts = emission_scene()
    out, add, rep = enhance_emission(img, 0.0, guide=parts["guide"])
    assert out is img or np.array_equal(out, img)
    assert not add.any() and rep["warnings"] == []


def test_stars_in_the_nebula_keep_their_hue():
    from lumora.single.stars import star_layer

    img, parts = emission_scene()
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    star = 0.5 * np.exp(-((yy - 96) ** 2 + (xx - 96) ** 2) / (2 * 1.1 ** 2))
    img = img + star[..., None] * np.array([1.0, 0.85, 0.7], np.float32)  # warm star
    out, _, _ = enhance_emission(img, 5.5, guide=parts["guide"])

    def hue(a):
        s = star_layer(a)[90:103, 90:103].reshape(-1, 3).sum(axis=0)
        return np.degrees(np.arctan2(np.sqrt(3) * (s[1] - s[2]), 2 * s[0] - s[1] - s[2]))

    assert abs(hue(out) - hue(img)) < 5


def test_guide_values_never_appear_in_the_output():
    rng = np.random.default_rng(3)
    noise = (0.02 + rng.normal(0, 0.003, (240, 320, 3))).astype(np.float32)
    _, parts = emission_scene()
    out, add, _ = enhance_emission(noise, 5.5, guide=parts["guide"])
    # pure noise stays noise-level: the guide adds nothing where the input has no signal
    assert add[..., 0].mean() < 0.001 and add[..., 0].std() < 0.5 * 0.003
    assert out[..., 0].std() < 1.2 * noise[..., 0].std()
    # a scaled guide changes only how much, never adds structure of its own
    img, parts = emission_scene()
    _, a1, _ = enhance_emission(img, 4.0, guide=parts["guide"])
    _, a2, _ = enhance_emission(img, 4.0, guide=0.5 * parts["guide"])
    np.testing.assert_allclose(a2, 0.5 * a1, atol=1e-6)


def test_strength_is_monotonic_and_warns_when_airbrushed():
    img, parts = emission_scene()
    core = _neb_core(parts)
    gains = [(_red_excess(enhance_emission(img, k, guide=parts["guide"])[0]))[core].mean()
             for k in (1.0, 2.0, 4.0, 6.0)]
    assert all(b > a for a, b in zip(gains, gains[1:], strict=False))
    assert enhance_emission(img, 4.0, guide=parts["guide"])[2]["warnings"] == []
    assert enhance_emission(img, 8.0, guide=parts["guide"])[2]["warnings"]
    faint, fp = emission_scene(nebula=0.0003, noise=0.006)
    rep = enhance_emission(faint, 4.0, guide=fp["guide"])[2]
    assert rep["snr"] < 4 and any("SNR" in w for w in rep["warnings"])


def test_sky_mask_and_altitude_gate_protect_the_foreground():
    img, parts = emission_scene()
    sky = np.ones((240, 320), np.float32)
    sky[200:] = 0
    out, add, _ = enhance_emission(img, 5.5, sky=sky, exclude_low=0.2)
    np.testing.assert_array_equal(out[205:], img[205:])
    assert np.abs(add[165:195]).max() < 1e-4  # below the altitude gate
    assert add[_neb_core(parts)].mean() > 0


# ---- survey guide -------------------------------------------------------------------------------

def test_ang2pix_nest_is_equal_area_and_hierarchical():
    from lumora.single.emission import ang2pix_nest

    rng = np.random.default_rng(0)
    n = 200_000
    theta = np.arccos(rng.uniform(-1, 1, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    for nside in (1, 2, 4):
        counts = np.bincount(ang2pix_nest(nside, theta, phi), minlength=12 * nside ** 2)
        assert len(counts) == 12 * nside ** 2
        assert counts.min() > 0.85 * n / len(counts) and counts.max() < 1.15 * n / len(counts)
    np.testing.assert_array_equal(ang2pix_nest(8, theta, phi) // 4, ang2pix_nest(4, theta, phi))
    assert ang2pix_nest(1, np.array([0.01]), np.array([0.1]))[0] == 0  # north cap, face 0


def test_galactic_conversion_known_points():
    from lumora.single.emission import equatorial_to_galactic

    lon, lat = equatorial_to_galactic(np.array([266.40499]), np.array([-28.93617]))
    assert abs(lat[0]) < 0.1 and (lon[0] < 0.1 or lon[0] > 359.9)  # Galactic centre
    _, lat = equatorial_to_galactic(np.array([192.85948]), np.array([27.12825]))
    assert lat[0] > 89.9  # north Galactic pole


def _plane_map(nside=64):
    from lumora.single.emission import ang2pix_nest

    npix = 12 * nside ** 2
    # pixel centres approximately: sample many points and average per pixel
    rng = np.random.default_rng(1)
    th = np.arccos(rng.uniform(-1, 1, 40 * npix))
    ph = rng.uniform(0, 2 * np.pi, 40 * npix)
    pix = ang2pix_nest(nside, th, ph)
    b = 90 - np.degrees(th)
    val = 200 * np.exp(-(b / 4) ** 2) + 1  # Rayleigh, bright along the Galactic plane
    return np.bincount(pix, val, npix) / np.maximum(np.bincount(pix, None, npix), 1)


def test_survey_guide_follows_the_galactic_plane():
    from lumora.single.emission import equatorial_to_galactic, pixel_to_radec, survey_guide

    survey = _plane_map()
    # Cygnus, on the plane: l ~ 80
    plate = {"ra_deg": 310.0, "dec_deg": 42.0, "deg_per_px": 0.1, "rotation_deg": 0.0,
             "cx": 160.0, "cy": 120.0, "k1": 0.0}
    g = survey_guide(survey, plate, (240, 320))
    ys, xs = np.mgrid[0:240, 0:320]
    _, lat = equatorial_to_galactic(*pixel_to_radec(xs, ys, {**plate, "norm_px": 160}))
    assert g[np.abs(lat) < 2].mean() > 0.8
    assert g[np.abs(lat) > 12].max() < 0.05


def test_survey_loads_from_npy_and_fits(tmp_path):
    from lumora.single.emission import load_survey

    survey = _plane_map(nside=8)
    np.save(tmp_path / "s.npy", survey)
    np.testing.assert_array_equal(load_survey(str(tmp_path / "s.npy")), survey)
    fits = pytest.importorskip("astropy.io.fits")
    col = fits.Column(name="I", format="E", array=survey.astype(np.float32))
    hdu = fits.BinTableHDU.from_columns([col])
    hdu.header["ORDERING"] = "NESTED"
    hdu.writeto(tmp_path / "s.fits")
    np.testing.assert_allclose(load_survey(str(tmp_path / "s.fits")), survey, rtol=1e-6)


# ---- the decision and the tools -----------------------------------------------------------------

def test_request_and_rule_fallback():
    from lumora.ai.emission import EMISSION_TASK, build_emission_request

    img, parts = emission_scene()
    req = build_emission_request(img, guide=parts["guide"], guide_source="file")
    assert req.snr > 5 and req.guide == "file" and len(req.thumbnails) == 2
    plan = EMISSION_TASK.fallback(req)
    assert plan.strength == pytest.approx(4.0)
    no_guide = EMISSION_TASK.fallback(build_emission_request(img))
    assert no_guide.strength == 0  # off without a guide
    faint, fp = emission_scene(nebula=0.0003, noise=0.006)
    assert EMISSION_TASK.fallback(build_emission_request(faint, fp["guide"], "file")) \
        .strength == 0


def test_plan_is_bounded():
    from lumora.ai.emission import EMISSION_TASK, build_emission_request
    from lumora.ai.task import TaskError

    req = build_emission_request(emission_scene()[0])
    with pytest.raises(TaskError, match="strength"):
        EMISSION_TASK.parse(req, json.dumps({"strength": 12}))


@pytest.fixture
def neb_files(tmp_path):
    from lumora.core.frames import save_mask
    from lumora.core.io import write_linear_tiff

    img, parts = emission_scene()
    src = write_linear_tiff(img, tmp_path / "neb.tif")
    guide = save_mask(parts["guide"], tmp_path / "guide.png")
    return img, str(src), str(guide)


def test_enhance_tool_user_strength_rule_and_report(neb_files, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image

    img, src, guide = neb_files
    out = tmp_path / "o.tif"
    res = run_tool("enhance_emission_nebulae", {
        "input_path": src, "output_path": str(out), "guide": "file", "guide_path": guide,
        "strength": 5.5, "save_layers": True, "preview": None})
    assert res["decided_by"] == "user" and res["strength"] == 5.5
    assert res["snr"] > 5 and len(res["clip_pct"]) == 3 and res["warnings"] == []
    assert (tmp_path / "o_added.tif").exists()
    assert read_image(out).data[..., 0].sum() > img[..., 0].sum()
    off = run_tool("enhance_emission_nebulae", {
        "input_path": src, "output_path": str(tmp_path / "off.tif"), "preview": None})
    assert off["decided_by"] == "rule" and off["strength"] == 0
    np.testing.assert_array_equal(read_image(tmp_path / "off.tif").data, img)


def test_prepare_then_enhance_with_an_ai_plan(neb_files, tmp_path):
    from lumora.agent.tools import run_tool

    _, src, guide = neb_files
    info = run_tool("prepare_emission_nebulae", {"input_path": src, "guide": "file",
                                                 "guide_path": guide})
    assert info["task"] == "emission_nebulae" and len(info["images"]) == 2
    res = run_tool("enhance_emission_nebulae", {
        "request": info["request"], "plan": {"strength": 4.5, "reason": "clear Ha"},
        "decided_by": "claude", "output_path": str(tmp_path / "o.tif"), "preview": None})
    assert res["decided_by"] == "claude" and res["strength"] == 4.5
    bad = run_tool("enhance_emission_nebulae", {
        "request": info["request"], "plan": {"strength": 20},
        "output_path": str(tmp_path / "x.tif")})
    assert bad["rejected"]
