import numpy as np
import pytest

from lumora.core.color import (
    luminance,
    relative_shift_matrix,
    white_balance_matrix,
    white_xy,
    xy_to_temperature_tint,
)
from lumora.core.params import (
    ColorGradingParams,
    ColorParams,
    DetailParams,
    EditParams,
    EffectsParams,
    FilmParams,
    GeometryParams,
    GradeWheel,
    HSLBand,
    HSLParams,
    LensParams,
    PresenceParams,
    ToneCurve,
    ToneParams,
    WhiteBalanceParams,
)
from lumora.core.raw import as_shot_white
from lumora.single.color import _band_weights
from lumora.single.lut import LUT3D, apply_lut, bake, read_cube, write_cube
from lumora.single.render import render, render_global_color
from lumora.single.tone import pchip


def hf_energy(x):
    import cv2

    y = luminance(x) if x.ndim == 3 else x
    return float(np.abs(cv2.Laplacian(y.astype(np.float32), cv2.CV_32F)).mean())


# ---- colour science ------------------------------------------------------------------

@pytest.mark.parametrize("k,tint", [(2800, 0), (5500, 15), (9000, -20)])
def test_temperature_roundtrip(k, tint):
    kk, tt = xy_to_temperature_tint(*white_xy(k, tint))
    assert abs(kk - k) / k < 0.005 and abs(tt - tint) < 0.5


def test_as_shot_from_camera_matrix():
    # Camera == linear sRGB, as-shot multipliers equal to daylight ones -> D65-ish white.
    k, _ = as_shot_white(np.eye(3), [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert 6300 < k < 6700
    warm, _ = as_shot_white(np.eye(3), [1.0, 1.0, 1.0], [0.8, 1.0, 1.8])
    assert warm < 5000


def test_white_balance_identity_and_direction(scene):
    assert np.allclose(white_balance_matrix((5000, 5), (5000, 5)), np.eye(3), atol=1e-6)
    meta = {"as_shot_temperature_k": 5500, "as_shot_tint": 0}
    out = render(scene, EditParams(white_balance=WhiteBalanceParams(temperature_k=3200)),
                 meta=meta)
    # Declaring a tungsten scene cools the image.
    assert out[..., 2].mean() / out[..., 0].mean() > scene[..., 2].mean() / scene[..., 0].mean()


def test_relative_tint_magenta_lowers_green(scene):
    out = render(scene, EditParams(color=ColorParams(tint_shift=0.8)))
    assert out[..., 1].mean() < scene[..., 1].mean()
    assert np.allclose(relative_shift_matrix(0, 0), np.eye(3))


# ---- tone ------------------------------------------------------------------------------

def test_pchip_monotone_and_identity():
    s = pchip([(0.25, 0.15), (0.75, 0.85)])
    assert np.all(np.diff(s) >= -1e-9)
    assert np.allclose(pchip([(0, 0), (1, 1)]), np.linspace(0, 1, 4096))


def test_curve_identity_and_s_curve(scene):
    flat = render(scene, EditParams(curve=ToneCurve(master=[(0, 0), (1, 1)])))
    assert np.allclose(flat, scene, atol=2e-3)
    s = render(scene, EditParams(curve=ToneCurve(master=[(0.25, 0.15), (0.75, 0.85)])))
    assert s.std() > scene.std()


def test_red_curve_only_touches_red(scene):
    out = render(scene, EditParams(curve=ToneCurve(red=[(0.5, 0.65)])))
    assert out[..., 0].mean() > scene[..., 0].mean()
    assert np.allclose(out[..., 1:], scene[..., 1:], atol=2e-3)


def test_shadows_lift_dark_pixels(scene):
    out = render(scene * 0.1, EditParams(tone=ToneParams(shadows=1.0)))
    assert out.mean() > (scene * 0.1).mean()


# ---- colour ---------------------------------------------------------------------------

def test_hsl_weights_partition_of_unity():
    h = np.linspace(0, 359.9, 1000, dtype=np.float32)
    total = sum(_band_weights(h).values())
    assert np.allclose(total, 1.0, atol=1e-5)


def test_hsl_blue_desaturate_leaves_ground(scene):
    p = EditParams(hsl=HSLParams(blue=HSLBand(saturation=-1.0)))
    out = render(scene, p)
    sky, ground = slice(0, 40), slice(60, None)

    def chroma(x):
        return (x.max(axis=2) - x.min(axis=2)).mean()

    assert chroma(out[sky]) < 0.5 * chroma(scene[sky])
    assert abs(chroma(out[ground]) - chroma(scene[ground])) < 0.1 * chroma(scene[ground])


def test_grading_tints_shadows_blue(scene):
    p = EditParams(grading=ColorGradingParams(shadows=GradeWheel(hue_deg=220, saturation=1)))
    out = render(scene * 0.05, p)
    dark = scene * 0.05
    assert (out[..., 2] - out[..., 0]).mean() > (dark[..., 2] - dark[..., 0]).mean()


def test_saturation_minus_one_is_grey(scene):
    out = render(scene, EditParams(color=ColorParams(saturation=-1)))
    assert np.allclose(out[..., 0], out[..., 1], atol=1e-4)


# ---- presence / detail -------------------------------------------------------------------

def test_clarity_and_texture(scene):
    ground = slice(60, None)
    more = render(scene, EditParams(presence=PresenceParams(clarity=1.0)))
    assert more[ground].std() > scene[ground].std()
    smooth = render(scene, EditParams(presence=PresenceParams(texture=-1.0)))
    assert hf_energy(smooth[ground]) < hf_energy(scene[ground])


def test_dehaze_restores_contrast(scene):
    hazy = scene * 0.5 + 0.35
    out = render(hazy, EditParams(presence=PresenceParams(dehaze=0.8)))
    assert out.std() > hazy.std() * 1.2
    hazier = render(scene, EditParams(presence=PresenceParams(dehaze=-0.8)))
    assert hazier.std() < scene.std()


def test_sharpen_and_noise_reduction(rng):
    flat = np.full((64, 64, 3), 0.2, np.float32)
    noisy = np.clip(flat + rng.normal(0, 0.02, flat.shape).astype(np.float32), 0, 1)
    nr = render(noisy, EditParams(detail=DetailParams(noise_luminance=0.8, noise_color=0.8)))
    assert np.abs(nr - flat).mean() < 0.6 * np.abs(noisy - flat).mean()
    sharp = render(noisy, EditParams(detail=DetailParams(sharpen_amount=1.0)))
    assert hf_energy(sharp) > hf_energy(noisy)


# ---- lens / geometry / effects -------------------------------------------------------------

def test_lens_corrections(scene):
    h, w = scene.shape[:2]
    out = render(scene, EditParams(lens=LensParams(distortion=0.6, ca_red=0.5)))
    assert out.shape == scene.shape and np.isfinite(out).all()
    c = (h // 2, w // 2)
    assert np.allclose(out[c], scene[c], atol=0.02)
    flat = np.full((60, 90, 3), 0.2, np.float32)
    vig = render(flat, EditParams(lens=LensParams(vignetting=1.0)))
    assert vig[0, 0, 0] > 1.8 * vig[30, 45, 0]


def test_named_mask_follows_lens_warp(scene):
    mask = np.zeros(scene.shape[:2], np.float32)
    mask[:20] = 1
    from lumora.core.params import LocalAdjustment

    p = EditParams(lens=LensParams(distortion=1.0),
                   local=[LocalAdjustment(mask="sky", tone=ToneParams(exposure_ev=1))])
    out = render(scene, p, masks={"sky": mask})
    assert np.isfinite(out).all()


def test_geometry_crop_rotate_flip(scene):
    out = render(scene, EditParams(geometry=GeometryParams(crop=(0.25, 0.5, 0.5, 0.5))))
    assert out.shape == (48, 64, 3)
    rot = render(scene + 0.01, EditParams(geometry=GeometryParams(rotate_deg=10)))
    assert rot.shape == scene.shape and rot.min() > 0
    flip = render(scene, EditParams(geometry=GeometryParams(flip_h=True)))
    assert np.allclose(flip, scene[:, ::-1], atol=1e-6)


def test_post_crop_vignette_and_grain():
    flat = np.full((80, 120, 3), 0.3, np.float32)
    v = render(flat, EditParams(effects=EffectsParams(vignette=-0.8)))
    assert v[0, 0, 0] < 0.5 * v[40, 60, 0]
    assert np.isclose(v[40, 60, 0], 0.3, atol=1e-3)
    g1 = render(flat, EditParams(effects=EffectsParams(grain=0.5)))
    g2 = render(flat, EditParams(effects=EffectsParams(grain=0.5)))
    assert np.array_equal(g1, g2) and g1.std() > 0


# ---- LUTs / film -----------------------------------------------------------------------

def test_cube_roundtrip_identity(tmp_path, scene):
    path = write_cube(LUT3D.identity(17), tmp_path / "id.cube")
    lut = read_cube(path)
    assert np.allclose(apply_lut(scene, lut), scene, atol=2e-3)


def test_bake_matches_pointwise_render(tmp_path, scene):
    p = EditParams(color=ColorParams(saturation=0.4, temperature_shift=0.3),
                   curve=ToneCurve(master=[(0.3, 0.25), (0.7, 0.78)]))
    lut = bake(lambda x: render_global_color(x, p), 33)
    via_lut = apply_lut(scene, lut)
    direct = render(scene, p)
    assert np.abs(via_lut - direct).mean() < 0.01
    # and the LUT path in FilmParams uses it
    path = write_cube(lut, tmp_path / "look.cube")
    out = render(scene, EditParams(film=FilmParams(lut=str(path))))
    assert np.abs(out - direct).mean() < 0.01


def test_unknown_stock_raises(scene):
    with pytest.raises(ValueError):
        render(scene, EditParams(film=FilmParams(stock="nope")))


def test_lerp_full_params():
    a = EditParams(presence=PresenceParams(clarity=0), curve=ToneCurve())
    b = EditParams(presence=PresenceParams(clarity=1),
                   curve=ToneCurve(master=[(0.5, 0.6)]),
                   white_balance=WhiteBalanceParams(temperature_k=4000))
    m = a.lerp(b, 0.75)
    assert m.presence.clarity == 0.75 and m.curve.master and m.white_balance.temperature_k == 4000


def test_json_roundtrip():
    p = EditParams(hsl=HSLParams(aqua=HSLBand(hue=0.3)),
                   geometry=GeometryParams(crop=(0, 0, 1, 0.5)))
    assert EditParams.model_validate_json(p.model_dump_json()) == p


def test_cli_edit_and_bake(tmp_path, scene):
    from typer.testing import CliRunner

    from lumora.cli import app
    from lumora.core.io import read_image, write_tiff16

    src = write_tiff16(scene, tmp_path / "in.tif")
    look = tmp_path / "look.json"
    look.write_text(EditParams(tone=ToneParams(exposure_ev=1)).model_dump_json())
    runner = CliRunner()
    res = runner.invoke(app, ["edit", str(src), str(look), "--out", str(tmp_path / "o.tif")])
    assert res.exit_code == 0, res.output
    out = read_image(tmp_path / "o.tif").data
    assert out.mean() > 1.6 * read_image(src).data.mean()
    res = runner.invoke(app, ["bake-lut", str(look), "--out", str(tmp_path / "l.cube")])
    assert res.exit_code == 0 and read_cube(tmp_path / "l.cube").size == 33


def test_agent_tools_registered():
    from lumora.agent.tools import REGISTRY

    for name in ("render_image", "export_look_lut", "list_film_stocks"):
        assert name in REGISTRY
    assert "warm-negative" in REGISTRY["list_film_stocks"]({})
