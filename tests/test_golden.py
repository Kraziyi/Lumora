"""Golden-image regression tests for deterministic pipelines.

Each test renders a fixed synthetic input with fixed parameters and compares to the stored
golden. When an intentional algorithm change alters output, regenerate with
`pytest --update-golden -k <name>`, look at the new image, and commit it with the change.
"""

import numpy as np
import pytest

from lumora.core.params import (
    ColorParams,
    EditParams,
    FilmParams,
    LightParams,
    LightRays,
    ToneParams,
)
from lumora.multi.hdr import fuse
from lumora.single.film import apply_film
from lumora.single.gradient import remove_gradient
from lumora.single.render import render
from tests.golden.harness import Tolerance, assert_golden, compare
from tests.synthetic import color_checker, gradient_sky_scene, gray_ramp, star_field


def test_harness_detects_change():
    a = gradient_sky_scene()
    assert compare(a, a).max_abs == 0
    assert not compare(a, a * 1.1).within(Tolerance())


def test_golden_render_tone_curve():
    p = EditParams(tone=ToneParams(exposure_ev=0.5, contrast=0.3, highlights=-0.4, shadows=0.3))
    assert_golden("render_tone_curve", render(gray_ramp(), p))


def test_golden_render_color():
    p = EditParams(color=ColorParams(temperature_shift=0.3, tint_shift=-0.1, saturation=0.2,
                                     vibrance=0.3))
    assert_golden("render_color", render(color_checker(), p))


def test_golden_light():
    """Sculpting, one aimed beam and glow over a synthetic sunset."""
    img = gradient_sky_scene()
    img[20:26, 40:60] = (1.0, 0.8, 0.5)
    p = EditParams(light=LightParams(sculpt=0.6, glow=0.3, glow_threshold=0.5, rays=[
        LightRays(x=0.4, y=0.0, strength=0.6, aim_deg=80, spread_deg=90)]))
    assert_golden("render_light", render(img, p))


def test_golden_film_no_grain():
    out = apply_film(color_checker(), FilmParams(stock="warm-negative", halation=0.0))
    assert_golden("film_warm_negative", out)


def test_golden_gradient_removal():
    h, w = 64, 96
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    img = star_field(h, w, n=20) + 0.15 * x
    assert_golden("gradient_removal", remove_gradient(img))


def test_golden_hdr_fuse():
    scene = gradient_sky_scene()
    frames = [scene * 0.25, scene, np.clip(scene * 4, 0, 1)]
    # OpenCV builds differ slightly across platforms; looser tolerance for this one.
    assert_golden("hdr_fuse", fuse(frames, align=False),
                  Tolerance(max_abs=3e-2, mean_abs=4e-3, min_psnr_db=40))


# ---- basic editing pipeline (one golden per stage group) -----------------------------

def _editing_cases():
    from lumora.core.params import (
        ColorGradingParams,
        DetailParams,
        EffectsParams,
        GeometryParams,
        GradeWheel,
        HSLBand,
        HSLParams,
        LensParams,
        LocalAdjustment,
        PresenceParams,
        ToneCurve,
        WhiteBalanceParams,
    )
    from lumora.masks.spec import (
        BrushMask,
        BrushStroke,
        ColorRangeMask,
        LinearGradientMask,
        LuminanceRangeMask,
        MaskComponent,
        MaskSpec,
        RadialGradientMask,
    )

    meta = {"as_shot_temperature_k": 5500.0, "as_shot_tint": 0.0}
    return {
        "edit_white_balance": (color_checker(), EditParams(
            white_balance=WhiteBalanceParams(temperature_k=4200, tint=10)), meta),
        "edit_curve_hsl_grading": (color_checker(), EditParams(
            curve=ToneCurve(master=[(0.25, 0.2), (0.75, 0.82)], blue=[(0.5, 0.55)]),
            hsl=HSLParams(orange=HSLBand(saturation=0.4, luminance=0.2),
                          blue=HSLBand(hue=-0.3, saturation=-0.3)),
            grading=ColorGradingParams(shadows=GradeWheel(hue_deg=210, saturation=0.5),
                                       highlights=GradeWheel(hue_deg=40, saturation=0.4))),
            None),
        "edit_presence": (gradient_sky_scene(), EditParams(
            presence=PresenceParams(clarity=0.6, texture=0.4, dehaze=0.4)), None),
        "edit_detail": (gradient_sky_scene(), EditParams(
            detail=DetailParams(noise_luminance=0.5, noise_color=0.5, sharpen_amount=0.8,
                                sharpen_masking=0.3)), None),
        "edit_lens_geometry_effects": (gradient_sky_scene(), EditParams(
            lens=LensParams(distortion=0.5, vignetting=0.4, ca_red=0.5, ca_blue=-0.5),
            geometry=GeometryParams(rotate_deg=4, crop=(0.05, 0.05, 0.9, 0.9)),
            effects=EffectsParams(vignette=-0.5, grain=0.3)), None),
        "edit_local_masks": (gradient_sky_scene(), EditParams(local=[
            LocalAdjustment(mask=MaskSpec.of(LinearGradientMask(y0=0, y1=0.5)),
                            tone=ToneParams(exposure_ev=-0.7)),
            LocalAdjustment(mask=MaskSpec(components=[
                MaskComponent(shape=RadialGradientMask(cx=0.3, cy=0.75, rx=0.2, ry=0.1)),
                MaskComponent(shape=LuminanceRangeMask(lo=0.4, hi=1.0), op="intersect")]),
                tone=ToneParams(exposure_ev=0.7)),
            LocalAdjustment(mask=MaskSpec.of(ColorRangeMask(samples=[(0.45, 0.58, 0.8)])),
                            color=ColorParams(saturation=0.5)),
            LocalAdjustment(mask=MaskSpec.of(BrushMask(strokes=[BrushStroke(
                points=[(0.1, 0.9), (0.9, 0.9)], size=0.04)])),
                tone=ToneParams(shadows=0.8)),
        ]), None),
    }


def test_golden_editing_pipeline():
    for name, (img, params, meta) in _editing_cases().items():
        assert_golden(name, render(img, params, meta=meta))


def test_golden_hdr_radiance_deghost():
    from lumora.multi.hdr import merge_radiance
    from tests.synthetic import bracket, hdr_scene

    frames = bracket(hdr_scene(), [0.25, 1.0, 4.0],
                     movers=[(35, 10), (35, 50), (35, 90)])
    assert_golden("hdr_radiance_deghost",
                  merge_radiance(frames, [0.25, 1.0, 4.0], align=False, ref_index=1,
                                 deghost=True))


def test_golden_hdr_fuse_deghost():
    from tests.synthetic import bracket, hdr_scene

    frames = bracket(hdr_scene(), [0.25, 1.0, 4.0],
                     movers=[(35, 10), (35, 50), (35, 90)])
    assert_golden("hdr_fuse_deghost",
                  fuse(frames, align=False, deghost=True, ref_index=1,
                       exposures=[0.25, 1.0, 4.0]),
                  Tolerance(max_abs=3e-2, mean_abs=4e-3, min_psnr_db=40))


def test_golden_focus_pyramid():
    from lumora.multi.focus import stack_pyramid
    from tests.synthetic import detail_scene, focus_bracket

    assert_golden("focus_pyramid",
                  stack_pyramid(focus_bracket(detail_scene(), n=3), align=False))


def test_golden_focus_areas():
    from lumora.multi.focus import FocusAreas, stack_areas
    from tests.synthetic import night_focus_pair

    frames, t = night_focus_pair(h=240, w=360, shift=(1.6, -1.1))
    out, _ = stack_areas(frames, FocusAreas(t["ground"], t["shared"],
                                            [(0, 1 - t["ground"]), (1, t["subject"])]))
    # sky, person and both focus zones; the alignment is fitted, so allow small
    # cross-platform differences
    assert_golden("focus_areas", out[70:190, 90:250],
                  Tolerance(max_abs=3e-2, mean_abs=1e-3, min_psnr_db=40))


def test_golden_astro_stack():
    from lumora.multi.astro_stack import stack_sky_and_ground
    from tests.synthetic import night_sequence

    frames, mask = night_sequence(n=5)
    # registration is iterative; allow small cross-platform differences
    assert_golden("astro_stack", stack_sky_and_ground(frames, mask, 0, "median")["composite"],
                  Tolerance(max_abs=3e-2, mean_abs=1e-3, min_psnr_db=40))


def test_golden_meteor_composite():
    from lumora.multi.astro_stack import stack_sky_and_ground
    from lumora.multi.meteors import composite_meteors, detect_streaks
    from tests.synthetic import add_streak, night_sequence

    frames, mask = night_sequence(n=5, noise=0.003)
    frames[2] = add_streak(frames[2], (30, 20), (90, 55), peak=0.5)
    base = stack_sky_and_ground(frames, mask, 0, "median")["composite"]
    out = composite_meteors(base, frames, detect_streaks(frames, mask), mask)
    assert_golden("meteor_composite", out, Tolerance(max_abs=3e-2, mean_abs=1e-3,
                                                     min_psnr_db=40))


def test_golden_timelapse_exposure_and_stabilise():
    from lumora.timelapse.deflicker import frame_brightness
    from lumora.timelapse.holygrail import exposure_gains
    from lumora.timelapse.stabilise import stabilise
    from tests.synthetic import timelapse_sequence

    frames, ev, _ = timelapse_sequence(n=16)
    gains = exposure_gains(frame_brightness(frames), ev, window=7, keep=0.5)
    assert_golden("timelapse_gains", np.repeat(gains[None, :, None], 3, axis=2) / 8.0)
    assert_golden("timelapse_stabilised", stabilise(frames, window=9)[8],
                  Tolerance(max_abs=3e-2, mean_abs=1e-3, min_psnr_db=40))


def test_golden_timelapse_even_light():
    """Gains for a dawn with rounded exposures in the EXIF, limited near the highlights."""
    from lumora.timelapse.exposure import checked_ev
    from lumora.timelapse.holygrail import exposure_gains
    from tests.test_timelapse_exposure import _stepless

    b, noted, _ = _stepless(n=48)
    ev, _ = checked_ev(b, noted)
    gains = exposure_gains(b, ev, window=9, keep=0.5,
                           highlights_log2=b + np.linspace(3.5, 4.9, 48))
    assert_golden("timelapse_even_light", np.repeat(gains[None, :, None], 3, axis=2) / 8.0)


def test_golden_milky_way():
    from lumora.ai.milky_way import MilkyWayPlan, execute_milky_way
    from tests.synthetic import milky_way_scene

    img, _, _ = milky_way_scene()
    plan = MilkyWayPlan(remove_gradient=True, gradient_degree=2, star_reduction=0.3,
                        horizon=[[0, 0.85], [1, 0.8]])
    assert_golden("milky_way", execute_milky_way(img, plan)["result"],
                  Tolerance(max_abs=3e-2, mean_abs=1e-3, min_psnr_db=40))


def test_golden_milky_way_keep_bright_stars():
    from lumora.ai.milky_way import MilkyWayPlan, execute_milky_way
    from tests.synthetic import power_law_sky

    img, _, _ = power_law_sky(160, 240, n=150)
    plan = MilkyWayPlan(remove_gradient=False, star_reduction=0.7, keep_bright_stars=0.03,
                        horizon=[[0, 0.85], [1, 0.8]])
    assert_golden("milky_way_keep_bright", execute_milky_way(img, plan)["result"],
                  Tolerance(max_abs=3e-2, mean_abs=1e-3, min_psnr_db=40))


def test_golden_extended_star_trails():
    from lumora.multi.trail_extend import extend_star_trails
    from tests.synthetic import turning_sky

    s = turning_sky(n=10, h=200, w=300, focal_px=125.0, step_deg=1.5, n_stars=2500)
    ground = np.median(s["frames"], axis=0).astype(np.float32)
    out, _ = extend_star_trails(s["frames"], s["seconds"], 70.0, s["mask"], ground,
                                focal_px=[120.0])
    assert_golden("extended_star_trails", out[:, ::2],
                  Tolerance(max_abs=6e-2, mean_abs=2e-3, min_psnr_db=38))


def test_golden_star_trails():
    from lumora.multi.startrail import star_trails
    from tests.synthetic import night_sequence

    frames, mask = night_sequence(n=6, rot_deg=0.8, shift=(0.0, 0.0), noise=0.002)
    out = star_trails(frames, None, mask, gap_steps=2, fade=0.3)["composite"]
    # registration is iterative; allow small cross-platform differences
    assert_golden("star_trails", out, Tolerance(max_abs=3e-2, mean_abs=1e-3, min_psnr_db=40))


def test_golden_panorama():
    from lumora.multi.panorama import render_panorama
    from tests.synthetic import pano_frames, pano_world
    from tests.test_panorama import true_model

    frames, f = pano_frames(pano_world(), [0.0, 30.0, 60.0], gains=[1.0, 1.2, 0.9])
    # known cameras: no feature detection, so the result only depends on warping, gain
    # compensation, seams and blending
    out = render_panorama(frames, true_model(frames, f, [0.0, 30.0, 60.0]),
                          projection="cylindrical")["panorama"]
    assert_golden("panorama", out, Tolerance(max_abs=5e-2, mean_abs=2e-3, min_psnr_db=38))


def test_golden_emission_enhancement():
    from lumora.single.emission import enhance_emission
    from tests.synthetic import emission_scene

    img, parts = emission_scene(h=120, w=160)
    out, _, _ = enhance_emission(img, 5.5, guide=parts["guide"])
    assert_golden("emission_enhancement", out)


def test_golden_horizon_glow_removal():
    from lumora.single.gradient import remove_horizon_glow
    from tests.synthetic import night_landscape

    img, sky, _ = night_landscape(h=120, w=160, step=0.05, band=0.03)
    out, _ = remove_horizon_glow(img, sky.astype(np.float32), strength=0.7)
    assert_golden("horizon_glow_removal", out)


def test_golden_star_separation_grade():
    from tests.synthetic import emission_scene

    img, _ = emission_scene(nebula=0.02)
    p = EditParams.model_validate({
        "stars": {"separate": True, "saturation": 0.3, "reduction": 0.3},
        "color": {"saturation": 0.6}, "hsl": {"red": {"saturation": 0.8}},
        "tone": {"contrast": 0.3}})
    assert_golden("star_separation_grade", render(img, p),
                  Tolerance(max_abs=3e-2, mean_abs=1e-3, min_psnr_db=40))


def test_golden_sky_join():
    from lumora.multi.sky_join import join, shift_warp
    from tests.synthetic import sky_and_foreground

    t = sky_and_foreground(h=160, w=240)
    out = join(t["sky"], t["ground"], t["rough"], warp=shift_warp(0, 0))
    assert_golden("sky_join", out["image"])
def _wide_sky(n=3, step=3.0):
    """A small 14 mm sequence of a turning sky (fixed camera) and its lens."""
    from lumora.multi.skymap import Lens
    from tests.synthetic import render_sky, rotation_ypr, sky_catalog

    pytest.importorskip("scipy")  # the residual field
    lens = Lens.from_focal_mm(14, 360, 240)
    pole, cam = rotation_ypr(0, 40), rotation_ypr(25, 35, 4)
    cams = [cam @ pole.T @ rotation_ypr(0, 0, step * i) @ pole for i in range(n)]
    catalog = sky_catalog(4000)
    return [render_sky(lens, c, catalog, fwhm=2.6, noise=0.001, seed=i)
            for i, c in enumerate(cams)], lens


def test_golden_wide_stack():
    from lumora.multi.astro_stack import register_frames, stack_sky_and_ground

    frames, lens = _wide_sky()
    warps = register_frames(frames, 1, None, "wide", lens)
    sky = stack_sky_and_ground(frames, None, 1, "mean", warps=warps)["sky"]
    assert_golden("astro_stack_wide", sky,
                  Tolerance(max_abs=3e-2, mean_abs=1e-3, min_psnr_db=40))


def test_golden_wide_meteor_composite():
    from lumora.multi.meteors import Streak, composite_meteors
    from tests.synthetic import add_streak

    frames, lens = _wide_sky()
    frames[2] = add_streak(frames[2], (40, 30), (80, 60), peak=0.5, width=3)
    s = Streak("m", 2, 40, 30, 80, 60, 50.0, 3.0, 1.0, 0.5)
    out = composite_meteors(frames[0], frames, [s], registration="wide", lens=lens)
    assert_golden("meteor_composite_wide", out, Tolerance(max_abs=3e-2, mean_abs=1e-3,
                                                          min_psnr_db=40))
