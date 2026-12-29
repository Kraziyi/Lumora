"""Wide-angle sky registration (lumora.multi.skywarp): star-sphere rotation plus a smooth
field of local shifts, against synthetic skies with a known true mapping (#78)."""

import json

import numpy as np
import pytest

from lumora.multi.astro_stack import register_frames, register_sky, stack_sky_and_ground
from lumora.multi.skymap import Lens
from lumora.multi.skywarp import (
    SkyWarp,
    ZoneResidual,
    fit_field,
    measure_registration,
    register_sky_wide,
    reject_outliers,
    summary,
)
from tests.synthetic import night_sequence, render_sky, rotation_ypr, sky_catalog

W, H = 900, 600
CAT = sky_catalog()
W14 = Lens.from_focal_mm(14, W, H)
FISH = Lens("equidistant", 330.0, (W - 1) / 2, (H - 1) / 2, W, H)
POLE = rotation_ypr(0, 40)
BASE_CAM = rotation_ypr(25, 35, 4)


def camera_after(deg: float, cam=BASE_CAM) -> np.ndarray:
    """A fixed camera after the sky turned `deg` about the celestial pole."""
    return cam @ POLE.T @ rotation_ypr(0, 0, deg) @ POLE


def true_map(lens, cam_ref, cam, xy):
    """Where the sky at reference pixels `xy` lies in the other frame, and whether it is
    inside it."""
    return lens.to_pixels(lens.to_rays(xy) @ cam_ref @ cam.T)


def grid(margin=30, step=30):
    gx, gy = np.meshgrid(np.arange(margin, W - margin, step), np.arange(margin, H - margin, step))
    return np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)


def errors(points, lens, cam_ref, cam):
    """(error in px, distance from the centre as a share of the half diagonal)."""
    xy = grid()
    truth, ok = true_map(lens, cam_ref, cam, xy)
    ok &= (truth[:, 0] > 30) & (truth[:, 0] < W - 30) & (truth[:, 1] > 30) & (truth[:, 1] < H - 30)
    r = np.hypot(xy[:, 0] - W / 2, xy[:, 1] - H / 2) / np.hypot(W / 2, H / 2)
    return np.linalg.norm(points(xy) - truth, axis=1)[ok], r[ok]


def rigid_points(warp):
    return lambda xy: xy @ warp[:, :2].T + warp[:, 2]


@pytest.fixture(scope="module")
def wide_pair():
    cams = [camera_after(0), camera_after(5)]
    return cams, [render_sky(W14, c, CAT, seed=i) for i, c in enumerate(cams)]


# ---- registration ------------------------------------------------------------------------

@pytest.mark.parametrize("deg", [1.5, 5])
def test_corners_align_below_a_pixel_where_rigid_does_not(deg):
    cams = [camera_after(0), camera_after(deg)]
    ref, mov = (render_sky(W14, c, CAT, seed=i) for i, c in enumerate(cams))
    e, r = errors(rigid_points(register_sky(ref, mov)), W14, *cams)
    assert np.median(e[r > 0.75]) > 1.0
    warp, report = register_sky_wide(ref, mov, lens=W14)
    e, r = errors(warp.points, W14, *cams)
    assert warp.model == "lens"
    assert e[r > 0.75].max() < 1.0 and np.median(e) < 0.2
    # what is reported agrees with the truth: the rigid warp is off, the result is not
    assert report.rigid.corner > 1.0 > report.final.corner


def test_field_removes_distortion_the_lens_model_does_not_know():
    pytest.importorskip("scipy")
    true = W14.with_(k1=-0.06)
    cams = [camera_after(0), camera_after(5)]
    ref, mov = (render_sky(true, c, CAT, seed=i) for i, c in enumerate(cams))
    plain, _ = register_sky_wide(ref, mov, lens=W14, field=False)
    fitted, report = register_sky_wide(ref, mov, lens=W14)
    e0, r = errors(plain.points, true, *cams)
    e1, _ = errors(fitted.points, true, *cams)
    assert np.percentile(e0, 95) > 1.0
    assert np.percentile(e1, 95) < 0.5 * np.percentile(e0, 95)
    assert np.median(e1[r > 0.75]) < 1.0
    assert report.tiles > 100 and report.field_max_px > 0.5


def test_fisheye_frames_align():
    cam = rotation_ypr(0, 75)
    cams = [camera_after(0, cam), camera_after(6, cam)]
    ref, mov = (render_sky(FISH, c, CAT, seed=i) for i, c in enumerate(cams))
    warp, _ = register_sky_wide(ref, mov, lens=FISH)
    e, r = errors(warp.points, FISH, *cams)
    assert warp.model == "lens" and e[r > 0.75].max() < 1.0


def test_without_a_lens_the_field_improves_the_rigid_warp():
    pytest.importorskip("scipy")
    cams = [camera_after(0), camera_after(1.5)]
    ref, mov = (render_sky(W14, c, CAT, seed=i) for i, c in enumerate(cams))
    rigid, _ = errors(rigid_points(register_sky(ref, mov)), W14, *cams)
    warp, _ = register_sky_wide(ref, mov, lens=None)
    e, _ = errors(warp.points, W14, *cams)
    assert warp.model == "rigid"
    assert np.percentile(e, 95) < 0.5 * np.percentile(rigid, 95)


def test_unrelated_skies_fall_back_and_say_so(wide_pair):
    """No common stars: no lens match, and no field fitted to chance tile matches."""
    _, (ref, _) = wide_pair
    other = render_sky(W14, rotation_ypr(200, 20), CAT, seed=9)
    warp, report = register_sky_wide(ref, other, lens=W14)
    assert warp.model == "rigid" and warp.field is None
    assert "star pattern" in report.note


def test_a_hopeless_rigid_start_is_reported_not_fitted(wide_pair):
    _, (ref, mov) = wide_pair  # 5 degrees of turn: too far for the rigid starting guess
    warp, report = register_sky_wide(ref, mov, lens=None)
    assert warp.field is None and "focal length" in report.note


def test_ground_is_ignored(wide_pair):
    """A bright static foreground under the sky must not pull the field."""
    cams, (ref, mov) = wide_pair
    mask = np.ones((H, W), np.float32)
    mask[420:] = 0
    rng = np.random.default_rng(3)
    ground = np.repeat(rng.uniform(0, 0.5, (H - 420, W, 1)), 3, axis=2).astype(np.float32)
    frames = []
    for f in (ref, mov):
        g = f.copy()
        g[420:] = ground
        frames.append(g)
    warp, _ = register_sky_wide(*frames, sky_mask=mask, lens=W14)
    xy = grid()
    xy = xy[xy[:, 1] < 380]
    truth, ok = true_map(W14, *cams, xy)
    ok &= truth[:, 1] < 380
    assert np.linalg.norm(warp.points(xy) - truth, axis=1)[ok].max() < 1.0


def test_dense_maps_follow_points(wide_pair):
    _, (ref, mov) = wide_pair
    warp, _ = register_sky_wide(ref, mov, lens=W14)
    mx, my = warp.maps()
    ys, xs = np.mgrid[50:550:50, 50:850:50]
    p = warp.points(np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64))
    got = np.stack([mx[ys, xs].ravel(), my[ys, xs].ravel()], 1)
    assert np.abs(got - p).max() < 0.02


# ---- the field ---------------------------------------------------------------------------

def _tiles(noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(32, W - 32, 32.0), np.arange(32, H - 32, 32.0))
    x, y = gx.ravel(), gy.ravel()
    t = np.stack([x, y, 1.5 * (y / H) ** 2, -0.8 * (x / W) * (y / H)], 1)
    t[:, 2:] += rng.normal(0, noise, (len(t), 2))
    return t


def test_outlier_tiles_are_rejected_and_the_rest_kept():
    t = _tiles(0.05)
    bad = [40, 170, 300]
    t[bad, 2:] += [6.0, -4.0]
    keep = reject_outliers(t)
    assert not keep[bad].any()
    assert keep.sum() >= len(t) - 10


def test_field_is_smooth_and_averages_noise():
    pytest.importorskip("scipy")
    clean, noisy = _tiles(), _tiles(0.25, seed=1)
    f = fit_field(noisy, H, W)
    err = np.linalg.norm(f.at(clean[:, :2]) - clean[:, 2:], axis=1)
    assert np.sqrt(np.mean(err ** 2)) < 0.5 * 0.25 * np.sqrt(2)
    assert np.allclose(fit_field(clean, H, W).at(clean[:, :2]), clean[:, 2:], atol=0.08)


def test_without_scipy_the_rotation_is_still_used(wide_pair, monkeypatch):
    import sys

    _, (ref, mov) = wide_pair
    monkeypatch.setitem(sys.modules, "scipy.interpolate", None)
    warp, report = register_sky_wide(ref, mov, lens=W14)
    assert warp.model == "lens" and warp.field is None
    assert "lumora[astro]" in report.note


# ---- which model a sequence needs --------------------------------------------------------

def test_measurement_tells_wide_from_narrow(wide_pair):
    _, (ref, mov) = wide_pair
    wide = measure_registration([ref, mov], 0, None, W14)
    assert wide.rigid.corner > 1.0 and wide.needs_wide
    frames, mask = night_sequence(n=4, h=240, w=320, n_stars=300, noise=0.002)
    narrow = measure_registration(frames, 1, mask, None)
    assert not narrow.needs_wide


def test_wide_needs_evidence_that_it_is_better():
    """No star pairs after the wide warp: nothing shows it is better, so stay rigid."""
    from lumora.multi.skywarp import RegistrationMeasure

    none = ZoneResidual(None, None, None)
    assert not RegistrationMeasure(ZoneResidual(1.0, 3.0, 9.0), none, [1]).needs_wide
    assert not RegistrationMeasure(none, none, []).needs_wide
    assert RegistrationMeasure(ZoneResidual(1.0, 3.0, 9.0), ZoneResidual(0.1, 0.1, None),
                               [1]).needs_wide


def test_frames_of_another_size_are_not_measured(wide_pair):
    """E.g. a cropped base for a meteor composite: reported, not a crash."""
    from lumora.multi.skywarp import measure_against

    _, (ref, mov) = wide_pair
    m = measure_against(ref[:400], [mov], [0], None, W14)
    assert not m.needs_wide and "size" in m.note


def test_px_scale_reports_full_size_pixels(wide_pair):
    _, (ref, mov) = wide_pair
    a = measure_registration([ref, mov], 0, None, W14)
    b = measure_registration([ref, mov], 0, None, W14, px_scale=2.0)
    assert b.rigid.corner == pytest.approx(2 * a.rigid.corner, rel=0.02)


def test_rule_plan_picks_the_model_from_the_corner_residual(wide_pair):
    from lumora.ai.astro import ASTRO_TASK, build_astro_request

    _, (ref, mov) = wide_pair
    req = build_astro_request([ref, mov], lens=W14)
    assert req.registration.needs_wide
    assert ASTRO_TASK.fallback(req).registration == "wide"
    frames, _ = night_sequence(n=4)
    assert ASTRO_TASK.fallback(build_astro_request(frames)).registration == "rigid"


# ---- stacking ----------------------------------------------------------------------------

def stack_sky_wide(frames, mask, ref=0, method="sigma_clip", lens=None, report=None, **kw):
    warps = register_frames(frames, ref, mask, "wide", lens, kw.get("device"), report)
    return stack_sky_and_ground(frames, mask, ref, method, warps=warps, **kw)


def test_wide_stack_keeps_corner_stars_sharp():
    cams = [camera_after(d) for d in (-3, 0, 3)]
    frames = [render_sky(W14, c, CAT, seed=i, noise=0.001) for i, c in enumerate(cams)]
    report = []
    wide = stack_sky_wide(frames, None, 1, "mean", lens=W14, report=report)["sky"]
    rigid = stack_sky_and_ground(frames, None, 1, "mean")["sky"]
    xy, ok = W14.to_pixels(CAT[0] @ cams[1].T)
    r = np.hypot(xy[:, 0] - W / 2, xy[:, 1] - H / 2) / np.hypot(W / 2, H / 2)
    sel = ok & (r > 0.6) & (r < 0.9) & (CAT[1] > 0.1)
    px = np.round(xy[sel]).astype(int)
    px = px[(px[:, 0] > 5) & (px[:, 0] < W - 5) & (px[:, 1] > 5) & (px[:, 1] < H - 5)]

    def peak(img):
        return np.mean([img[y - 1:y + 2, x - 1:x + 2].max() for x, y in px])

    assert len(px) > 10
    assert peak(wide) > 0.85 * peak(frames[1])
    assert peak(wide) > 1.3 * peak(rigid)
    assert [r["frame"] for r in report] == [0, 2]
    assert all(r["rigid_px"]["corner"] > 1 for r in report)


def test_pixels_no_frame_covers_come_from_the_reference():
    cams = [camera_after(d) for d in (0, 12)]
    frames = [render_sky(W14, c, CAT, seed=i, sky=0.05) for i, c in enumerate(cams)]
    out = stack_sky_wide(frames, None, 0, "mean", lens=W14)["sky"]
    assert out.min() > 0.02  # no black wedge where the second frame has no data


def turning(degs, **kw):
    return [render_sky(W14, camera_after(d), CAT, seed=i, noise=0.001, **kw)
            for i, d in enumerate(degs)]


def test_strips_and_float16_give_the_same_stack():
    """The warp is applied strip by strip, from float32 or float16 frames."""
    frames = turning((0, 3, 6, 9))
    whole = stack_sky_wide(frames, None, 0, "median", W14, strip_mb=1000.0)["sky"]
    strips = stack_sky_wide(frames, None, 0, "median", W14, strip_mb=0.3, workers=2)["sky"]
    np.testing.assert_array_equal(whole, strips)
    half = [f.astype(np.float16) for f in frames]
    np.testing.assert_allclose(stack_sky_wide(half, None, 0, "median", W14)["sky"], whole,
                               atol=3e-3)


def night_with_land(degs):
    """Turning sky behind still land with a jagged skyline; the land mask."""
    x = np.arange(W)
    top = (430 + 40 * np.sin(x / 70) + 12 * np.sin(x / 9)).astype(int)
    land = np.arange(H)[:, None] >= top[None, :]
    texture = np.random.default_rng(3).uniform(0.002, 0.012, (H, W)).astype(np.float32)
    frames = turning(degs)
    for f in frames:
        f[land] = texture[land][:, None]
    return frames, land


def test_a_wide_night_landscape_has_sharp_corners_and_still_land():
    """The whole astro step as the tools run it: measure, rule plan, sky and land apart."""
    from lumora.ai.astro import ASTRO_TASK, build_astro_request, execute_astro

    frames, land = night_with_land((-4, -2, 0, 2, 4))
    plan = ASTRO_TASK.fallback(build_astro_request(frames, lens=W14))
    assert plan.registration == "wide" and plan.separate_ground
    rows = []
    out = execute_astro(frames, plan, lens=W14, report=rows)
    old = execute_astro(frames, plan.model_copy(update={"registration": "rigid"}))
    assert [r["frame"] for r in rows] == [i for i in range(5) if i != plan.reference]
    ref = frames[plan.reference]
    corner = np.s_[20:200, 20:220]
    peaks = ref[corner][..., 0] > 0.15
    assert peaks.sum() > 10
    kept, blurred = (a[corner][..., 0][peaks].mean() / ref[corner][..., 0][peaks].mean()
                     for a in (out["composite"], old["composite"]))
    assert kept > 0.85 and kept > 1.2 * blurred
    deep = np.zeros_like(land)
    deep[500:] = True
    np.testing.assert_allclose(out["composite"][deep], ref[deep], atol=2e-3)


def test_frame_masks_work_with_the_wide_registration():
    from lumora.ai.astro import AstroPlan, execute_astro

    frames, _ = night_with_land((-4, -2, 0, 2, 4))
    plan = AstroPlan(reference=2, method="median", separate_ground=False, registration="wide")
    region = np.zeros((H, W), bool)
    region[50:150, 100:300] = True
    out = execute_astro(frames, plan, {4: region}, lens=W14)["composite"]
    full = execute_astro(frames, plan, lens=W14)["composite"]
    without = execute_astro(frames, plan.model_copy(update={"exclude": [4]}), lens=W14)["composite"]
    np.testing.assert_array_equal(out[region], without[region])
    np.testing.assert_array_equal(out[~region], full[~region])


def test_no_local_shifts_where_there_is_nothing_to_correct():
    """A large frame with few stars per tile: chance correlations must not bend a warp that
    already fits (they did by up to 4 px)."""
    lens = Lens.from_focal_mm(14, 3000, 2000)
    ref, mov = (render_sky(lens, camera_after(d), CAT, fwhm=3, seed=i)
                for i, d in enumerate((0, 2)))
    warp, report = register_sky_wide(ref, mov, None, lens)
    gx, gy = np.meshgrid(np.arange(50, 3000, 100), np.arange(50, 2000, 100))
    xy = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
    truth, ok = true_map(lens, camera_after(0), camera_after(2), xy)
    assert np.linalg.norm(warp.points(xy) - truth, axis=1)[ok].max() < 0.5, report


def test_inverse_undoes_the_warp(wide_pair):
    _, (ref, mov) = wide_pair
    warp, _ = register_sky_wide(ref, mov, None, W14)
    xy = grid(150)
    np.testing.assert_allclose(warp.inverse(warp.points(xy)), xy, atol=0.05)


def test_narrow_sequence_is_unchanged():
    """The rule keeps the rigid model and the stack is bit-identical to the rigid one."""
    from lumora.ai.astro import ASTRO_TASK, build_astro_request, execute_astro

    frames, _ = night_sequence(n=5)
    plan = ASTRO_TASK.fallback(build_astro_request(frames))
    got = execute_astro(frames, plan)["composite"]
    old = execute_astro(frames, plan.model_copy(update={"registration": "rigid"}))["composite"]
    assert plan.registration == "rigid"
    np.testing.assert_array_equal(got, old)


# ---- meteors -----------------------------------------------------------------------------

def _meteor_frames():
    """Three frames of a turning sky; the last holds a meteor near a corner."""
    from tests.synthetic import add_streak

    cams = [camera_after(d) for d in (0, 4, 8)]
    frames = [render_sky(W14, c, CAT, seed=i, noise=0.001) for i, c in enumerate(cams)]
    p0, p1 = (90.0, 70.0), (150.0, 130.0)
    frames[2] = add_streak(frames[2], p0, p1, peak=0.6, width=3.0, taper=False)
    return cams, frames, np.array([p0, p1])


def _streak(p, frame):
    from lumora.multi.meteors import Streak

    return Streak("m", frame, *p[0], *p[1], float(np.hypot(*(p[1] - p[0]))), 3.0, 1.0, 0.6)


def test_meteor_from_the_frame_edge_lands_on_its_true_position():
    from lumora.multi.meteors import composite_meteors_report

    cams, frames, p = _meteor_frames()
    base = frames[0]
    s = _streak(p, 2)
    truth, ok = W14.to_pixels(W14.to_rays(p) @ cams[2] @ cams[0].T)
    assert ok.all()

    def offset(registration):
        out, rep = composite_meteors_report(base, frames, [s], blend="add",
                                            registration=registration, lens=W14)
        add = np.clip(out - base, 0, None).mean(axis=2)
        ys, xs = np.nonzero(add > 0.3 * add.max())
        w = add[ys, xs]
        c = np.array([np.average(xs, weights=w), np.average(ys, weights=w)])
        return float(np.linalg.norm(c - truth.mean(axis=0))), rep[0]

    wide, rep = offset("wide")
    rigid, _ = offset("rigid")
    assert wide < 1.0 < rigid
    assert rep.ratio_kept  # #80: the light a meteor was captured with survives the warp


def test_composite_rule_uses_the_measurement():
    from lumora.ai.meteor import MeteorReview, MeteorVerdict
    from lumora.ai.meteor_composite import COMPOSITE_TASK, build_composite_request

    _, frames, p = _meteor_frames()
    s = _streak(p, 2)
    review = MeteorReview(verdicts=[MeteorVerdict(id="m", label="meteor", confidence=0.9)])
    req = build_composite_request(frames[0], [s], review, frames=frames, lens=W14)
    assert COMPOSITE_TASK.fallback(req).registration == "wide"
    bare = build_composite_request(frames[0], [s], review)
    assert bare.registration is None and COMPOSITE_TASK.fallback(bare).registration == "rigid"


# ---- tools -------------------------------------------------------------------------------

def test_stack_astro_tool_measures_and_reports(tmp_path, wide_pair):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_output

    _, frames = wide_pair
    files = [str(write_output(f, tmp_path / f"f{i}.tif")) for i, f in enumerate(frames)]
    res = run_tool("stack_astro", {"files": files, "output_path": str(tmp_path / "s.tif"),
                                   "lens": {"focal_mm": 14.0}})
    assert res["plan"]["registration"] == "wide"
    assert res["registration"]["model"] == "wide"
    reg = res["registration"]
    assert reg["frames"] == reg["through_lens"] == 1 and reg["rigid_px"]["corner"] > 1
    json.dumps(res)


def test_the_result_stays_short_for_a_long_sequence():
    row = {"warp": "lens", "rigid_px": {"centre": 0.1, "edge": None, "corner": 2.0},
           "residual_px": {"centre": 0.1, "edge": None, "corner": 0.2}, "note": ""}
    rows = [{**row, "frame": i} for i in range(200)]
    rows[7] |= {"warp": "rigid", "note": "no common star pattern",
                "residual_px": {"centre": 0.4, "edge": None, "corner": 0.9}}
    got = summary(rows)
    assert got["through_lens"] == 199 and got["residual_px"]["corner"] == 0.9
    assert got["rigid_px"]["edge"] is None
    assert got["notes"] == [{"note": "no common star pattern", "frames": [7]}]
    assert len(json.dumps(got)) < 500


@pytest.mark.parametrize(("exif", "given", "full_frame_mm"), [
    ({"focal_length": 14.0}, {}, 14.0),
    ({"focal_length": 10.0, "focal_length_35mm": 15.0}, {}, 15.0),  # APS-C
    ({"focal_length": 10.0, "focal_length_35mm": 15.0}, {"focal_mm": 12.0}, 18.0),
    ({"focal_length": 10.0}, {"sensor_width_mm": 24.0}, 15.0),
])
def test_the_lens_from_exif_knows_the_sensor(exif, given, full_frame_mm):
    from lumora.agent.tools_common import LensInput, _lens

    lens = _lens(LensInput(**given), exif, (H, W))
    assert lens.focal_px == pytest.approx(full_frame_mm / 36 * W)


def test_zone_residual_and_identity_warp():
    warp = SkyWarp.rigid(np.array([[1, 0, 0], [0, 1, 0]], np.float32), H, W)
    xy = grid()
    np.testing.assert_allclose(warp.points(xy), xy)
    z = ZoneResidual.measure(xy, np.full(len(xy), 0.5), H, W)
    assert (z.centre, z.edge, z.corner) == (0.5, 0.5, 0.5)
