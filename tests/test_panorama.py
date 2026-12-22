"""Panorama: camera estimation, gain compensation, seams and blending in linear float, the
valid crop, the panorama_plan decision and the tools."""

import json

import cv2
import numpy as np
import pytest

from lumora.multi.panorama import (
    Camera,
    PanoModel,
    estimate_cameras,
    largest_valid_rect,
    render_panorama,
)
from tests.synthetic import pano_frames, pano_world

YAWS = [0.0, 30.0, 60.0, 90.0]
GAINS = [1.0, 1.3, 0.8, 1.1]


@pytest.fixture(scope="module")
def world():
    return pano_world()


@pytest.fixture(scope="module")
def shots(world):
    return pano_frames(world, YAWS, gains=GAINS)


def _yaw(cam):
    z = cam.rot() @ np.array([0, 0, 1], np.float32)
    return float(np.degrees(np.arctan2(z[0], z[2])))


def true_model(frames, f, yaws=YAWS):
    h, w = frames[0].shape[:2]
    mid = np.mean(yaws)
    cams = []
    for y in yaws:
        a = np.deg2rad(y - mid)
        r = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        cams.append(Camera(focal=f, ppx=w / 2, ppy=h / 2, aspect=1.0, R=r))
    return PanoModel(work_scale=1.0, size=(h, w), kept=list(range(len(frames))), cameras=cams)


def test_estimate_recovers_rotation_and_focal(shots):
    frames, f = shots
    m = estimate_cameras(frames)
    assert m.kept == [0, 1, 2, 3] and m.dropped == []
    yaws = [_yaw(c) for c in m.cameras]
    assert np.allclose(np.diff(yaws), 30.0, atol=0.5)
    assert all(abs(c.focal / m.work_scale - f) / f < 0.02 for c in m.cameras)
    fov_h, fov_v = m.fov_deg()
    assert fov_h == pytest.approx(90 + 50, abs=2) and fov_v == pytest.approx(38.6, abs=1.5)
    assert PanoModel.from_json(json.loads(json.dumps(m.to_json()))).kept == m.kept


def test_an_unrelated_frame_is_dropped(shots):
    frames, _ = shots
    other, _ = pano_frames(pano_world(seed=7), [200.0])
    m = estimate_cameras(frames[:2] + other + frames[2:])
    assert m.dropped == [2] and m.kept == [0, 1, 3, 4]


def test_gain_compensation_recovers_exposure_differences(shots):
    frames, f = shots
    res = render_panorama(frames, true_model(frames, f))
    corrected = res["gains"] * np.array(GAINS)
    assert np.ptp(corrected) / corrected.mean() < 0.02
    assert np.exp(np.mean(np.log(res["gains"]))) == pytest.approx(1.0, abs=1e-4)


def _column_profile(pano, mask):
    from lumora.core.color import luminance

    y = luminance(pano)
    rows = mask.mean(axis=1) > 0.99
    prof = y[rows].mean(axis=0)
    k = 15
    return np.convolve(prof, np.ones(k) / k, mode="valid")


def test_compensated_panorama_has_no_brightness_steps(shots, world):
    frames, f = shots
    m = true_model(frames, f)
    clean, _ = pano_frames(world, YAWS)
    ref = render_panorama(clean, m, exposure=False)
    on = render_panorama(frames, m)
    off = render_panorama(frames, m, exposure=False)
    p_ref = _column_profile(ref["panorama"], ref["mask"])
    r_on = _column_profile(on["panorama"], on["mask"]) / p_ref
    r_off = _column_profile(off["panorama"], off["mask"]) / p_ref
    assert np.ptp(r_on) < 0.03 and np.ptp(r_off) > 0.2


def test_spherical_width_matches_the_field_of_view(shots):
    frames, f = shots
    res = render_panorama(frames, true_model(frames, f))
    assert res["panorama"].shape[1] == pytest.approx(f * np.deg2rad(140), rel=0.03)
    assert np.isfinite(res["panorama"]).all()


@pytest.mark.parametrize("projection,blend", [("cylindrical", "feather"),
                                              ("plane", "multiband"),
                                              ("mercator", "multiband")])
def test_other_projections_and_blends_render(shots, projection, blend):
    frames, f = shots
    res = render_panorama(frames, true_model(frames, f), projection=projection, blend=blend,
                          seams=False)
    assert res["panorama"].ndim == 3 and np.isfinite(res["panorama"]).all()
    assert res["mask"].mean() > 0.5


def test_render_at_another_size_than_the_estimate(shots, world):
    frames, f = shots
    m = true_model(frames, f)
    big, _ = pano_frames(world, YAWS, gains=GAINS, size=(360, 480))
    small = render_panorama(frames, m, seams=False)["panorama"]
    large = render_panorama(big, m, seams=False)["panorama"]
    assert large.shape[1] == pytest.approx(2 * small.shape[1], abs=4)


def test_largest_valid_rect():
    mask = np.zeros((60, 100), np.float32)
    mask[10:50, 20:90] = 1
    mask[0:10, 40:45] = 1  # a spur must not count
    assert largest_valid_rect(mask) == (20, 10, 90, 50)
    big = np.zeros((900, 1600), np.float32)
    big[100:800, 200:1500] = 1
    x0, y0, x1, y1 = largest_valid_rect(big)
    assert big[y0:y1, x0:x1].min() == 1
    assert (x1 - x0) * (y1 - y0) > 0.97 * 700 * 1300


# ---- the decision ---------------------------------------------------------------------------

def test_request_and_rule_plan(shots, world):
    from lumora.ai.panorama import PANORAMA_TASK, build_panorama_request

    frames, _ = shots
    req, model = build_panorama_request(frames)
    assert req.kept == [0, 1, 2, 3] and req.previews == ["spherical", "cylindrical"]
    assert len(req.thumbnails) == 1 + len(req.previews)
    plan = PANORAMA_TASK.fallback(req)
    assert plan.projection == "cylindrical" and plan.crop == "auto"
    narrow, _ = build_panorama_request(pano_frames(world, [0.0, 20.0])[0])
    assert PANORAMA_TASK.fallback(narrow).projection == "plane"
    assert "plane" in narrow.previews


def test_check_rejects_bad_plans(shots):
    from lumora.ai.panorama import PANORAMA_TASK, build_panorama_request
    from lumora.ai.task import TaskError

    req, _ = build_panorama_request(shots[0])
    for bad in ({"exclude": [0, 1, 2]}, {"exclude": [9]}, {"crop": [0.5, 0, 0.4, 1]}):
        with pytest.raises(TaskError):
            PANORAMA_TASK.parse(req, json.dumps(bad))
    wide = req.model_copy(update={"fov_h_deg": 200.0})
    with pytest.raises(TaskError):
        PANORAMA_TASK.parse(wide, json.dumps({"projection": "plane"}))


def test_execute_drops_frames_and_crops(shots):
    from lumora.ai.panorama import PanoramaPlan, execute_panorama

    frames, _ = shots
    full = execute_panorama(frames, PanoramaPlan(crop="none"))
    auto = execute_panorama(frames, PanoramaPlan())
    assert auto["mask"].min() == 1 and full["mask"].min() == 0
    assert auto["panorama"].shape[1] <= full["panorama"].shape[1]
    three = execute_panorama(frames, PanoramaPlan(exclude=[3], crop=[0, 0, 0.5, 1]))
    assert three["kept"] == [0, 1, 2]
    assert three["panorama"].shape[1] < 0.6 * full["panorama"].shape[1]


# ---- tools ---------------------------------------------------------------------------------

@pytest.fixture
def pano_files(shots, tmp_path):
    from lumora.core.io import write_linear_tiff

    paths = []
    for i, f in enumerate(shots[0]):
        p = tmp_path / f"pano_{i}.tif"
        write_linear_tiff(f, p)
        paths.append(str(p))
    return paths


def test_stitch_panorama_rule_path(pano_files, tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import read_image

    out = tmp_path / "pano.tif"
    res = run_tool("stitch_panorama", {"files": pano_files, "output_path": str(out),
                                       "save_mask": True})
    assert res["decided_by"] == "rule" and res["plan"]["projection"] == "cylindrical"
    assert list(read_image(out).data.shape[:2]) == res["size"]
    assert res["images"] == [res["preview_path"]] and (tmp_path / "pano_mask.png").exists()
    assert res["state"]["tool"] == "stitch_panorama"


def test_prepare_then_stitch_panorama_with_an_ai_plan(pano_files, tmp_path):
    from lumora.agent.tools import run_tool

    info = run_tool("prepare_panorama", {"files": pano_files})
    assert info["task"] == "panorama_plan" and len(info["images"]) == 3
    bad = run_tool("stitch_panorama", {"request": info["request"], "plan": {"exclude": [0, 1, 2]},
                                       "output_path": str(tmp_path / "x.tif")})
    assert bad["rejected"]
    res = run_tool("stitch_panorama", {
        "request": info["request"], "decided_by": "claude", "scale": 0.5,
        "plan": {"projection": "spherical", "blend": "feather", "crop": "none"},
        "output_path": str(tmp_path / "o.tif")})
    assert res["decided_by"] == "claude" and res["crop"] is None


# ---- sky and ground (#66) -----------------------------------------------------------------------

def _land(seed=0):
    """An equirectangular world with a bumpy skyline: smooth sky, textured ground."""
    w = pano_world(seed=seed)
    h, n = w.shape[:2]
    x = np.linspace(0, 2 * np.pi, n)
    line = h * (0.5 + 0.02 * np.sin(9 * x) + 0.012 * np.sin(31 * x))
    sky = np.arange(h)[:, None] < line[None]
    clouds = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (h, n)), (0, 0), 4)
    blue = (0.45 + 0.6 * clouds)[..., None] * np.float32([0.8, 1.0, 1.3])
    return np.where(sky[..., None], np.clip(blue, 0.2, 0.9), 0.5 * w).astype(np.float32), sky


def _relit(world, sky, yaws, ground_gain):
    """Frames whose ground has another gain than the sky, and their sky masks."""
    frames, f = pano_frames(world, yaws)
    skies = [np.clip(m[..., 0], 0, 1) for m in pano_frames(
        np.repeat(sky[..., None], 3, 2).astype(np.float32), yaws)[0]]
    out = [im * (g + (1 - g) * m[..., None]) for im, m, g in
           zip(frames, skies, ground_gain, strict=True)]
    return frames, [o.astype(np.float32) for o in out], skies, f


def test_ground_exposure_is_matched_apart_from_the_sky():
    world, sky = _land()
    yaws = [-15.0, 15.0]
    clean, lit, skies, f = _relit(world, sky, yaws, [2 ** 0.25, 2 ** -0.25])
    m = true_model(lit, f, yaws)
    ref = render_panorama(clean, m, exposure=False)
    one, two = render_panorama(lit, m), render_panorama(lit, m, skies=skies)
    cover = ref["mask"] > 0.5
    where = render_panorama([np.repeat(s[..., None], 3, 2) for s in skies], m,
                            exposure=False)["panorama"][..., 0]

    def step(res, part):
        ratio = (res["panorama"] / np.maximum(ref["panorama"], 1e-3)).mean(2)
        half = ratio.shape[1] // 2
        k = ratio.shape[1] // 6
        left = np.median(ratio[:, half - 2 * k:half - k][part[:, half - 2 * k:half - k]])
        right = np.median(ratio[:, half + k:half + 2 * k][part[:, half + k:half + 2 * k]])
        return abs(left / right - 1)

    ground, above = cover & (where < 0.02), cover & (where > 0.98)
    assert step(one, ground) > 0.05 or step(one, above) > 0.05
    assert step(two, ground) < 0.01 and step(two, above) < 0.01
    assert two["ground_gains"][1] / two["ground_gains"][0] == pytest.approx(2 ** 0.5, rel=0.02)


def test_one_exposure_stays_one_gain():
    world, sky = _land()
    yaws = [-15.0, 15.0]
    _, lit, skies, f = _relit(world, sky, yaws, [1.0, 1.0])
    lit[1] = lit[1] * 1.3
    res = render_panorama(lit, true_model(lit, f, yaws), skies=skies)
    assert res["ground_gains"] is None
    assert res["gains"][0] / res["gains"][1] == pytest.approx(1.3, rel=0.01)


def test_seams_cross_the_skyline_and_do_not_follow_it():
    from lumora.multi import panorama as P

    world, sky = _land()
    yaws = [-12.0, 12.0]
    clean, _, skies, f = _relit(world, sky, yaws, [1.0, 1.0])
    # the ground of the second frame moved a little: following the skyline would be cheapest
    second = np.where(skies[1][..., None] > 0.5, clean[1], np.roll(clean[1], 3, axis=1))
    frames = [clean[0], second.astype(np.float32)]
    m = true_model(frames, f, yaws)

    def along(use):
        corners, imgs, masks = P._warp_all(frames, m, "spherical", 1.0)
        cut = P._seam_masks(frames, m, "spherical", masks, corners, skies=use)
        warped = P.warp_skies(skies, frames, m, "spherical", 1.0)
        both = cv2.dilate(cut[0], np.ones((5, 5))) & cv2.dilate(255 - cut[0], np.ones((5, 5)))
        inner = cv2.erode(masks[0], np.ones((9, 9))) > 0
        band = P._skyline_band(warped[0]) > 0
        return int(((both > 0) & inner & band).sum())

    assert along(skies) <= along(None)


def test_skies_are_used_only_when_every_frame_shows_some(monkeypatch):
    from lumora.ai.panorama import _skies

    world, sky = _land()
    frames, _ = pano_frames(world, [0.0, 20.0])
    got = _skies(frames, [0, 1])
    assert got is not None and len(got) == 2
    from lumora.masks import semantic

    found = iter([{"sky": got[0]}, {}])
    monkeypatch.setattr(semantic, "compute_masks",
                        lambda img, names: semantic.MaskSet(masks=next(found)))
    assert _skies(frames, [0, 1]) is None
