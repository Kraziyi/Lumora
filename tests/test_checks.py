"""Metrics and checks on executing tools (issue #73): each synthetic fixture with a known
defect fires the matching check, clean fixtures fire none, results stay small and the
numbers are deterministic."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from lumora.ai.checks import (
    THRESHOLDS,
    geometry_metrics,
    mask_metrics,
    measure,
    region_metrics,
    run_checks,
    star_metrics,
    tone_metrics,
)
from lumora.core.io import to_display
from lumora.multi.observe import alignment_residual
from tests.synthetic import gradient_sky_scene, star_field
from tests.test_level import seascape, tilt


def _fires(checks: list[str], word: str) -> bool:
    return any(word in c for c in checks)


def _sky_mask(h: int, w: int, horizon: float = 0.5) -> np.ndarray:
    m = np.zeros((h, w), np.float32)
    m[: int(h * horizon)] = 1.0
    return m


def test_blown_sky_fires_and_a_clean_scene_does_not():
    img = gradient_sky_scene()
    h, w = img.shape[:2]
    clean = to_display(img)
    sky = _sky_mask(h, w, 0.4)
    ok = measure(tone=tone_metrics(clean), regions=region_metrics(clean, sky))
    assert ok["checks"] == []
    blown = clean.copy()
    blown[: int(h * 0.3)] = 1.0
    bad = measure(tone=tone_metrics(blown, parent=clean), regions=region_metrics(blown, sky))
    assert _fires(bad["checks"], "sky highlights clipped")
    assert _fires(bad["checks"], "highlights clipped")
    assert bad["metrics"]["tone"]["delta"]["highlights_clipped_pct"] > 1


def _stack(shift: int = 0) -> tuple[np.ndarray, list[np.ndarray]]:
    base = star_field(160, 200, n=80, seed=1)
    frames = [base + np.random.default_rng(i).normal(0, 0.002, base.shape).astype(np.float32)
              for i in range(6)]
    if shift:
        frames[2] = np.roll(frames[2], shift, axis=1)
    return np.mean(frames, axis=0), frames


def test_misaligned_frame_fires_and_an_aligned_stack_does_not():
    good, frames = _stack()
    ok = measure(stars=star_metrics(good, frames[0]))
    assert ok["checks"] == [], ok
    assert alignment_residual(frames[0], frames[1:]) <= THRESHOLDS["alignment_residual_px"][0]

    bad, bad_frames = _stack(shift=3)
    m = star_metrics(bad, bad_frames[0])
    m["alignment_residual_px"] = alignment_residual(bad_frames[0], bad_frames[1:])
    checks = run_checks({"stars": m})
    assert _fires(checks, "stars elongated") or _fires(checks, "wider")
    assert _fires(checks, "alignment residual")
    assert 2.5 <= m["alignment_residual_px"] <= 3.5


def test_tilted_horizon_fires_and_a_level_one_does_not():
    flat = seascape()
    assert run_checks(geometry_metrics(flat)) == []
    tilted = tilt(flat, 2.0)
    m = geometry_metrics(tilted)
    assert 1.5 <= m["tilt_deg"] <= 2.5
    assert _fires(run_checks(m), "horizon tilted")


def test_heavy_crop_fires():
    m = geometry_metrics(seascape(), rotate_deg=5.0, crop=(0.1, 0.1, 0.6, 0.6))
    assert m["frame_lost_pct"] > 30 and _fires(run_checks(m), "lost to rotate/crop")
    assert "frame_lost_pct" not in geometry_metrics(seascape())


def test_leaking_mask_fires_and_a_clean_mask_does_not():
    h, w = 200, 300
    clean = _sky_mask(h, w)
    assert run_checks(mask_metrics(clean)) == []
    leak = clean.copy()
    # the mask spills half-heartedly into the ground over 10 % of the image
    leak[int(h * 0.5):int(h * 0.6)] = 0.5
    m = mask_metrics(leak)
    assert 9 <= m["mask_uncertain_pct"] <= 11
    assert _fires(run_checks(m), "mask uncertain")
    assert _fires(run_checks(mask_metrics(np.zeros((h, w), np.float32))), "covers only")


def test_metrics_stay_small():
    img = gradient_sky_scene()
    good, frames = _stack()
    d = to_display(img)
    res = measure(tone=tone_metrics(d, parent=d * 0.9),
                  regions=region_metrics(d, _sky_mask(*img.shape[:2], 0.4)),
                  stars=star_metrics(good, frames[0]))
    assert len(json.dumps(res["metrics"])) <= 600, len(json.dumps(res["metrics"]))


def test_metrics_are_deterministic():
    img = to_display(gradient_sky_scene())
    good, frames = _stack()
    a = [tone_metrics(img), star_metrics(good, frames[0]), geometry_metrics(tilt(seascape(), 2))]
    b = [tone_metrics(img), star_metrics(good, frames[0]), geometry_metrics(tilt(seascape(), 2))]
    assert json.dumps(a) == json.dumps(b)


# ---- not worse than the camera (real-photo review, 2026-12-21) ---------------------------

def _camera():
    from tests.synthetic import portrait_scene

    img, _ = portrait_scene(240, 240)
    return to_display(img * 1.6)


def test_matching_the_camera_fires_nothing():
    from lumora.ai.checks import camera_metrics

    cam = _camera()
    assert run_checks({"camera": camera_metrics(cam, cam)}) == []


def test_flatter_greyer_or_darker_than_the_camera_fires():
    from lumora.ai.checks import camera_metrics

    cam = _camera()
    flat = 0.5 + (cam - 0.5) * 0.8  # contrast -20 %
    y = (0.2126 * cam[..., 0] + 0.7152 * cam[..., 1] + 0.0722 * cam[..., 2])[..., None]
    grey = y + (cam - y) * 0.7  # colour -30 %
    dark = cam * 0.75
    assert _fires(run_checks({"camera": camera_metrics(flat, cam)}), "flatter than the camera")
    assert _fires(run_checks({"camera": camera_metrics(grey, cam)}), "less colourful")
    assert _fires(run_checks({"camera": camera_metrics(dark, cam)}), "darker than the camera")
    # a deliberate small change stays quiet
    assert run_checks({"camera": camera_metrics(0.5 + (cam - 0.5) * 0.95, cam)}) == []


def test_session_compares_each_state_with_the_camera(tmp_path):
    import cv2

    from lumora.ai.session import EditSession
    from lumora.core.io import write_preview
    from tests.synthetic import portrait_scene

    img, _ = portrait_scene(240, 240)
    (tmp_path / "shoot").mkdir()
    path = write_preview(cv2.resize(img * 1.6, (240, 240)), tmp_path / "shoot" / "a.jpg")
    s = EditSession.open(path)
    s.tweak({"tone.contrast": -0.8, "color.saturation": -0.6})
    out = s.measure()
    assert "camera" in out["metrics"]
    assert _fires(out["checks"], "than the camera")


def test_tilt_left_is_what_framing_measured_minus_the_rotation():
    level = {"source": "horizon", "confidence": 0.9, "rotate_deg": 1.5}
    flat = np.full((100, 150, 3), 0.4, np.float32)
    assert geometry_metrics(flat, level=level)["tilt_deg"] == 1.5
    assert geometry_metrics(flat, 1.4, level=level)["tilt_deg"] == 0.1


# ---- clipping the camera already had is the photo's style (real-photo round 2) ----------

def _white_sky_camera():
    cam = _camera().copy()
    cam[: cam.shape[0] * 3 // 10] = 1.0  # a burnt-out white sky, as the camera rendered it
    return cam


def test_clipping_the_camera_already_had_is_no_warning():
    from lumora.ai.checks import camera_metrics

    cam = _white_sky_camera()
    out = measure(tone=tone_metrics(cam), camera=camera_metrics(cam, cam))
    assert out["checks"] == []
    more = cam.copy()
    more[-cam.shape[0] // 10:] = 1.0  # clipping the edit adds
    assert _fires(measure(tone=tone_metrics(more), camera=camera_metrics(more, cam))["checks"],
                  "more than the camera")


def _dust_glow(peak: float, size: float = 0.05) -> np.ndarray:
    """A pale sandstorm with one soft glow in the air, `size` of the width in radius."""
    yy, xx = np.mgrid[0:300, 0:400].astype(np.float32)
    d2 = ((xx - 240) ** 2 + (yy - 120) ** 2) / (size * 400) ** 2
    air = 0.72 + 0.03 * np.sin(yy / 40)
    return np.repeat(np.clip(air + (peak - 0.72) * np.exp(-d2 / 2), 0, 1)[..., None], 3, 2)


def test_a_small_patch_the_edit_burnt_white_is_reported_with_its_place():
    """2026-12-25: a glow pushed to paper white went out; a little smaller and the share of
    the whole frame would have stayed under its limit."""
    from lumora.ai.checks import blown_patch_metrics

    start, edit = _dust_glow(0.80), _dust_glow(1.12, 0.03)
    assert tone_metrics(edit)["highlights_clipped_pct"] < 1.0
    m = blown_patch_metrics(edit, start)
    assert _fires(run_checks({"patch": m}), "flat white")
    x, y = m["blown_patch_at"]
    assert abs(x - 0.6) < 0.02 and abs(y - 0.4) < 0.02


def test_a_burnt_patch_with_a_warm_tint_is_found_too():
    """A cream grade keeps blue below white, yet the patch is as flat as a neutral one."""
    from lumora.ai.checks import blown_patch_metrics

    cream = _dust_glow(1.12, 0.03) * np.array([1.0, 0.995, 0.95], np.float32)
    m = blown_patch_metrics(cream, _dust_glow(0.80))
    assert _fires(run_checks({"patch": m}), "flat white")
    lamp = _dust_glow(1.12, 0.03) * np.array([1.0, 0.9, 0.5], np.float32)
    assert run_checks({"patch": blown_patch_metrics(lamp, _dust_glow(0.80))}) == []


def test_white_the_photo_had_and_bright_dust_with_tone_are_no_blown_patch():
    from lumora.ai.checks import blown_patch_metrics

    white = _dust_glow(1.3)  # the sun itself, white before any edit
    assert run_checks({"patch": blown_patch_metrics(white, white)}) == []
    veiled = _dust_glow(0.94, 0.08)
    assert run_checks({"patch": blown_patch_metrics(veiled, _dust_glow(0.8))}) == []
    glints = _dust_glow(0.8).copy()
    glints[200:290:9, 20:380:9] = 1.0  # single bright pixels on water
    assert run_checks({"patch": blown_patch_metrics(glints, _dust_glow(0.8))}) == []


@pytest.mark.parametrize("land", [0.5, 0.86])
@pytest.mark.parametrize("air", [0.965, 0.985])
def test_a_scene_graded_to_white_on_purpose_is_no_blown_patch(land, air):
    """A pure white sandstorm: the whole sky is near paper white, or white in places among
    nearly white air. That is the look, not a hole in it."""
    from lumora.ai.checks import blown_patch_metrics

    rng = np.random.default_rng(1)
    big = cv2.GaussianBlur(rng.normal(0, 1, (300, 400)).astype(np.float32), (0, 0), 14)
    big /= np.abs(big).max()
    sky = np.arange(300)[:, None] < 170

    def scene(level, spread, ground):
        y = np.where(sky, level + spread * big, ground + 0.03 * big)
        return np.repeat(np.clip(y, 0, 1)[..., None], 3, 2).astype(np.float32)

    edit = scene(air, 0.025, land)
    assert (edit[..., 1] >= 0.975).mean() > 0.01
    assert run_checks({"patch": blown_patch_metrics(edit, scene(0.74, 0.05, 0.68))}) == []


def test_recovering_a_white_sky_is_not_called_flatter():
    """Pulling the camera's white sky down to grey lowered the spread of the whole frame, so
    "flatter than the camera" fired once the AI followed the clipping check (9393, 9411).
    Like is compared with like: only what the camera did not clip."""
    from lumora.ai.checks import camera_metrics

    cam = _white_sky_camera()
    grey = cam.copy()
    grey[: cam.shape[0] * 3 // 10] = 0.8
    checks = measure(tone=tone_metrics(grey), camera=camera_metrics(grey, cam))["checks"]
    assert not _fires(checks, "flatter")
    assert not _fires(checks, "darker")
    # but a JPEG's burnt-out white has no detail to recover: pulled down it is flat grey
    assert _fires(checks, "white the camera clipped")
    raw = measure(camera=camera_metrics(grey, cam, raw=True))["checks"]
    assert not _fires(raw, "white the camera clipped")  # a RAW keeps detail up there


def test_darkening_the_background_is_not_darker_than_the_camera():
    """Round 3: the guide asks for the background 0.2-0.4 EV down on portraits, and
    darker_by then warned. With a subject, darker_by is the subject's."""
    from lumora.ai.checks import camera_metrics, run_checks

    rng = np.random.default_rng(0)
    cam = np.clip(rng.uniform(0.3, 0.7, (128, 128, 3)), 0, 1).astype(np.float32)
    subject = np.zeros((128, 128), np.float32)
    subject[32:96, 40:88] = 1
    edit = cam.copy()
    edit[subject == 0] *= 0.7  # background down, person as the camera had it
    m = camera_metrics(edit, cam, subject=subject)
    assert abs(m["darker_by"]) < 0.02 and m["background_darker_by"] > 0.1
    assert not [c for c in run_checks({"camera": m}) if "darker" in c]
    dim = cam * 0.7
    assert any("darker" in c for c in run_checks({"camera": camera_metrics(
        dim, cam, subject=subject)}))


def test_railings_behind_a_person_are_not_a_tilt():
    from lumora.single.level import for_portrait

    flat = np.full((100, 150, 3), 0.4, np.float32)
    level = {"source": "horizon", "confidence": 0.9, "rotate_deg": 9.0}
    assert "tilt_deg" not in geometry_metrics(flat, level=for_portrait(level))
    level["rotate_deg"] = 2.0
    assert geometry_metrics(flat, level=for_portrait(level))["tilt_deg"] == 2.0


def test_going_too_far_from_the_camera_fires():
    from lumora.ai.checks import camera_metrics

    cam = _camera()
    y = (0.2126 * cam[..., 0] + 0.7152 * cam[..., 1] + 0.0722 * cam[..., 2])[..., None]

    def checks(img, ref=cam):
        return run_checks({"camera": camera_metrics(np.clip(img, 0, 1), ref)})

    assert _fires(checks(y + (cam - y) * 1.8), "more colourful")
    assert not _fires(checks(y + (cam - y) * 1.2), "more colourful")
    night = cam * 0.12
    assert _fires(checks(night * 0.2, night), "went black")
    assert not _fires(checks(night * 0.9, night), "went black")


def test_darker_on_purpose_is_not_called_flat_or_grey():
    from lumora.ai.checks import camera_metrics

    cam = _camera()
    fired = run_checks({"camera": camera_metrics(cam * 0.6, cam)})
    assert len(fired) == 1 and "fine when the mood asks for it" in fired[0]


def test_land_lost_to_black_at_night_fires():
    from lumora.ai.checks import camera_metrics

    night = np.full((200, 300, 3), 0.12, np.float32)
    night[140:] = 0.06  # land and lake, just readable
    edit = night.copy()
    edit[140:] = 0.015
    assert _fires(run_checks({"camera": camera_metrics(edit, night)}), "went black")
    assert _fires(run_checks({"camera": camera_metrics(edit[:, :220], night)}), "went black")
    assert not _fires(run_checks({"camera": camera_metrics(night, night)}), "went black")
