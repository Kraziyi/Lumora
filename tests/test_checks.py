"""Metrics and checks on executing tools (issue #73): each synthetic fixture with a known
defect fires the matching check, clean fixtures fire none, results stay small and the
numbers are deterministic."""

from __future__ import annotations

import json

import numpy as np

from lumora.ai.checks import (
    THRESHOLDS,
    alignment_residual,
    geometry_metrics,
    mask_metrics,
    measure,
    region_metrics,
    run_checks,
    star_metrics,
    tone_metrics,
)
from lumora.core.io import to_display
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
