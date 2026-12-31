"""Meteor detection, review, composite plan and compositing."""

import json

import numpy as np
import pytest

from lumora.multi.meteors import composite_meteors, detect_streaks
from tests.synthetic import add_streak, night_sequence

METEOR = ((30.0, 20.0), (90.0, 55.0))  # in frame 3, length ~69 px


def _sequence(plane=True):
    frames, mask = night_sequence(n=6, noise=0.003)
    frames[3] = add_streak(frames[3], *METEOR, peak=0.5)
    if plane:  # an aircraft crossing frames 1..3 along one line, blinking
        for i, x in zip((1, 2, 3), (20, 60, 100), strict=True):
            y = 8 + 0.1 * (x - 20)
            frames[i] = add_streak(frames[i], (x, y), (x + 40, y + 4), peak=0.4, blinks=5)
    return frames, mask


def _closest(streaks, frame, p0, p1):
    c = np.array([(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2])
    cands = [s for s in streaks if s.frame == frame]
    return min(cands, key=lambda s: np.hypot(*(np.array(s.center) - c)))


def test_detects_the_meteor_once_with_its_geometry():
    frames, mask = _sequence(plane=False)
    streaks = detect_streaks(frames, mask)
    assert [s.frame for s in streaks] == [3]
    s = streaks[0]
    true_len = np.hypot(60, 35)
    assert s.length_px == pytest.approx(true_len, rel=0.15)
    assert s.frames_present == 1 and s.straightness > 0.9


def _heavy_tailed(frames, scale=0.002, seed=10):
    """Laplace sensor noise: real night frames have far more >4 sigma pixels than a
    Gaussian, so a fixed noise multiple sits inside the sky background."""
    rng = np.random.default_rng(seed)
    return [f + rng.laplace(0, scale, f.shape[:2]).astype(np.float32)[..., None]
            for f in frames]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_single_frame_meteor_on_heavy_tailed_sky_counts_one_frame(seed):
    # regression: on real data the sky alone lit up 15-38% of the extended line in every
    # frame, so a one-frame meteor counted as 16 frames and was labelled a plane
    frames, mask = night_sequence(n=6, noise=0.0, seed=seed)
    frames = _heavy_tailed(frames, seed=10 + seed)
    frames[3] = add_streak(frames[3], *METEOR, peak=0.5)
    met = _closest(detect_streaks(frames, mask), 3, *METEOR)
    assert met.frames_present == 1


def test_plane_spans_frames_on_heavy_tailed_sky():
    frames, mask = _sequence()
    frames = _heavy_tailed(frames)
    plane = _closest(detect_streaks(frames, mask), 2, (60, 12), (100, 16))
    assert plane.frames_present == 3


def test_no_false_positives_on_stars_alone():
    frames, mask = night_sequence(n=6, noise=0.003)
    assert detect_streaks(frames, mask) == []


def test_plane_spans_frames_and_blinks():
    frames, mask = _sequence()
    streaks = detect_streaks(frames, mask)
    plane = _closest(streaks, 2, (60, 12), (100, 16))
    assert plane.frames_present == 3


def test_rule_review_separates_meteor_and_plane():
    from lumora.ai.meteor import METEOR_REVIEW
    from lumora.multi.meteors import to_candidates

    frames, mask = _sequence()
    streaks = detect_streaks(frames, mask)
    cands = to_candidates(streaks, frames)
    review = METEOR_REVIEW.fallback(__import__("lumora.ai.meteor", fromlist=["x"])
                                    .MeteorReviewRequest(candidates=cands))
    labels = {v.id: v.label for v in review.verdicts}
    met = _closest(streaks, 3, *METEOR)
    assert labels[met.id] == "meteor"
    plane = _closest(streaks, 2, (60, 12), (100, 16))
    assert labels[plane.id] == "plane"
    assert all(c.crop_jpeg[:2] == b"\xff\xd8" for c in cands)


def test_composite_adds_the_meteor_onto_the_stack_only_there():
    from lumora.multi.astro_stack import stack_sky_and_ground

    frames, mask = _sequence(plane=False)
    base = stack_sky_and_ground(frames, mask, 0, "sigma_clip")["composite"]
    streaks = detect_streaks(frames, mask)
    out = composite_meteors(base, frames, streaks, mask)
    # the meteor lands where frame 3's sky maps onto the stack (frame 0), a few px away
    gain = (out - base)[10:65, 20:100, 1].max()
    assert gain > 0.3  # most of the 0.5 peak
    far = np.ones(mask.shape, bool)
    far[10:65, 20:100] = False
    assert np.abs(out - base)[far].max() < 1e-3


# ---- the composite plan decision ---------------------------------------------------------

def _plan_req():
    from lumora.ai.meteor_composite import build_composite_request
    from lumora.multi.meteors import to_candidates

    frames, mask = _sequence()
    streaks = detect_streaks(frames, mask)
    cands = to_candidates(streaks, frames)
    from lumora.ai.meteor import METEOR_REVIEW, MeteorReviewRequest

    review = METEOR_REVIEW.fallback(MeteorReviewRequest(candidates=cands))
    return build_composite_request(frames[0], streaks, review), streaks


def test_composite_fallback_keeps_confident_meteors():
    from lumora.ai.meteor_composite import COMPOSITE_TASK

    req, streaks = _plan_req()
    plan = COMPOSITE_TASK.fallback(req)
    met = _closest(streaks, 3, *METEOR)
    assert plan.include == [met.id] and plan.blend == "lighten"
    assert len(req.thumbnails) == 1


@pytest.mark.parametrize("bad, msg", [
    ({"include": ["nope"]}, "unknown"),
    ({"include": [], "brightness": 9}, "brightness"),
])
def test_composite_check_rejects(bad, msg):
    from lumora.ai.meteor_composite import COMPOSITE_TASK
    from lumora.ai.task import TaskError

    req, _ = _plan_req()
    with pytest.raises(TaskError, match=msg):
        COMPOSITE_TASK.parse(req, json.dumps(bad))


# ---- tools: detect -> (AI reviews) -> prepare composite -> (AI plans) -> composite ----------

@pytest.fixture
def night(tmp_path):
    from lumora.core.io import write_linear_tiff
    from lumora.multi.astro_stack import stack_sky_and_ground

    frames, mask = _sequence()
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    base = write_linear_tiff(stack_sky_and_ground(frames, mask, 0)["composite"],
                             tmp_path / "stack.tif")
    return files, str(base)


def test_meteor_tools_end_to_end_with_ai_answers(night, tmp_path):
    from lumora.agent.tools import run_tool

    files, base = night
    det = run_tool("detect_meteors", {"files": files})
    assert det["task"] == "meteor_review" and len(det["candidates"]) >= 2
    met = next(c for c in det["candidates"] if c["frame"] == 3
               and abs(c["length_px"] - 69) < 12)
    verdicts = [{"id": c["id"], "label": "meteor" if c["id"] == met["id"] else "plane",
                 "confidence": 0.9} for c in det["candidates"]]
    prep = run_tool("prepare_meteor_composite", {"review_request": det["request"],
                                                 "review": {"verdicts": verdicts},
                                                 "base_path": base})
    assert prep["task"] == "meteor_composite"
    bad = run_tool("composite_meteors", {"request": prep["request"],
                                         "plan": {"include": ["zzz"]},
                                         "output_path": str(tmp_path / "x.tif")})
    assert bad["rejected"]
    res = run_tool("composite_meteors", {"request": prep["request"], "decided_by": "claude",
                                         "plan": {"include": [met["id"]], "blend": "screen",
                                                  "brightness": 1.2},
                                         "output_path": str(tmp_path / "m.tif")})
    assert res["included"] == [met["id"]] and (tmp_path / "m.tif").exists()


def test_composite_meteors_rule_path(night, tmp_path):
    from lumora.agent.tools import run_tool

    files, base = night
    det = run_tool("detect_meteors", {"files": files})
    res = run_tool("composite_meteors", {"review_request": det["request"], "base_path": base,
                                         "output_path": str(tmp_path / "r.jpg")})
    assert res["decided_by"] == "rule" and len(res["included"]) == 1


def test_a_wavering_meteor_does_not_blink():
    """Found on a real Perseid: three even ripples in one continuous line passed for strobes,
    and the hint kept its picture from the AI."""
    from lumora.ai.meteor import METEOR_REVIEW, MeteorReviewRequest, _blinks
    from lumora.multi.meteor_filters import MeteorCandidate

    prof = [0.1] * 8 + [0.5, 0.8, 0.6, 0.5, 0.8, 0.6, 0.5, 0.8, 0.5] + [0.1] * 8
    strobes = [0.1, 0.1, 0.1, 0.9] * 5
    assert not _blinks(prof) and _blinks(strobes)
    crop = b"\xff\xd8crop"
    one = {"length_px": 800, "straightness": 1.0, "crop_jpeg": crop}
    req = MeteorReviewRequest(candidates=[
        MeteorCandidate(id="m", brightness_profile=prof, **one),
        MeteorCandidate(id="single", brightness_profile=strobes, **one)])
    assert [v.label for v in METEOR_REVIEW.fallback(req).verdicts] == ["meteor", "plane"]
    assert len(METEOR_REVIEW.message(req)[1]) == 2  # what one frame shows is always looked at


def test_blink_rule_handles_plateau_peaks():
    from lumora.ai.meteor import _blinks

    prof = [0.1] * 32
    for p in (2, 7, 12, 17, 22, 27):
        prof[p] = prof[p + 1] = 1.0  # each strobe spans two samples
    assert _blinks(prof)


# ---- #82: faint meteors: full resolution, short bursts, horizon margin ----------------------

class _SyntheticFrames:
    """Frames built on access and never kept (a long full-resolution sequence on disk)."""

    def __init__(self, frames):
        self._frames = frames

    def __len__(self):
        return len(self._frames)

    def __getitem__(self, i):
        return self._frames[i].copy()


def _wide_sequence(n=5, h=500, w=6000, noise=0.004, seed=4):
    frames, mask = night_sequence(n=n, h=h, w=w, n_stars=300, noise=noise, seed=seed,
                                  horizon=False)
    return frames, mask


FAINT = [((800.0, 100.0), (818.0, 108.0)), ((3000.0, 300.0), (3016.0, 288.0)),
         ((5200.0, 200.0), (5219.0, 205.0))]  # ~20 px long at full resolution


def test_faint_short_streaks_found_at_full_resolution_and_lost_downscaled():
    from lumora.core.frames import downscale

    frames, mask = _wide_sequence()
    for p0, p1 in FAINT:  # SNR ~6 per pixel against the sensor noise
        frames[2] = add_streak(frames[2], p0, p1, peak=0.024, taper=False)
    report: dict = {}
    full = detect_streaks(frames, mask, report=report)
    for p0, p1 in FAINT:
        s = _closest(full, 2, p0, p1)
        assert np.hypot(s.center[0] - (p0[0] + p1[0]) / 2,
                        s.center[1] - (p0[1] + p1[1]) / 2) < 5
    assert report["resolution"] == [6000, 500] and len(report["noise"]) == 5
    small = [downscale(f, 2400) for f in frames]
    assert [s for s in detect_streaks(small, downscale(mask, 2400)) if s.frame == 2] == []


@pytest.mark.parametrize("n", [4, 3, 2])
def test_short_burst_meteor_is_detected(n):
    frames, mask = night_sequence(n=n, noise=0.003)
    frames[1] = add_streak(frames[1], *METEOR, peak=0.5)
    s = _closest(detect_streaks(frames, mask), 1, *METEOR)
    assert s.length_px == pytest.approx(np.hypot(60, 35), rel=0.15)


def test_single_frame_uses_the_stack_as_background():
    frames, mask = night_sequence(n=4, noise=0.003)
    background = np.median(np.stack(frames), axis=0)
    one = add_streak(frames[2], *METEOR, peak=0.5)
    (s,) = detect_streaks([one], mask, background=background)
    assert s.frame == 0 and s.length_px == pytest.approx(np.hypot(60, 35), rel=0.15)
    with pytest.raises(ValueError, match="background"):
        detect_streaks([one], mask)


def test_meteor_just_above_the_horizon_is_kept_whole():
    h, w = 400, 300
    frames, true_mask = night_sequence(n=6, h=h, w=w, noise=0.003, seed=5)
    hz = int(np.argmin(true_mask[:, 150]))  # first ground row in column 150
    p0, p1 = (150.0, hz - 5.0), (110.0, hz - 45.0)  # starts 5 px above the horizon
    frames[3] = add_streak(frames[3], p0, p1, peak=0.4, taper=False)
    rough = np.zeros_like(true_mask)  # a rough mask whose edge sits 14 px too high
    rough[:-14] = true_mask[14:]
    s = _closest(detect_streaks(frames, rough), 3, p0, p1)
    lo = max((s.x0, s.y0), (s.x1, s.y1), key=lambda p: p[1])  # the end nearest the ground
    assert np.hypot(lo[0] - p0[0], lo[1] - p0[1]) < 3
    assert s.length_px == pytest.approx(np.hypot(40, 40), rel=0.15)


def test_tiled_detection_memory_does_not_grow_with_sequence_length():
    import tracemalloc

    def peak(n):
        frames, mask = _wide_sequence(n=n, h=600, w=2400, noise=0.003)
        seq = _SyntheticFrames(frames)
        tracemalloc.start()
        tracemalloc.reset_peak()
        detect_streaks(seq, mask, tile=256)
        p = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return p

    lum = 600 * 2400 * 4
    p6, p12 = peak(6), peak(12)
    assert p12 < 1.25 * p6
    assert p12 < 14 * lum  # a few luminance frames, not the sequence


def test_detect_meteors_tool_reports_full_resolution(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff

    frames, _ = _sequence(plane=False)
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    det = run_tool("detect_meteors", {"files": files[:4]})
    info = det["detection"]
    assert info["resolution"] == [160, 120] and info["scale"] == 1.0
    assert len(info["noise"]) == 4 and info["horizon_margin_px"] > 0
    assert any(c["frame"] == 3 for c in det["candidates"])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_matched_pass_adds_no_false_positives_on_heavy_tailed_sky(seed):
    frames, mask = night_sequence(n=6, noise=0.0, seed=seed)
    report: dict = {}
    assert detect_streaks(_heavy_tailed(frames, seed=20 + seed), mask, report=report) == []
    assert report["passes"] == {"direct": 0, "matched": 0}


# ---- #80: composite from each meteor's own pixels at measured brightness ratios -----------

RATIO_METEORS = {2: ((20.0, 15.0), (70.0, 40.0)), 4: ((90.0, 10.0), (140.0, 35.0)),
                 6: ((40.0, 45.0), (90.0, 70.0))}  # frame -> streak, all ~56 px long
RATIO_PEAKS = {2: 0.1, 4: 0.2, 6: 0.4}  # true brightness 1:2:4
EXPOSURES = [1.0, 1.0, 1.5, 1.0, 0.6, 1.0, 1.3, 1.0]  # relative exposure per frame


def _ratio_sequence():
    """Meteors with true flux 1:2:4 in frames shot at different exposures (everything in a
    frame, sky and meteor, scales with its exposure)."""
    frames, mask = night_sequence(n=8, noise=0.002, seed=3, n_stars=40)
    for i, (p0, p1) in RATIO_METEORS.items():
        frames[i] = add_streak(frames[i], p0, p1, peak=RATIO_PEAKS[i])
    return [f * e for f, e in zip(frames, EXPOSURES, strict=True)], mask


def _ratio_setup():
    from lumora.multi.astro_stack import stack_sky_and_ground

    frames, mask = _ratio_sequence()
    base = stack_sky_and_ground([frames[i] for i in (0, 1, 3, 5, 7)], mask, 0,
                                "sigma_clip")["composite"]
    streaks = [_closest(detect_streaks(frames, mask), i, *RATIO_METEORS[i])
               for i in RATIO_METEORS]
    return base, frames, mask, streaks


def test_detection_survives_mixed_exposures():
    frames, mask = _ratio_sequence()
    streaks = detect_streaks(frames, mask)
    for i, (p0, p1) in RATIO_METEORS.items():
        s = _closest(streaks, i, p0, p1)
        assert s.length_px == pytest.approx(np.hypot(p1[0] - p0[0], p1[1] - p0[1]), rel=0.25)


@pytest.mark.parametrize("blend", ["add", "lighten", "screen"])
def test_composite_keeps_measured_flux_ratios_across_exposures(blend):
    from lumora.multi.meteors import composite_meteors_report

    base, frames, mask, streaks = _ratio_setup()
    out, report = composite_meteors_report(base, frames, streaks, mask, blend=blend)
    by_frame = {m.frame: m for m in report}
    norm = [by_frame[i].flux_normalized for i in (2, 4, 6)]
    assert norm[1] / norm[0] == pytest.approx(2.0, rel=0.05)
    assert norm[2] / norm[0] == pytest.approx(4.0, rel=0.05)
    got = [by_frame[i].output_flux for i in (2, 4, 6)]
    # lighten hides meteor light behind brighter stack pixels (stars), by definition; the
    # report says so per meteor instead of the composite silently changing the ratios
    tol = 0.1 if blend == "lighten" else 0.05
    assert got[1] / got[0] == pytest.approx(2.0, rel=tol)
    assert got[2] / got[0] == pytest.approx(4.0, rel=tol)
    for m in report:
        assert not m.overridden and m.scale == 1.0
        assert m.ratio_kept == (abs(m.output_flux / m.flux_normalized - 1) <= 0.05)
    if blend != "lighten":
        assert all(m.ratio_kept for m in report)
    # measured in the pixels too: the light each meteor adds to the base
    if blend == "add":
        from lumora.core.color import luminance

        sums = []
        for s in streaks:  # one meteor at a time, so overlapping boxes do not mix
            alone = composite_meteors_report(base, frames, [s], mask, blend="add")[0]
            sums.append(float(luminance(alone - base).sum()))
        assert sum(sums) == pytest.approx(float(luminance(out - base).sum()), rel=1e-4)
        assert sums[1] / sums[0] == pytest.approx(2.0, rel=0.05)
        assert sums[2] / sums[0] == pytest.approx(4.0, rel=0.05)


def _known_light(peak, seed, noise=0.004):
    """A streak of known light on a noisy sky: (frames, mask, streak, its true light per
    channel inside the streak mask). The stars stand still, so the neighbour median removes
    them and only the noise is left; the frame is large enough that the streak does not
    shift the frame's own sky level."""
    from lumora.multi.meteors import Streak, streak_mask

    frames, mask = night_sequence(n=6, h=240, w=320, noise=noise, seed=seed, n_stars=200,
                                  rot_deg=0.0, shift=(0.0, 0.0))
    (p0, p1), clean = METEOR, frames[3]
    frames[3] = add_streak(clean, p0, p1, peak=peak, width=3)
    s = Streak("m", 3, *p0, *p1, length_px=69.5, width_px=3.0, straightness=1.0, peak=peak)
    light = (frames[3] - clean) * streak_mask(s, mask.shape)[..., None]
    return frames, mask, s, light.sum(axis=(0, 1))


@pytest.mark.parametrize("peak", [0.1, 0.03])
def test_noise_is_not_counted_as_meteor_light(peak):
    # regression: only the positive half of the noise was kept, so the fainter the meteor
    # the brighter it came out (7 % too bright at peak 0.1, 27 % at 0.03)
    from lumora.core.color import luminance
    from lumora.multi.meteors import composite_meteors_report

    measured, added = [], []
    for seed in range(8):  # the mean over skies: one sky's own noise is not a bias
        frames, mask, s, true = _known_light(peak, seed)
        base = np.mean(frames[:3], axis=0)
        out, (m,) = composite_meteors_report(base, frames, [s], mask, blend="add")
        measured.append(m.flux / float(luminance(true[None, None])[0, 0]))
        added.append((out - base).sum(axis=(0, 1)) / (true * m.gain))
    assert np.mean(measured) == pytest.approx(1.0, abs=0.04)
    np.testing.assert_allclose(np.mean(added, axis=0), 1.0, atol=0.05)  # every channel


def test_meteor_light_keeps_the_unclipped_sum_and_never_grows():
    from lumora.multi.meteors import meteor_light

    rng = np.random.default_rng(0)
    smask = np.zeros((40, 60), np.float32)
    smask[10:30, 10:50] = 0.7
    res = rng.normal(0, 0.01, (40, 60, 3)).astype(np.float32)
    res[18:22, 15:45] += np.array([0.05, 0.02, 0.1], np.float32)
    light = meteor_light(res, smask)
    clipped = np.clip(res, 0, None) * smask[..., None]
    np.testing.assert_allclose(light.sum((0, 1)), (res * smask[..., None]).sum((0, 1)),
                               rtol=1e-4)
    assert (light >= 0).all() and (light <= clipped).all()
    # nothing to correct: the pixels are returned as they are
    np.testing.assert_array_equal(meteor_light(clipped, smask), clipped * smask[..., None])
    # no light above the sky: nothing is added, and nothing is divided by zero
    assert not meteor_light(-np.abs(res), smask).any()
    assert not meteor_light(res - 1.0, smask).any()


def test_global_brightness_scales_every_meteor_equally():
    from lumora.multi.meteors import composite_meteors_report

    base, frames, mask, streaks = _ratio_setup()
    _, one = composite_meteors_report(base, frames, streaks, mask, blend="add")
    _, two = composite_meteors_report(base, frames, streaks, mask, blend="add",
                                      brightness=1.5)
    for a, b in zip(one, two, strict=True):
        assert b.output_flux / a.output_flux == pytest.approx(1.5, rel=1e-3)
        assert b.ratio_kept and b.scale == 1.5


def test_composite_adds_only_the_source_frame_pixels_inside_the_streak():
    import cv2

    from lumora.multi.astro_stack import register_sky
    from lumora.multi.meteors import _neighbours, composite_meteors_report, streak_mask

    base, frames, mask, streaks = _ratio_setup()
    s = next(st for st in streaks if st.frame == 4)
    out, report = composite_meteors_report(base, frames, [s], mask, blend="add")
    (m,) = report
    h, w = base.shape[:2]
    from lumora.core.color import luminance

    lv = {j: float(np.median(luminance(frames[j])[mask > 0.5])) for j in range(len(frames))}
    src = frames[4]
    bg = np.median(np.stack([frames[j] * (lv[4] / lv[j]) for j in _neighbours(4, 8, 2)]), 0)
    light = (src - bg) * streak_mask(s, (h, w))[..., None]
    meteor = np.clip(light, 0, None)  # one factor per channel: the sum with the noise's
    meteor = meteor * (light.sum(axis=(0, 1)) / meteor.sum(axis=(0, 1)))  # negative half
    warp = register_sky(base, src, mask)
    expected = cv2.warpAffine(meteor * m.gain * m.scale, warp, (w, h),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    np.testing.assert_allclose(out - base, expected, atol=2e-3)
    support = cv2.warpAffine(streak_mask(s, (h, w)), warp, (w, h),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0
    assert np.abs(out - base)[~support].max() == 0.0


def test_user_override_sets_one_meteor_and_ignores_the_global_scale():
    from lumora.multi.meteors import composite_meteors_report

    base, frames, mask, streaks = _ratio_setup()
    s4 = next(s for s in streaks if s.frame == 4).id
    _, plain = composite_meteors_report(base, frames, streaks, mask, blend="add")
    _, rep = composite_meteors_report(base, frames, streaks, mask, blend="add",
                                      brightness=1.5, overrides={s4: 0.5})
    a = {m.id: m for m in plain}
    for m in rep:
        if m.id == s4:
            assert m.overridden and m.scale == 0.5 and not m.ratio_kept
            assert m.output_flux / a[m.id].output_flux == pytest.approx(0.5, rel=1e-3)
        else:
            assert not m.overridden and m.scale == 1.5 and m.ratio_kept


def test_unknown_override_id_is_an_error():
    from lumora.multi.meteors import composite_meteors_report

    base, frames, mask, streaks = _ratio_setup()
    with pytest.raises(ValueError, match="unknown"):
        composite_meteors_report(base, frames, streaks, mask, overrides={"zzz": 2.0})


def test_plan_cannot_set_per_meteor_gains():
    from lumora.ai.meteor_composite import COMPOSITE_TASK
    from lumora.ai.task import TaskError

    req, streaks = _plan_req()
    met = _closest(streaks, 3, *METEOR)
    for bad in ({"include": [met.id], "gains": {met.id: 3.0}},
                {"include": [met.id], "overrides": {met.id: 3.0}}):
        with pytest.raises(TaskError):
            COMPOSITE_TASK.parse(req, json.dumps(bad))


def test_composite_tool_reports_per_meteor_flux_and_locks_user_gains(night, tmp_path):
    from lumora.agent.tools import run_tool

    files, base = night
    det = run_tool("detect_meteors", {"files": files})
    met = next(c for c in det["candidates"] if c["frame"] == 3
               and abs(c["length_px"] - 69) < 12)
    verdicts = [{"id": c["id"], "label": "meteor" if c["id"] == met["id"] else "plane",
                 "confidence": 0.9} for c in det["candidates"]]
    prep = run_tool("prepare_meteor_composite", {"review_request": det["request"],
                                                 "review": {"verdicts": verdicts},
                                                 "base_path": base})
    res = run_tool("composite_meteors", {
        "request": prep["request"], "plan": {"include": [met["id"]], "brightness": 1.8},
        "meteor_gains": {met["id"]: 0.7}, "output_path": str(tmp_path / "m.tif")})
    (m,) = res["meteors"]
    assert m["id"] == met["id"] and m["overridden"] and m["scale"] == 0.7
    assert m["flux"] > 0 and m["output_flux"] > 0 and m["ratio_kept"] is False
    bad = run_tool("composite_meteors", {
        "request": prep["request"], "plan": {"include": [met["id"]]},
        "meteor_gains": {"zzz": 1.0}, "output_path": str(tmp_path / "x.tif")})
    assert bad["rejected"] and "zzz" in bad["reason"]
