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
    assert prep["task"] == "meteor_composite_plan"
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


def test_blink_rule_handles_plateau_peaks():
    from lumora.ai.meteor import _blinks

    prof = [0.1] * 32
    for p in (2, 7, 12, 17, 22, 27):
        prof[p] = prof[p + 1] = 1.0  # each strobe spans two samples
    assert _blinks(prof)
