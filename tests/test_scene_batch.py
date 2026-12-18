"""Two-pass batch editing spends one external decision per scene and one review sheet."""

import json

import numpy as np

from lumora.agent.tools import REGISTRY
from lumora.ai import external
from lumora.ai.meteor import METEOR_REVIEW, MeteorCandidate, MeteorReviewRequest
from lumora.ai.request import encode_jpeg
from lumora.core.io import write_linear_tiff
from tests.e2e.conftest import plan_answer
from tests.synthetic import detail_scene


def test_two_scenes(tmp_path):
    a = detail_scene()
    files = [str(write_linear_tiff(img * (.6 + .06 * i), tmp_path / f"{j}-{i}.tif"))
             for j, img in enumerate([a, np.flip(a, 0)]) for i in range(6)]
    tool = REGISTRY["edit_batch"]
    start = tool({"files": files, "prompt": "cool"})
    assert len(start["requests"]) == 2
    assert len(list(tmp_path.rglob("request.json"))) == 2
    assert "schema" not in json.dumps(start)
    answers = [{"request": r["request"], "answer": plan_answer({"tone": {"contrast": .1}})}
               for r in start["requests"]]
    done = tool({"files": files, "answers": answers})
    assert len(done["images"]) == 1 and len(done["photos"]) == 12
    for group in (done["photos"][:6], done["photos"][6:]):
        assert np.ptp([row["p50"] for row in group]) < .02
        assert all("checks" in row for row in group)
    assert tool({"files": files, "answers": answers})["rejected"]


def test_meteor_tiles(tmp_path):
    crop = encode_jpeg(detail_scene()[:80, :80])
    candidates = [MeteorCandidate(id=f"m{i}", length_px=75, crop_jpeg=crop)
                  for i in range(40)]
    candidates[1].frames_present = 4
    candidates[1].brightness_profile = [.5] * 12
    candidates[2].brightness_profile = [.1, 1., .1, .1] * 5
    req = MeteorReviewRequest(candidates=candidates)
    text, images = METEOR_REVIEW.message(req)
    assert len(images) == 2
    assert text.count("tile ") == 38
    assert "satellite" in text and "plane" in text
    directory = external.prepare(METEOR_REVIEW, req, tmp_path)
    assert len(external.describe(directory)["images"]) == 2
    assert external.load(directory)[1].candidates[0].crop_jpeg == crop
    assert len(METEOR_REVIEW.fallback(req).keep()) == 38


def test_changed_target_is_not_overwritten(tmp_path):
    from lumora.ai.session import EditSession

    img = detail_scene()
    files = [str(write_linear_tiff(img * gain, tmp_path / f"{i}.tif"))
             for i, gain in enumerate([.7, .8])]
    tool = REGISTRY["edit_batch"]
    first = tool({"files": files})["requests"][0]
    changed = EditSession.open(files[0]).tweak({"tone.exposure_ev": 1.})
    result = tool({"files": files, "answers": [
        {"request": first["request"], "answer": plan_answer()}]})
    assert result["rejected"]
    assert EditSession.open(files[0]).state.head == changed.id


def test_colour_match_keeps_locked_exposure(tmp_path):
    from lumora.ai.scenes import _signature
    from lumora.ai.session import EditSession

    img = detail_scene() * .7
    src = str(write_linear_tiff(img, tmp_path / "base.tif"))
    cast = img * np.float32([1.08, 1., .91])
    dst = str(write_linear_tiff(cast, tmp_path / "cast.tif"))
    from lumora.ai.batch import sync

    a, b = EditSession.open(src), EditSession.open(dst)
    a.tweak({"tone.exposure_ev": .2})
    b.tweak({"tone.exposure_ev": .1})
    target = _signature(a._display(a.current(), 256))
    before = _signature(b._display(b.current(), 256))
    sync(src, [dst], match_scene=True)
    b = EditSession.open(dst)
    after = _signature(b._display(b.current(), 256))
    assert b.current().tone.exposure_ev == .1
    assert np.linalg.norm(after[1:] - target[1:]) < np.linalg.norm(before[1:] - target[1:])


def test_astro_sheet_keeps_numeric_outlier(monkeypatch):
    from lumora.ai.astro import build_astro_request
    from lumora.multi import astro_stack, frame_checks

    img = detail_scene()[:64, :64]
    monkeypatch.setattr(astro_stack, "sky_mask_from_motion", lambda fs: np.ones(img.shape[:2]))
    monkeypatch.setattr(astro_stack, "star_quality", lambda *_: dict(
        stars=100, fwhm_px=2., elongation=1., background=.1, noise=.002))
    monkeypatch.setattr(frame_checks, "frame_checks", lambda *_: [
        {"exposure_ev": 3. if i == 1 else 0.} for i in range(100)])
    req = build_astro_request([img] * 100)
    assert len(req.shown) == 36 and 1 in req.shown
    assert len(req.frames) == 100
