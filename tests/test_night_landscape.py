"""One evening's RAW files to one picture: sorted, calibrated, merged, stacked and joined."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.core.color import luminance
from lumora.core.io import read_image
from tests.synthetic import night_shoot

pytest.importorskip("rawpy")


@pytest.fixture(scope="module")
def evening(tmp_path_factory):
    d = tmp_path_factory.mktemp("evening")
    return {**night_shoot(d), "dir": d}


@pytest.fixture(scope="module")
def done(evening, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "night.tif"
    return run_tool("run_pipeline", {"recipe": "night_landscape", "files": [str(evening["dir"])],
                                     "output_path": str(out)}), out


def names(paths):
    return sorted(Path(p).name for p in paths)


def test_every_frame_finds_its_place(evening, done):
    res, _ = done
    assert res["status"] == "done", res
    sets = res["sets"]
    assert sets["sky"] == names(evening["sky"])
    assert [sorted(p) for p in sets["foreground"]] == [names(p) for p in evening["foreground"]]
    assert sets["darks"] == names(evening["darks"]) and sets["flats"] == names(evening["flats"])
    assert sets["unused"] == []
    assert [s["tool"] for s in res["steps"]] == [
        "night_sets", "merge_hdr", "merge_hdr", "stack_focus", "stack_astro", "join_sky"]
    assert "prepare_background" in res["sky_cleanup"] and Path(res["matte_path"]).is_file()
    assert res["next"]["tool"] == "prepare_edit" and len(json.dumps(res)) < 8000


def crop_of(res, truth, mask):
    x0, y0, x1, y1 = next(s for s in res["steps"] if s["tool"] == "join_sky")["join"]["crop"]
    return truth[y0:y1, x0:x1], mask[y0:y1, x0:x1] > 0.5


def test_the_land_is_sharp_near_and_far(evening, done):
    res, out = done
    img, (truth, sky) = read_image(out).data, crop_of(done[0], evening["truth"], evening["mask"])
    assert img.shape == truth.shape

    def detail(a):
        y = luminance(a)
        return np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.5)) / np.median(y[~sky])

    land = cv2.erode((~sky).astype(np.uint8), np.ones((15, 15))) > 0
    rows = np.nonzero(land.any(axis=1))[0]
    middle = (rows[0] + rows[-1]) // 2
    for part in (np.s_[:middle], np.s_[middle:-8]):
        got, want = (detail(a)[part][land[part]].mean() for a in (img, truth))
        assert 0.7 < got / want < 1.4


def test_the_stars_are_round_and_the_sky_even(evening, done):
    from lumora.multi.astro_stack import star_quality

    img, (truth, sky) = read_image(done[1]).data, crop_of(done[0], evening["truth"],
                                                         evening["mask"])
    clear = cv2.erode(sky.astype(np.uint8), np.ones((9, 9))).astype(np.float32)
    got, want = star_quality(img, clear), star_quality(truth, clear)
    assert got["elongation"] < 1.35 and got["stars"] > 0.6 * want["stars"]
    # neither glow nor hot pixels nor dark corners: the right edge as bright as it should be
    band = np.s_[10:80, -30:-5]
    level = np.median(luminance(img)[10:80]) / np.median(luminance(truth)[10:80])
    assert abs(np.median(luminance(img)[band]) / np.median(luminance(truth)[band]) / level
               - 1) < 0.15


def test_an_answer_can_move_frames_and_finished_steps_are_kept(evening, tmp_path, monkeypatch):
    from lumora.ai.night_sets import NIGHT_SETS_TASK

    monkeypatch.setenv("LUMORA_AI_MODE", "review")
    monkeypatch.setattr(type(NIGHT_SETS_TASK), "confidence", lambda self, req, out: 0.3)
    args = {"recipe": "night_landscape", "files": [str(evening["dir"])],
            "output_path": str(tmp_path / "n.tif")}
    paused = run_tool("run_pipeline", args)
    assert paused["status"] == "paused" and paused["step"] == "night_sets"
    assert paused["request"]["task"] == "night_sets"
    plan = {"sky": ["0-5"], "foreground": [[9]], "darks": ["14-19"], "flats": []}
    res = run_tool("run_pipeline", {**args, "plans": {
        "night_sets": plan, "stack_astro": {"reference": 2, "method": "median",
                                            "separate_ground": False},
        "join_sky": {"sky_ev": 0.0}, "remove_background": {"remove": False}}})
    assert res["status"] == "done", res
    assert res["steps"][-1]["tool"] == "remove_background" and "sky_cleanup" not in res
    assert len(res["sets"]["sky"]) == 6 and len(res["sets"]["unused"]) == 13
    assert not [s for s in res["steps"] if s["tool"] in ("merge_hdr", "stack_focus")]


def test_without_a_foreground_the_land_comes_from_the_sky_frames(tmp_path):
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import night_sequence

    frames, _ = night_sequence(n=6, h=240, w=320, n_stars=300)
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    res = run_tool("run_pipeline", {"recipe": "night_landscape", "files": files,
                                    "output_path": str(tmp_path / "out.tif")})
    assert res["status"] == "done", res
    assert [s["tool"] for s in res["steps"]] == ["night_sets", "stack_astro"]
    assert any("foreground" in w for w in res["warnings"])


def test_plans_that_cannot_work_are_refused(evening, tmp_path):
    base = {"recipe": "night_landscape", "files": [str(evening["dir"])],
            "output_path": str(tmp_path / "x.tif")}
    for plan, says in (({"sky": ["0-5"], "foreground": [[5]]}, "twice"),
                       ({"sky": ["0-99"]}, "99"),
                       ({"sky": [1]}, "2 sky")):
        res = run_tool("run_pipeline", {**base, "plans": {"night_sets": plan}})
        assert res["rejected"] and says in res["reason"], res
    assert "stack_star_trails" in run_tool("run_pipeline", {
        **base, "plans": {"stack_star_trails": {}}})["reason"]


# ---- the rule --------------------------------------------------------------------------------

def frame(i, **kw):
    from lumora.ai.night_sets import NightFrame

    return NightFrame(**{"index": i, "taken_s": 60.0 * i, "exposure_s": 60.0, "iso": 1600,
                         "f_number": 2.8, "focal_length": 20.0, "level": 0.04, "structure": 0.3,
                         "stars": 80, "elongation": 1.1, "raw": True, **kw})


def decide(frames, travel=None):
    from lumora.ai.night_sets import NIGHT_SETS_TASK, NightSetsRequest

    req = NightSetsRequest(frames=frames, focus_travel=travel or {})
    out = NIGHT_SETS_TASK.fallback(req)
    NIGHT_SETS_TASK.check(req, out)
    return out, NIGHT_SETS_TASK.confidence(req, out)


def test_black_frames_are_darks_only_when_their_settings_belong_to_photos():
    dark = {"level": 0.0002, "structure": 0.0, "stars": 0}
    out, _ = decide([*(frame(i) for i in range(6)), frame(6, **dark), frame(7, **dark),
                     frame(8, **{**dark, "exposure_s": 1.0, "iso": 100})])
    assert out.darks == [6, 7] and out.foreground == [[8]]


def test_darks_with_strong_glow_are_not_starry_skies(tmp_path):
    from lumora.ai.night_sets import build_night_sets_request
    from tests.synthetic import write_synthetic_dng
    from tests.test_calibration import CAM

    rng = np.random.default_rng(0)
    h, w = 300, 400
    glow = 20 + 400 * np.exp(-(w - np.arange(w)) / 60)[None]
    files = []
    for i in range(2):
        files.append(tmp_path / f"a{i}.dng")
        write_synthetic_dng(files[-1], np.zeros((h, w, 3)), CAM, sensor=lambda x: 512 + rng.normal(
            glow, np.sqrt(16 + 2 * glow), x.shape))
    req, _ = build_night_sets_request(files)
    assert [f.stars for f in req.frames] == [0, 0]
    dark = {"level": 0.001, "structure": 0.007, "stars": 250, "hint": "dark"}
    out, _ = decide([*(frame(i) for i in range(6)), frame(6, **dark), frame(7, **dark)])
    assert out.sky == [*range(6)] and out.darks == [6, 7]  # the folder says so


def test_a_bracket_at_one_focus_and_repeats_stay_together():
    land = {"stars": 3, "elongation": 2.0}
    fr = [frame(i) for i in range(6)]
    fr += [frame(6 + i, exposure_s=t, iso=800, **land) for i, t in
           enumerate([30.0, 120.0, 30.0, 120.0])]
    out, _ = decide(fr)
    assert out.foreground == [[6, 7, 8, 9]]  # focus did not move: repeats against noise
    out, _ = decide(fr, travel={"120s ISO800 f/2.8": 0.8})
    assert out.foreground == [[6, 7], [8, 9]]


def test_odd_counts_make_the_rule_unsure():
    land = {"stars": 3, "elongation": 2.0, "iso": 800}
    fr = [frame(i) for i in range(6)] + [frame(6 + i, exposure_s=t, **land) for i, t in
                                         enumerate([30.0, 120.0, 30.0])]
    assert decide(fr[:6])[1] < 0.6  # no foreground
    assert decide(fr, travel={"30s ISO800 f/2.8": 0.8})[1] < 0.6
    assert decide(fr[:8])[1] >= 0.6
