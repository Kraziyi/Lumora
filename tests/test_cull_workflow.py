"""Culling workflow (#50, #4, #6, #139, #183): measure, group, choose, lock, write, hand off."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.core.image import Frame, linear_to_srgb
from lumora.cull import measure as M
from lumora.cull.catalog import Catalog
from lumora.masks.portrait import Face
from tests.synthetic import (
    detail_scene,
    focus_bracket,
    landscape_scene,
    night_sequence,
    pano_frames,
    pano_world,
    portrait_scene,
)

T0 = datetime(2026, 5, 1, 9, 0, 0)


def write(path, img, seconds, exposure=0.01, iso=100, f=8.0):
    from lumora.core.io import to_display
    from lumora.core.metadata import exif_tiff, jpeg_add

    u8 = (np.clip(to_display(img), 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", u8[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
    meta = {"make": "Test", "camera": "Cam", "exposure_time": exposure, "iso": iso, "f_number": f,
            "focal_length": 35, "captured_at": T0 + timedelta(seconds=seconds)}
    path.write_bytes(jpeg_add(enc.tobytes(), exif_tiff(meta), None))
    return path


def blur(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


@pytest.fixture
def shoot(tmp_path):
    """Burst of 4 (b1 sharpest), a bracket, a panorama, a focus stack, a single."""
    d = tmp_path / "shoot"
    d.mkdir()
    s = detail_scene(300, 400)
    for i, sig in enumerate((1.5, 0, 2.0, 1.0)):
        write(d / f"b{i}.jpg", blur(s, sig) if sig else s, i)
    for i, g in enumerate((0.25, 1.0, 4.0)):
        write(d / f"h{i}.jpg", np.clip(landscape_scene(300, 400)[0] * g * 0.5, 0, 1), 100 + i,
              exposure=0.01 * g)
    for i, f in enumerate(pano_frames(pano_world(), [0, 20, 40])[0]):
        write(d / f"p{i}.jpg", f, 200 + i)
    for i, f in enumerate(focus_bracket(detail_scene(300, 400, seed=3), 3)):
        write(d / f"s{i}.jpg", f, 300 + i)
    write(d / "z.jpg", landscape_scene(300, 400, seed=5)[0], 900)
    return d


# ---- measurements -----------------------------------------------------------------------------

@pytest.mark.parametrize("scene", [detail_scene(480, 640), landscape_scene(480, 640)[0],
                                   portrait_scene(512, 512, pores=0.03)[0]])
def test_focus_falls_with_blur_and_ignores_noise(scene):
    f = [M.measure(Frame(blur(scene, s) if s else scene))["focus"] for s in (0, 1, 2, 4)]
    assert f == sorted(f, reverse=True) and f[0] > 1.3 * f[2]
    rng = np.random.default_rng(1)
    noisy = np.clip(scene + rng.normal(0, 0.01, scene.shape), 0, None).astype(np.float32)
    assert M.measure(Frame(noisy))["focus"] <= 1.15 * f[0]


def test_sharp_subject_on_blurred_background_counts_as_sharp():
    img = np.full((480, 640, 3), 0.3, np.float32)
    img[160:320, 220:420] = detail_scene(160, 200)
    m = M.measure(Frame(img))
    assert M.quality(m["focus"]) > 0.7


@pytest.mark.parametrize("deg", [0, 30, 90, 135])
def test_motion_blur_direction(deg):
    k = np.zeros((21, 21), np.float32)
    k[10] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((10, 10), deg, 1), (21, 21))
    y = linear_to_srgb(cv2.filter2D(detail_scene(480, 640), -1, k / k.sum()).mean(2))
    m = M.motion_blur(y)
    assert m["strength"] > 0.6
    assert min(abs(m["deg"] - deg), 180 - abs(m["deg"] - deg)) <= 15


def test_plain_fog_is_not_called_out_of_focus():
    m = M.measure(Frame(np.full((200, 300, 3), 0.4, np.float32)))
    assert m["focus"] is None and M.rejects(m) is None


def test_only_hopeless_frames_are_rejected():
    s = detail_scene(300, 400)
    assert M.rejects(M.measure(Frame(s))) is None
    assert "black" in M.rejects(M.measure(Frame(s * 0.0005)))
    assert "blown" in M.rejects(M.measure(Frame(s * 50)))
    assert "focus" in M.rejects(M.measure(Frame(blur(s, 7))))


def _face(truth):
    return Face.from_landmarks(truth["landmarks"])


def close_eyes(img, truth):
    """Paint the eyes over with the skin around them and a thin lash line."""
    out = img.copy()
    h, w = img.shape[:2]
    skin = np.median(img[truth["skin"]], axis=0)
    iod = abs(truth["landmarks"]["eye_right"][0] - truth["landmarks"]["eye_left"][0]) * w
    for k in ("eye_left", "eye_right"):
        x, y = truth["landmarks"][k]
        c = (int(x * w), int(y * h))
        cv2.ellipse(out, c, (int(0.26 * iod), int(0.14 * iod)), 0, 0, 360, skin.tolist(), -1)
        cv2.ellipse(out, c, (int(0.22 * iod), int(0.05 * iod)), 0, 20, 160,
                    (0.02, 0.015, 0.01), max(1, int(0.02 * iod)))
    return out


@pytest.mark.parametrize("size,roll", [(256, 0), (512, 0), (512, 12)])
def test_eyes_open_and_closed(size, roll):
    img, t = portrait_scene(size, size, roll_deg=roll)
    y = linear_to_srgb(img.mean(2))
    yc = linear_to_srgb(close_eyes(img, t).mean(2))
    assert min(M.eyes_open(y, _face(t))) >= M.EYE_OPEN
    assert max(M.eyes_open(yc, _face(t))) < M.EYE_OPEN


def test_backlit_portrait_is_scored_on_the_face():
    img, t = portrait_scene(512, 512, pores=0.03)
    bright = img.copy()
    bright[t["background"]] = 3.0  # blown sky behind a well exposed face
    m = M.measure(Frame(bright), [_face(t)])
    assert m["exposure"]["clipped_pct"] > 20
    assert m["score"] > 0.5
    dark = M.measure(Frame(np.where(t["background"][..., None], 3.0, img * 0.06)
                           .astype(np.float32)), [_face(t)])
    assert dark["score"] < m["score"]


# ---- grouping -----------------------------------------------------------------------------------

def test_scan_groups_by_time_exposure_and_content(shoot):
    cat = Catalog(shoot)
    res = cat.scan()
    assert res["read"] == 14 and not res["skipped"]
    kinds = {g["photos"][0]: (g["kind"], len(g["photos"])) for g in cat.groups}
    assert kinds == {"b0.jpg": ("burst", 4), "h0.jpg": ("bracket", 3), "p0.jpg": ("panorama", 3),
                     "s0.jpg": ("focus_stack", 3), "z.jpg": ("single", 1)}
    assert Catalog(shoot).scan()["read"] == 0  # incremental
    write(shoot / "z.jpg", landscape_scene(300, 420, seed=6)[0], 900)
    assert Catalog(shoot).scan()["read"] == 1


def test_flying_subject_on_plain_sky_is_a_burst_not_a_panorama(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(5):
        im = 0.4 + rng.normal(0, 0.002, (300, 400, 3)).astype(np.float32)
        cv2.circle(im, (50 + 70 * i, 120 + 8 * i), 24, (0.1, 0.08, 0.05), -1)
        write(tmp_path / f"{i}.jpg", im, i * 0.5 // 1)
    cat = Catalog(tmp_path)
    cat.scan()
    assert [g["kind"] for g in cat.groups] == ["burst"]


def test_runner_on_a_soft_background_is_a_burst(tmp_path):
    """The match follows the contrasty subject, but the camera did not move."""
    back = blur(detail_scene(300, 400), 2)
    for i in range(5):
        im = back.copy()
        im[100:220, 40 + 50 * i:130 + 50 * i] = detail_scene(120, 90, seed=9)
        write(tmp_path / f"{i}.jpg", im, i)
    cat = Catalog(tmp_path)
    cat.scan()
    assert [g["kind"] for g in cat.groups] == ["burst"]


def test_retakes_a_minute_apart_are_near_duplicates(tmp_path):
    s = detail_scene(300, 400)
    write(tmp_path / "a.jpg", s, 0)
    write(tmp_path / "b.jpg", s * 0.98, 45)
    write(tmp_path / "c.jpg", landscape_scene(300, 400)[0], 90)
    cat = Catalog(tmp_path)
    cat.scan()
    assert [(g["kind"], len(g["photos"])) for g in cat.groups] == [
        ("near_duplicate", 2), ("single", 1)]


def test_unreadable_file_is_reported_and_the_rest_scanned(shoot):
    (shoot / "broken.jpg").write_bytes(b"not a photo")
    res = Catalog(shoot).scan()
    assert list(res["skipped"]) == ["broken.jpg"] and res["photos"] == 14


# ---- deciding -----------------------------------------------------------------------------------

def test_rules_pick_the_sharp_frame_and_keep_sets_together(shoot):
    out = run_tool("cull_group", {"folder": str(shoot)})
    assert out["decided"] == 14 and out["decided_by"] == "rule" and out["remaining"] == 0
    cat = Catalog(shoot)
    assert [n for n in cat.kept() if n[0] == "b"] == ["b1.jpg"]
    assert "softer than" in cat.decisions["b2.jpg"]["reason"]
    assert {"h0.jpg", "h1.jpg", "h2.jpg", "p0.jpg", "s2.jpg", "z.jpg"} <= set(cat.kept())


def test_external_answer_is_checked_recorded_and_undone(shoot):
    run_tool("cull_scan", {"folder": str(shoot)})
    req = run_tool("prepare_cull_group", {"folder": str(shoot), "groups": ["g1"],
                                          "prompt": "I like the soft one"})
    assert req["task"] == "cull_group" and "b0.jpg" not in req["message"]  # no file names out
    good = {"groups": [{"group": "g1", "frames": [
        {"id": f"f{i}", "keep": i == 1, "rating": 4 if i == 1 else 1, "reason": "x"}
        for i in range(1, 5)]}], "message": "picked f1"}
    missing = json.loads(json.dumps(good))
    missing["groups"][0]["frames"].pop()
    bad = run_tool("cull_group", {"request": req["request"], "plan": missing})
    assert bad["rejected"] and "f4" in bad["reason"]
    res = run_tool("cull_group", {"request": req["request"], "plan": good,
                                  "decided_by": "claude"})
    assert res["decided"] == 4 and Catalog(shoot).decisions["b0.jpg"]["by"] == "claude"
    assert sorted(run_tool("cull_undo", {"folder": str(shoot)})["undone"]) == [
        "b0.jpg", "b1.jpg", "b2.jpg", "b3.jpg"]
    assert not Catalog(shoot).decisions


def test_the_persons_choice_is_locked(shoot):
    run_tool("cull_scan", {"folder": str(shoot)})
    run_tool("cull_set", {"folder": str(shoot), "photos": ["b2.jpg"], "rating": 5,
                          "reason": "the expression"})
    run_tool("cull_group", {"folder": str(shoot)})
    cat = Catalog(shoot)
    assert cat.decisions["b2.jpg"]["rating"] == 5
    assert [n for n in cat.kept() if n[0] == "b"] == ["b2.jpg"]  # no second pick beside it
    req = run_tool("prepare_cull_group", {"folder": str(shoot), "groups": ["g1"]})
    assert '"locked"' in req["message"] and "the expression" in req["message"]
    plan = {"groups": [{"group": "g1", "frames": [
        {"id": f"f{i}", "keep": i == 2, "rating": 4 if i == 2 else 1} for i in range(1, 5)]}]}
    res = run_tool("cull_group", {"request": req["request"], "plan": plan})
    assert res["rejected"] and "f3" in res["reason"]
    run_tool("cull_set", {"folder": str(shoot), "photos": ["b2.jpg"], "unlock": True})
    run_tool("cull_group", {"folder": str(shoot), "groups": ["g1"]})
    assert "b1.jpg" in Catalog(shoot).kept()


def test_builtin_model_decides_and_failures_fall_back(shoot):
    from lumora.ai.cull import CULL_TASK, build_group_request
    from lumora.ai.providers.scripted import ScriptedVLM
    from lumora.ai.task import run_task

    cat = Catalog(shoot)
    cat.scan()
    req = build_group_request(cat, ["g1"])
    res = run_task(CULL_TASK, req, [ScriptedVLM(["no", "still no"])])
    assert res.fell_back and [f.keep for f in res.output.groups[0].frames].count(True) == 1


def test_next_groups_share_a_sheet_of_24(tmp_path):
    from lumora.ai.cull import next_groups

    cat = Catalog(tmp_path)
    cat.data["photos"] = {}
    cat.data["groups"] = [{"id": f"g{i}", "photos": [f"{i}_{k}" for k in range(n)]}
                          for i, n in enumerate((10, 10, 10, 40, 1))]
    assert next_groups(cat) == ["g0", "g1"]
    for g in cat.groups[:3]:
        cat.decisions.update({p: {} for p in g["photos"]})
    assert next_groups(cat) == ["g3"]


def test_grouping_review_corrects_a_kind_and_survives_a_rescan(shoot):
    run_tool("cull_scan", {"folder": str(shoot)})
    assert run_tool("prepare_grouping_review", {"folder": str(shoot)})["groups"] == []
    req = run_tool("prepare_grouping_review", {"folder": str(shoot), "groups": ["g4", "g5"]})
    single = run_tool("review_grouping", {"request": req["request"], "plan": {"groups": [
        {"group": "g4", "kind": "burst"}, {"group": "g5", "kind": "panorama"}]}})
    assert single["rejected"]
    res = run_tool("review_grouping", {"request": req["request"], "plan": {"groups": [
        {"group": "g4", "kind": "burst", "reason": "people"}, {"group": "g5", "kind": "single"}]}})
    assert res["changed"] == [{"group": "g4", "from": "focus_stack", "to": "burst"}]
    write(shoot / "zz.jpg", landscape_scene(300, 400, seed=8)[0], 2000)
    cat = Catalog(shoot)
    cat.scan()
    assert cat.group("g4")["kind"] == "burst"


# ---- night, people -------------------------------------------------------------------------------

def test_cloudy_and_trailed_night_frames_are_dropped(tmp_path):
    frames = night_sequence(n=6, h=300, w=400, n_stars=250, rot_deg=0.0)[0]
    frames = [np.asarray(f, np.float32).copy() for f in frames]
    frames[2][:, :260] = np.median(frames[2], axis=(0, 1)) * 1.5  # cloud over two thirds
    k = np.zeros((9, 9), np.float32)
    k[4] = 1 / 9
    frames[4] = cv2.filter2D(frames[4], -1, k)
    for i, f in enumerate(frames):
        write(tmp_path / f"n{i}.jpg", np.clip(f * 3, 0, 1), i * 16, exposure=15, iso=3200, f=2.0)
    out = run_tool("cull_group", {"folder": str(tmp_path)})
    cat = Catalog(tmp_path)
    assert [g["kind"] for g in cat.groups] == ["astro_stack"], out
    assert cat.decisions["n2.jpg"]["rating"] == -1 and "cloud" in cat.decisions["n2.jpg"]["reason"]
    assert cat.decisions["n4.jpg"]["rating"] == -1 and "trailed" in cat.decisions["n4.jpg"][
        "reason"]
    assert cat.kept() == ["n0.jpg", "n1.jpg", "n3.jpg", "n5.jpg"]


def group_photo(closed=()):
    """Three people side by side; `closed`: whose eyes are shut."""
    parts, faces = [], []
    for i in range(3):
        img, t = portrait_scene(300, 200, seed=i, pores=0.03)
        parts.append(close_eyes(img, t) if i in closed else img)
        faces.append(Face.from_landmarks({k: ((x + i) / 3, y)
                                          for k, (x, y) in t["landmarks"].items()}))
    return np.hstack(parts), faces


@pytest.mark.parametrize("closed,good", [(((0,), (), (2,)), ["1.jpg"]),
                                         (((0,), (1,), (2,)), [])])
def test_group_photo_needs_everyones_eyes_open(tmp_path, closed, good):
    for i, c in enumerate(closed):
        write(tmp_path / f"{i}.jpg", group_photo(c)[0], i)
    cat = Catalog(tmp_path)
    cat.scan(detect=lambda img: group_photo()[1])
    out = run_tool("cull_group", {"folder": str(tmp_path)})
    p = out["people"][0]
    assert p["people"] == 3 and p["all_eyes_open"] == good
    if good:
        assert Catalog(tmp_path).kept() == good
    else:  # nobody is swapped; each person's best frame is named, left to right
        assert [n != f"{i}.jpg" for i, n in enumerate(p["best_per_person"])] == [True] * 3
    req = run_tool("prepare_cull_group", {"folder": str(tmp_path), "groups": ["g1"]})
    assert len(req["images"]) == 2  # whole frames and faces close up


# ---- results -------------------------------------------------------------------------------------

def test_shortlist_write_back_and_jobs(shoot):
    from lumora.cull.xmp import read_sidecar

    run_tool("cull_group", {"folder": str(shoot)})
    req = run_tool("prepare_cull_picks", {"folder": str(shoot), "target": 2})
    assert run_tool("cull_picks", {"request": req["request"], "plan": {
        "picks": [{"id": "p1"}, {"id": "p1"}]}})["rejected"]
    res = run_tool("cull_picks", {"request": req["request"], "plan": {
        "picks": [{"id": "p1", "reason": "light"}]}})
    assert res["picks"] == [{"file": "b1.jpg", "reason": "light"}]
    out = run_tool("cull_write", {"folder": str(shoot)})
    assert out["written"] == 14 and not out["errors"]
    assert read_sidecar(shoot / "b1.xmp")["rating"] == 5
    assert read_sidecar(shoot / "h0.xmp")["keywords"] == ["lumora:bracket-g2"]
    jobs = run_tool("cull_plan", {"folder": str(shoot)})["jobs"]
    assert [(j["tool"], len(j["args"].get("files", [1]))) for j in jobs] == [
        ("prepare_edit", 1), ("prepare_hdr", 3), ("prepare_panorama", 3), ("prepare_focus", 3),
        ("prepare_edit", 1)]
    # a job's arguments are accepted by the tool it names
    from lumora.agent.tools import REGISTRY

    for j in jobs:
        REGISTRY[j["tool"]].validate(j["args"])


def test_existing_ratings_become_locked_choices_and_a_habit(tmp_path):
    from lumora.cull.taste import history_notes
    from lumora.cull.xmp import write_rating

    for g in range(3):
        s = detail_scene(300, 400, seed=g)
        for i, sig in enumerate((0, 1.5, 2.0)):
            p = write(tmp_path / f"g{g}_{i}.jpg", blur(s, sig) if sig else s, 100 * g + i)
            write_rating(p, 4 if i == 0 else 1)
    out = run_tool("cull_scan", {"folder": str(tmp_path), "use_ratings": True})
    assert out["ratings_used"] == 9 and out["kept"] == 3
    assert history_notes(Catalog(tmp_path))[0] == "kept the sharpest frame in 3 of 3 groups"


def test_state_can_live_outside_the_photo_folder(shoot, tmp_path, monkeypatch):
    monkeypatch.setenv("LUMORA_HOME", str(tmp_path / "home"))
    run_tool("cull_scan", {"folder": str(shoot)})
    assert not (shoot / ".lumora").exists()


@pytest.mark.parametrize("flare", [0.15, 0.3])
def test_eyes_in_flare_are_judged_by_their_own_contrast(flare):
    img, t = portrait_scene(512, 512)

    def seen(x):  # backlight adds a veil and the exposure is raised
        return linear_to_srgb(np.clip(x.mean(2) * 0.9 + flare, 0, 1))

    assert min(M.eyes_open(seen(img), _face(t))) >= M.EYE_OPEN
    assert max(M.eyes_open(seen(close_eyes(img, t)), _face(t))) < M.EYE_OPEN


def test_people_in_a_burst_are_not_a_focus_stack():
    from datetime import datetime, timedelta

    from lumora.ingest.grouping import ShotInfo, grey_thumb, refine, sharp_energy

    y = linear_to_srgb(detail_scene(300, 400).mean(2))
    soft = cv2.GaussianBlur(y, (0, 0), 3)
    frames = []
    for i in range(3):  # another third is sharp in each frame
        f = soft.copy()
        f[:, 133 * i:133 * (i + 1)] = y[:, 133 * i:133 * (i + 1)]
        frames.append(f)
    t0 = datetime(2026, 1, 1)

    def kind(faces):
        shots = [ShotInfo(f"{i}.jpg", t0 + timedelta(seconds=i), faces=faces) for i in range(3)]
        return [g.kind for g in refine(shots, [grey_thumb(f) for f in frames],
                                       [sharp_energy(f) for f in frames])]

    assert kind(0) == ["focus_stack"] and kind(1) == ["burst"]
