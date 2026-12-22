"""Taste learned from the photographer's finished photos (lumora.ai.habits)."""

import json
import shutil

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.ai import habits
from lumora.ai.session import EditSession


def picture(seed, h=360, w=540):
    """A landscape with enough shapes to be recognised after a crop, sRGB 0..1."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    img = np.ones((h, w, 3), np.float32) * (0.45, 0.55, 0.7) * (0.75 + 0.3 * yy[..., None])
    for _ in range(45):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        col = tuple(float(v) for v in rng.uniform(0.1, 0.85, 3))
        cv2.ellipse(img, c, (int(rng.integers(8, 50)), int(rng.integers(6, 30))),
                    float(rng.integers(0, 180)), 0, 360, col, -1, cv2.LINE_AA)
    return np.clip(img, 0, 1)


def graded(img, ev=0.0, warm=0.0, grey=0.0):
    """`img` as finished in another program: exposure, warmth (stops red over blue), less
    colour."""
    lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    lin = lin * 2.0 ** (ev + np.array([warm / 2, 0, -warm / 2]))
    y = (lin @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    lin = np.clip(y + (lin - y) * (1 - grey), 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (np.clip(img, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 95] if path.suffix == ".jpg" else [])
    return path


@pytest.fixture(autouse=True)
def own_config(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMORA_CONFIG", str(tmp_path / "conf" / "config.toml"))


@pytest.fixture
def shoot(tmp_path):
    """make(n, change) -> (originals, finished): n photos and their finished versions."""
    def make(n=6, change=lambda i, img: graded(img, ev=-0.5), name="{}.jpg"):
        a, b = tmp_path / "raw", tmp_path / "done"
        for i in range(n):
            img = picture(i)
            save(img, a / f"IMG_{i}.png")
            save(change(i, img), b / name.format(f"IMG_{i}"))
        return a, b
    return make


def by_name(kind="landscape"):
    return {h.name: h for h in habits.load(kind)}


def test_a_steady_habit_is_found_with_its_size(shoot):
    a, b = shoot(change=lambda i, img: graded(img, ev=-0.5 + 0.05 * (i % 3), warm=0.3))
    res = habits.learn(a, b)
    got = by_name()
    assert res["learned_from"] == 6 and not res["skipped"]
    assert got["light"].value == pytest.approx(-0.45, abs=0.06)
    assert got["light"].low <= got["light"].value <= got["light"].high
    assert got["warmth"].value == pytest.approx(0.3, abs=0.08)
    text = habits.describe(habits.load("landscape"))
    assert "0.4" in text and "darker" in text and "warmer" in text and "6" in text


def test_less_colour_is_not_mistaken_for_darkness(shoot):
    a, b = shoot(change=lambda i, img: graded(img, grey=0.4))
    habits.learn(a, b)
    got = by_name()
    assert "light" not in got and got["colour"].value < -15
    a, b = shoot(change=lambda i, img: graded(img, ev=-0.6))
    habits.learn(a, b)
    assert "colour" not in by_name()  # darker is not greyer


def blue_hour(seed):
    """All blue: nothing neutral to tell a cast from."""
    img = picture(seed)
    return 0.12 + 0.6 * (img @ np.float32([0.3, 0.6, 0.1]))[..., None] * np.float32(
        [0.45, 0.7, 1.0]) + 0.05 * img


def test_darkness_contrast_and_colour_are_not_taken_for_a_cast():
    """A darker, more contrasty blue picture gets deeper blue on its own: told "cooler", an
    editor would turn the temperature down on top of that."""
    for img in (blue_hour(1), blue_hour(2), picture(3)):
        deep = np.clip(0.3 + 1.25 * (graded(img, ev=-1.0) - 0.3), 0, 1)  # on every channel
        for after in (deep, graded(img, ev=-1.5), graded(img, grey=-0.3)):
            d = habits.difference(img, after)
            assert abs(d["warmth"]) < 0.08 and abs(d["tint"]) < 0.08, d


def test_a_real_cast_has_a_direction():
    def shifted(img, stops):
        lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
        lin = np.clip(lin * 2.0 ** np.float32(stops), 0, 1)
        return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)

    for img in (picture(1), picture(4)):
        magenta = habits.difference(img, shifted(img, [0.1, -0.2, 0.1]))
        assert magenta["tint"] == pytest.approx(0.3, abs=0.1) and abs(magenta["warmth"]) < 0.08
        warm = habits.difference(img, shifted(img, [0.15, 0, -0.15]))
        assert warm["warmth"] == pytest.approx(0.3, abs=0.1) and abs(warm["tint"]) < 0.08
    teal = habits.difference(blue_hour(1), shifted(blue_hour(1), [-0.15, 0.3, -0.15]))
    assert teal["tint"] < -0.1 and teal["warmth"] > -0.08  # not "cooler"


def peak(seed):
    """Pale snow and a pale sky above dark woods."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, 360, dtype=np.float32)[:, None, None]
    img = np.where(yy < 0.4, 0.72 + 0.1 * yy, 0.18 + 0.15 * yy) * np.float32([0.95, 0.97, 1.0])
    img = np.broadcast_to(img, (360, 540, 3)).copy()
    return np.clip(img + cv2.GaussianBlur(rng.normal(0, 1, img.shape), (0, 0), 6) * 0.5, 0, 1)


def test_a_cast_that_is_only_in_the_lights_is_found_there():
    """Pink snow above neutral woods: over the whole frame it nearly averages out."""
    img = peak(1).astype(np.float32)
    light = np.clip((img.mean(2, keepdims=True) - 0.4) / 0.2, 0, 1)
    pink = np.clip(img * (1 + light * np.float32([0.05, -0.09, 0.05])), 0, 1)
    d = habits.difference(img, pink)
    assert d["lights_tint"] - d["darks_tint"] > 0.2 and d["lights_tint"] > 0.1
    assert d["darks_tint"] < -0.05
    text = habits.describe([habits.Habit("lights_tint", d["lights_tint"], 0.1, 0.3, 4)])
    assert "light areas more magenta than the rest" in text


def test_one_cast_for_all_is_not_split():
    for img in (picture(1), picture(4), peak(2), blue_hour(1)):
        deep = np.clip(0.3 + 1.25 * (graded(img, ev=-1.0) - 0.3), 0, 1)
        for after in (graded(img, warm=0.3), graded(img, ev=-1.0), deep,
                      graded(img, grey=-0.3)):
            d = habits.difference(img, after)
            assert all(abs(d[k]) < 0.1 for k in habits.ASPECTS if k.startswith(
                ("lights_", "darks_"))), d


def test_what_varies_or_is_rare_is_no_habit(shoot):
    a, b = shoot(8, change=lambda i, img: graded(img, ev=-0.5 if i % 2 else 0.4))
    assert habits.learn(a, b)["habits"] == [] and habits.load("landscape") == []
    shutil.rmtree(a), shutil.rmtree(b), habits.forget()
    a, b = shoot(3)
    res = habits.learn(a, b)
    assert res["habits"] == [] and "5" in res["message"]  # says how many it takes


def test_cropped_and_straightened_photos_compare_the_same_place(shoot):
    """The bright sky is cut off: compared as a whole, a brighter photo would look darker."""
    def crop(i, img):
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 2.0, 1.0)
        out = cv2.warpAffine(graded(img, ev=0.4).astype(np.float32), m, (w, h))
        return out[120:330, 60:400]

    a, b = shoot(change=crop)
    res = habits.learn(a, b)
    assert res["learned_from"] == 6
    assert by_name()["light"].value == pytest.approx(0.4, abs=0.08)


def test_only_real_pairs_count(shoot, tmp_path):
    a, b = shoot(6, name="{}-Edit.jpg")
    save(picture(0), b / "IMG_00.jpg")  # another photo whose name only starts alike
    save(picture(77), b / "IMG_1-2.jpg")  # shows something else
    save(picture(2), a / "IMG_9.png")
    save(picture(2), b / "IMG_9.jpg")  # exported without an edit
    res = habits.learn(a, b)
    assert res["learned_from"] == 6
    why = {s["file"]: s["reason"] for s in res["skipped"]}
    assert set(why) == {"IMG_00.jpg", "IMG_1-2.jpg", "IMG_9.jpg"}
    assert "original" in why["IMG_00.jpg"] and "lined up" in why["IMG_1-2.jpg"]
    assert "unedited" in why["IMG_9.jpg"]


def test_photos_stay_untouched_and_the_profile_holds_numbers_only(shoot):
    a, b = shoot()
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for d in (a, b) for p in d.iterdir()}
    habits.learn(a, b)
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for d in (a, b) for p in d.iterdir()}
    assert before == after  # nothing written next to them either
    text = habits.profile_path().read_text()
    assert str(a) not in text and str(b) not in text and "IMG_" not in text
    habits.learn(a, b)  # again: the same photos do not count twice
    assert len(json.loads(habits.profile_path().read_text())["photos"]) == 6
    habits.forget()
    assert habits.load("landscape") == [] and not habits.profile_path().exists()


def test_a_calm_picture_and_an_unlike_one():
    """Nearly nothing to hold on to: the same frame is recognised, a stranger is not."""
    yy, xx = np.mgrid[0:300, 0:450].astype(np.float32)
    sea = np.where(yy < 180, 0.8 - yy / 400, 0.2 + yy / 2000)[..., None] * (1.0, 0.8, 0.7)
    dunes = (0.5 + 0.3 * np.sin(xx / 60 + yy / 40))[..., None] * (0.9, 0.8, 0.6)
    assert habits.lay_over(sea, graded(sea, ev=-0.7)) is not None
    assert habits.lay_over(sea, dunes) is None


def test_a_broken_profile_never_stops_an_edit(shoot):
    habits.profile_path().parent.mkdir(parents=True, exist_ok=True)
    habits.profile_path().write_text("{not json")
    assert habits.load("landscape") == []
    a, b = shoot()
    assert habits.learn(a, b)["learned_from"] == 6


# ---- in an edit --------------------------------------------------------------------------

def test_the_natural_finish_sees_the_habits_and_how_far_it_is(shoot, tmp_path):
    a, b = shoot()
    photo = save(picture(50), tmp_path / "new" / "x.jpg")
    before = run_tool("prepare_edit", {"input_path": str(photo)})["message"]
    assert "finished landscape photos" not in before
    habits.learn(a, b)
    msg = run_tool("prepare_edit", {"input_path": str(photo)})["message"]
    assert "finished landscape photos" in msg and "darker" in msg
    crafted = run_tool("prepare_edit", {"input_path": str(photo), "finish": "crafted"})
    assert "finished landscape photos" not in crafted["message"]
    req = run_tool("prepare_edit", {"input_path": str(photo)})
    run_tool("submit_edit", {"request": req["request"],
                             "plan": {"adjustments": {"tone": {"exposure_ev": -0.5}}}})
    now = {h["name"]: h["now"] for h in EditSession.open(photo).habits()}
    assert now["light"] == pytest.approx(-0.5, abs=0.12)


def test_landscape_habits_do_not_darken_portraits(shoot, tmp_path, monkeypatch):
    a, b = shoot()
    habits.learn(a, b, kind="landscape")
    s = EditSession.open(save(picture(50), tmp_path / "new" / "x.jpg"))
    assert s.habits()
    monkeypatch.setattr(EditSession, "faces", lambda self: [object()])
    assert s.habits() == []


def test_the_rule_fallback_follows_a_light_habit(shoot, tmp_path):
    photo = save(picture(50), tmp_path / "new" / "x.jpg")
    a, b = shoot()
    habits.learn(a, b)
    run_tool("auto_edit", {"input_path": str(photo), "provider": "rule"})
    s = EditSession.open(photo)
    assert s.node(None).params.tone.exposure_ev == pytest.approx(-0.5, abs=0.1)


def test_being_as_dark_as_usual_is_no_warning(shoot, tmp_path):
    photo = save(picture(50), tmp_path / "new" / "x.jpg")

    def warned(ev):
        req = run_tool("prepare_edit", {"input_path": str(photo), "from_node": "n0"})
        res = run_tool("submit_edit", {"request": req["request"], "plan": {
            "adjustments": {"tone": {"exposure_ev": ev}}}})
        return any("darker than the camera" in c for c in res["checks"])

    assert warned(-0.6)
    a, b = shoot()
    habits.learn(a, b)
    assert not warned(-0.55)
    assert warned(-1.6)  # far beyond the habit it still asks


def test_the_final_check_knows_the_habits(shoot, tmp_path):
    from lumora.ai.review import build_review_request

    photo = save(picture(50), tmp_path / "new" / "x.jpg")
    a, b = shoot()
    habits.learn(a, b)
    run_tool("auto_edit", {"input_path": str(photo), "provider": "rule"})
    assert "darker" in build_review_request(EditSession.open(photo)).habits


def test_the_tool_learns_and_forgets(shoot):
    a, b = shoot()
    out = run_tool("taste_notes", {"folder": str(a), "learn_from": str(b)})
    assert out["learned"]["learned_from"] == 6 and out["learned"]["habits"]
    assert "darker" in run_tool("taste_notes", {"folder": str(a)})["habits"]
    assert run_tool("taste_notes", {"folder": str(a), "forget_learned": True})["habits"] == ""


# ---- by scene ----------------------------------------------------------------------------

def taken(path, when):
    """Turn a saved PNG into a JPEG with a capture time."""
    from PIL import Image

    im = Image.open(path)
    exif = im.getexif()
    exif.get_ifd(0x8769)[0x9003] = when
    im.convert("RGB").save(path.with_suffix(".jpg"), exif=exif, quality=95)
    path.unlink()


def two_kinds(shoot):
    """Three dark, cool peaks and three bright, warm streets: they cancel out on average."""
    return shoot(change=lambda i, img: graded(img, ev=-1.2, warm=-0.4) if i < 3
                 else graded(img, ev=0.4, warm=0.3))


NAMES = {**{f"IMG_{i}": "Snow peak, blue hour" for i in range(3)},
         **{f"IMG_{i}.png": "cherry street" for i in range(3, 6)}}


def test_frames_of_one_occasion_have_one_vote(shoot):
    a, b = shoot(10, change=lambda i, img: graded(img, ev=0.5 if i < 4 else -0.5))
    for i in range(4):  # a burst; the other six were taken on other days
        taken(a / f"IMG_{i}.png", f"2026:05:01 10:0{i}:00")
    for i in range(4, 10):
        taken(a / f"IMG_{i}.png", f"2026:06:0{i - 3} 10:00:00")
    res = habits.learn(a, b)
    assert res["photos"] == 10 and res["occasions"] == 7
    assert by_name()["light"].value == pytest.approx(-0.5, abs=0.08)
    habits.forget()
    shutil.rmtree(a), shutil.rmtree(b)
    shoot(10)
    for i in range(10):  # all within a few minutes: one occasion is no habit
        taken(a / f"IMG_{i}.png", f"2026:05:01 10:0{i}:00")
    res = habits.learn(a, b)
    assert res["habits"] == [] and "1 occasion" in res["message"]


def test_opposite_kinds_of_scene_are_learned_apart(shoot):
    a, b = two_kinds(shoot)
    res = habits.learn(a, b, scenes=NAMES)
    assert "light" not in by_name()  # no common direction
    peak = {h.name: h.value for h in habits.load("landscape", "snow PEAK, blue hour ")}
    street = {h.name: h.value for h in habits.load("landscape", "cherry street")}
    assert peak["light"] == pytest.approx(-1.2, abs=0.12) and peak["warmth"] < -0.25
    assert street["light"] == pytest.approx(0.4, abs=0.12) and street["warmth"] > 0.2
    assert {s["scene"]: s["photos"] for s in res["scenes"]} == \
        {"Snow peak, blue hour": 3, "cherry street": 3}
    assert habits.load("landscape", "desert") == []


def test_unnamed_photos_are_listed_by_occasion_and_can_be_named_later(shoot):
    a, b = two_kinds(shoot)
    for i in range(6):
        taken(a / f"IMG_{i}.png", f"2026:05:0{1 + i // 3} 10:0{i}:00")
    res = habits.learn(a, b)
    assert res["unnamed"] == [["IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg"],
                              ["IMG_3.jpg", "IMG_4.jpg", "IMG_5.jpg"]]
    one = habits.name_scenes(a, {"IMG_1": "peak"})  # one of a group stands for all of it
    assert one["named"] == 3 and habits.scene_list() == [{"scene": "peak", "photos": 3}]
    out = habits.name_scenes(a, {k.replace("png", "jpg"): v for k, v in NAMES.items()}
                             | {"IMG_77": "desert"})
    assert out["named"] == 6 and out["unknown"] == ["IMG_77"]
    assert habits.load("landscape", "cherry street")
    habits.learn(a, b)  # learning again keeps the names
    assert habits.load("landscape", "cherry street")


def test_the_editor_sees_the_scenes_and_names_the_one_that_fits(shoot, tmp_path):
    a, b = two_kinds(shoot)
    habits.learn(a, b, scenes=NAMES)
    photo = save(picture(50), tmp_path / "new" / "x.jpg")
    req = run_tool("prepare_edit", {"input_path": str(photo)})
    msg = req["message"]
    assert "white balance" in msg.split("Snow peak, blue hour")[1]
    assert "Snow peak, blue hour" in msg and "cherry street" in msg and "scene.genre" in msg
    crafted = run_tool("prepare_edit", {"input_path": str(photo), "finish": "crafted"})
    assert "cherry street" not in crafted["message"]

    def submit(genre):
        req = run_tool("prepare_edit", {"input_path": str(photo), "from_node": "n0"})
        return run_tool("submit_edit", {"request": req["request"], "plan": {
            "scene": {"genre": genre}, "adjustments": {"tone": {"exposure_ev": -1.0}}}})

    # as dark as this kind of scene usually is; for any other kind it still asks
    dark = "darker than the camera"
    assert not any(dark in c for c in submit("snow peak, blue hour")["checks"])
    rows = EditSession.open(photo).habits()
    assert {r["scene"] for r in rows} == {"Snow peak, blue hour"}
    assert rows[0]["now"] == pytest.approx(-1.0, abs=0.2)
    assert any(dark in c for c in submit("cherry street")["checks"])
    assert any(dark in c for c in submit("mountain")["checks"])


def test_the_person_names_the_scene(shoot, tmp_path):
    a, b = two_kinds(shoot)
    habits.learn(a, b, scenes=NAMES)
    photo = save(picture(50), tmp_path / "new" / "x.jpg")
    msg = run_tool("prepare_edit", {"input_path": str(photo),
                                    "genre_hint": "cherry street"})["message"]
    assert "finished cherry street photos" in msg and "Snow peak" not in msg


def test_a_crop_that_cannot_be_matched_says_so(shoot):
    a, b = shoot(1)
    save(np.full((200, 200, 3), 0.02), b / "IMG_0.jpg")
    assert "lined up" in habits.learn(a, b)["skipped"][0]["reason"]


def test_the_tool_names_scenes(shoot):
    a, b = two_kinds(shoot)
    run_tool("taste_notes", {"folder": str(a), "learn_from": str(b), "scenes": NAMES})
    text = run_tool("taste_notes", {"folder": str(a)})["habits"]
    assert "cherry street" in text and "Snow peak" in text
    out = run_tool("taste_notes", {"folder": str(a), "scenes": {"IMG_3": "flowers"}})
    assert out["learned"]["named"] == 1 and "flowers" in out["habits"]
