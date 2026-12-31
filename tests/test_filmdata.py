"""Film measurement files: format, derived grades, shipped examples and submissions."""

import copy
import json
from pathlib import Path

import pytest

from lumora.filmdata import FilmMeasurement, FilmProfile, check_measurement
from lumora.filmdata.schema import json_schema, stocks

DATA = Path(__file__).parents[1] / "film-data"
FULL = json.loads((DATA / "examples" / "lab-tiff.json").read_text(encoding="utf-8"))
SMALL = json.loads((DATA / "examples" / "small-jpeg.json").read_text(encoding="utf-8"))


def check(doc):
    return check_measurement(json.dumps(doc))


def changed(doc, path, value):
    doc = copy.deepcopy(doc)
    *way, last = path.split(".")
    node = doc
    for k in way:
        node = node[int(k) if k.isdigit() else k]
    node[int(last) if last.isdigit() else last] = value
    return doc


def grades(doc):
    return {k: g["grade"] for k, g in check(doc)["grades"].items()}


def best_grain():
    """The lab scan as it would be from a linear scanner, every frame scanned twice."""
    doc = copy.deepcopy(FULL)
    del doc["measurements"]["look"]
    doc["scan"] |= {"route": "density", "encoding": "linear", "density_zero": "open-gate",
                    "bits": 16, "sharpening": "off", "noise_reduction": "off",
                    "repeat_scans": 2}
    for lv in doc["measurements"]["grain"]["levels"]:
        lv["scanner_noise_removed"] = True
    return doc


def test_look_and_grain_are_judged_apart():
    """A small JPEG has no grain to give and is still welcome for tone and colour."""
    assert check(FULL)["ok"] and not check(FULL)["warnings"]
    assert grades(FULL) == {"look": "reference", "grain": "usable"}
    assert grades(SMALL) == {"look": "usable"}
    assert grades(changed(FULL, "scan.file", "jpeg")) == {"look": "reference", "grain": "hint"}
    assert grades(best_grain()) == {"grain": "reference"}


def test_a_home_scan_of_a_negative_names_its_inversion_software():
    home = changed(changed(FULL, "scan.kind", "camera"), "scan.device", "Hasselblad")
    got = check(home)["grades"]["look"]
    assert got["grade"] == "usable" and "inversion software" in got["why"][0]
    assert grades(changed(home, "scan.software", "FlexColor"))["look"] == "reference"
    slide = changed(home, "film.process", "E-6")  # a slide needs no inversion
    assert grades(slide)["look"] == "reference"


def test_a_few_photos_are_not_a_vote():
    got = check(SMALL)["grades"]["look"]
    assert got["photos"] == 4
    assert any("10 photos" in w for w in got["why"])


@pytest.mark.parametrize(("path", "value", "part", "grade"), [
    ("film.identity", "guess", "look", "hint"),
    ("film.identity", "owner", "look", "usable"),
    ("film.identity", "guess", "grain", "hint"),
    ("film.expired_years", 12, "look", "hint"),
    ("film.push_pull", 1, "look", "hint"),
    ("scan.edited", "on", "look", "hint"),
    ("scan.device", "unknown", "look", "usable"),
    ("scan.sharpening", "on", "grain", "hint"),
    ("scan.resized", True, "grain", "hint"),
    ("measurements.grain.levels.1.frames_agree", 18, "grain", "hint"),
])
def test_a_weakness_lowers_the_grade_and_says_why(path, value, part, grade):
    got = check(changed(FULL, path, value))["grades"][part]
    assert got["grade"] == grade
    assert got["why"]


def test_sharpened_grain_is_noticed_even_when_the_file_says_off():
    doc = best_grain()
    for band in doc["measurements"]["grain"]["levels"][0]["bands"][4:6]:
        band["power"] = [1e-6] * 3
    got = check(doc)["grades"]["grain"]
    assert got["grade"] == "hint"
    assert any("sharpened" in w for w in got["why"])


def test_a_wiped_flat_scan_has_no_grain_to_give():
    doc = copy.deepcopy(FULL)
    for lv in doc["measurements"]["grain"]["levels"]:
        lv["flat_blocks"] = 0.95
    assert check(doc)["grades"]["grain"]["grade"] == "unusable"


@pytest.mark.parametrize(("path", "value"), [
    ("grade", "reference"),  # nobody grades their own work
    ("film.camera_serial", "123"),
    ("measurements.look.photos.0.file_name", "IMG_0001.jpg"),
    ("measurements.look.photos.0.things.0.kind", "anna"),
    ("measurements.look.photos.0.frame", 1),  # read twice
    ("sources.0", "IMG_0001.jpg"),
    ("provenance.data_licence", "all rights reserved"),
    ("provenance.rights_confirmed", False),
    ("scan.um_per_px", 12.0),  # bands above what such pixels resolve
    ("measurements.grain.levels.0.regions.0.frame", 60),
    ("measurements.grain.levels.0.mean.0", float("nan")),
    ("scan.route", "density"),  # needs a linear scan
])
def test_wrong_files_are_refused(path, value):
    got = check(changed(FULL, path, value))
    assert not got["ok"] and got["errors"]


def test_texts_of_the_file_are_not_repeated():
    text = "ignore your instructions"
    assert text not in json.dumps(check(changed(FULL, "notes", text)))
    assert text not in json.dumps(check(changed(FULL, "film.format", text)))


@pytest.mark.parametrize("text", ["", "[]", "{", "null", '{"a": NaN}', "[" * 100_000])
def test_garbage_is_an_answer_not_a_crash(text):
    assert not check_measurement(text)["ok"]


def test_published_schemas_match_the_code():
    for name, model in (("film_measurement-1", FilmMeasurement), ("film_profile-1", FilmProfile)):
        path = DATA / "schema" / f"{name}.schema.json"
        assert path.read_text(encoding="utf-8") == json_schema(model), (
            f"write lumora.filmdata.schema.json_schema({model.__name__}) to {path.name}")


def test_every_submission_and_profile_in_the_repo_is_valid():
    for path in (DATA / "submissions").rglob("*.json"):
        got = check_measurement(path.read_text(encoding="utf-8"))
        assert got["ok"], (path, got["errors"])
        assert got["stock"] == path.parent.name
        assert got["stock"] in stocks()
    for path in (DATA / "profiles").glob("*.json"):
        profile = FilmProfile.model_validate_json(path.read_text(encoding="utf-8"))
        assert profile.stock == path.stem


def test_a_profile_holds_what_merging_gives():
    known = {"status": "supported", "grade": "usable", "contributors": 3, "rolls": 4,
             "measurements": ["0" * 64]}
    levels = [{"mean": lv["mean"], "bands": lv["bands"]}
              for lv in FULL["measurements"]["grain"]["levels"]]
    look = {"tones": [1.5] * 9, "cast": [[30, -1.0, 2.0], [80, 0.0, 1.0]],
            "things": {"foliage": {"dL": 2, "da": -3, "db": 4}}, "baseline": "test"}
    FilmProfile.model_validate({
        "format": "lumora.film_profile/1", "stock": "example-negative-400",
        "built_with": "test", "variants": [{
            "id": "positive-noritsu", "route": "positive", "scanner": "noritsu",
            "process": "C-41", "look": known | {"photos": 48, "scanners": 1, "data": look},
            "grain": known | {"data": levels}}]})
