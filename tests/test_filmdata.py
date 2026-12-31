"""Film measurement files: format, derived grades, shipped examples and submissions."""

import copy
import json
from pathlib import Path

import pytest

from lumora.filmdata import FilmMeasurement, FilmProfile, check_measurement
from lumora.filmdata.schema import json_schema, stocks

DATA = Path(__file__).parents[1] / "film-data"
FULL = json.loads((DATA / "examples" / "calibration-roll.json").read_text(encoding="utf-8"))
OLD = json.loads((DATA / "examples" / "old-scans.json").read_text(encoding="utf-8"))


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


def test_examples_show_the_best_case_and_the_ordinary_one():
    best = check(FULL)
    assert best["ok"] and not best["warnings"]
    assert {k: g["grade"] for k, g in best["grades"].items()} == {
        "chart": "reference", "grain": "reference", "base": "reference"}
    old = check(OLD)
    assert {k: g["grade"] for k, g in old["grades"].items()} == {"grain": "usable"}


@pytest.mark.parametrize(("path", "value", "part", "grade"), [
    ("film.identity", "guess", "chart", "hint"),
    ("film.identity", "owner", "grain", "usable"),
    ("film.expired_years", 12, "chart", "usable"),
    ("scan.file", "jpeg", "grain", "hint"),
    ("scan.sharpening", "on", "grain", "hint"),
    ("scan.noise_reduction", "unknown", "grain", "usable"),
    ("scan.auto_correction", "on", "chart", "hint"),
    ("measurements.grain.levels.1.frames_agree", 18, "grain", "hint"),
    ("measurements.chart.light", "led", "chart", "usable"),
])
def test_a_weakness_lowers_the_grade_and_says_why(path, value, part, grade):
    got = check(changed(FULL, path, value))["grades"][part]
    assert got["grade"] == grade
    assert got["why"]


def test_one_exposure_of_a_chart_is_not_a_reference():
    doc = copy.deepcopy(FULL)
    c = doc["measurements"]["chart"]
    c["patches"] = [p for p in c["patches"] if p["stops"] == 0]
    assert check(doc)["grades"]["chart"]["grade"] == "usable"


def test_sharpened_grain_is_noticed_even_when_the_file_says_off():
    doc = copy.deepcopy(FULL)
    for band in doc["measurements"]["grain"]["levels"][0]["bands"][4:6]:
        band["power"] = [1e-6] * 3
    got = check(doc)["grades"]["grain"]
    assert got["grade"] == "hint"
    assert any("sharpened" in w for w in got["why"])


def test_a_wiped_flat_scan_has_no_grain_to_give():
    doc = copy.deepcopy(OLD)
    for lv in doc["measurements"]["grain"]["levels"]:
        lv["flat_blocks"] = 0.95
    assert check(doc)["grades"]["grain"]["grade"] == "unusable"


@pytest.mark.parametrize(("path", "value"), [
    ("grade", "reference"),  # nobody grades their own work
    ("film.camera_serial", "123"),
    ("sources.0", "IMG_0001.jpg"),
    ("provenance.data_licence", "all rights reserved"),
    ("provenance.rights_confirmed", False),
    ("scan.um_per_px", 12.0),  # bands above what such pixels resolve
    ("measurements.grain.levels.0.regions.0.frame", 60),
    ("measurements.grain.levels.0.mean.0", float("nan")),
    ("scan.density_zero", None),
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


def test_a_profile_holds_what_a_measurement_gives():
    m = FilmMeasurement.model_validate(FULL).measurements
    known = {"status": "provisional", "grade": "reference", "contributors": 1, "rolls": 1,
             "measurements": ["0" * 64]}
    patches = [p.model_dump(exclude={"region"}) for p in m.chart.patches]
    levels = [{"mean": lv.mean, "bands": [b and b.model_dump() for b in lv.bands]}
              for lv in m.grain.levels]
    FilmProfile.model_validate({
        "format": "lumora.film_profile/1", "stock": "example-slide-100", "built_with": "test",
        "variants": [{"id": "density", "route": "density", "process": "E-6",
                      "chart": known | {"data": patches}, "grain": known | {"data": levels}}]})
