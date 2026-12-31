"""Is a version file valid, and how far can each number be trusted?

The sender states facts (how it was scanned, how the film's name is known); the grade is
worked out here. Nobody grades their own work, and a rule can change without new files.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from lumora.filmdata.names import find_film, similar
from lumora.filmdata.schema import (
    FilmVersion,
    Grade,
    GrainLevel,
    stocks,
)

ORDER: tuple[Grade, ...] = ("unusable", "hint", "usable", "reference")
MAX_BYTES = 2_000_000
LOSSY = {"jpeg", "other-lossy"}
CLIPPED = 0.02  # share of clipped pixels above which a grain level says nothing
FLAT = 0.05  # share of lifeless 8x8 blocks: compression or noise reduction ate the grain
FEW_PHOTOS = 10  # fewer say more about the photos than the film
AGREE = 2.0  # frames of one roll may differ this much in grain power


class _Grade:
    """Starts at the top; every weakness lowers it and says why."""

    def __init__(self) -> None:
        self.level = len(ORDER) - 1
        self.why: list[str] = []

    def cap(self, grade: Grade, when: bool, why: str) -> None:
        if when:
            self.level = min(self.level, ORDER.index(grade))
            self.why.append(f"{grade} at most: {why}")

    def result(self) -> dict[str, Any]:
        return {"grade": ORDER[self.level], "why": self.why}


def looks_sharpened(level: GrainLevel) -> bool:
    """Grain power of film falls towards fine detail; a rise at 13-28 cycles/mm over
    6-13 is what scanner sharpening leaves."""
    coarse = [sum(b.power) for b in level.bands[2:4] if b]
    fine = [sum(b.power) for b in level.bands[4:6] if b]
    return bool(coarse and fine) and max(fine) > 1.05 * max(coarse)


def _common(g: _Grade, m: FilmVersion) -> None:
    f = m.film
    g.cap("usable", f.expired_years is None or f.push_pull is None,
          "age or development is not known")
    g.cap("usable", bool(f.expired_years), "the film was out of date")
    g.cap("usable", f.process == "unknown", "the development process is not known")


def _grain(m: FilmVersion) -> dict[str, Any]:
    g, s, levels = _Grade(), m.scan, m.measurements.grain.levels
    _common(g, m)
    good = [lv for lv in levels if lv.clipped <= CLIPPED and lv.flat_blocks <= FLAT]
    g.cap("unusable", not good, "every area is clipped or wiped flat by compression")
    if len(good) < len(levels):
        g.why.append(f"{len(levels) - len(good)} level(s) left out: clipped or wiped flat")
    g.cap("hint", s.file in LOSSY, "lossy file")
    g.cap("hint", s.resized, "resized after the scan")
    g.cap("hint", s.noise_reduction == "on", "noise reduction was on")
    g.cap("hint", s.sharpening == "on", "sharpening was on")
    g.cap("hint", any(map(looks_sharpened, good)), "the spectrum looks sharpened")
    g.cap("hint", s.um_per_px > 12, "pixels larger than 12 um do not show the grain's size")
    g.cap("usable", "unknown" in (s.sharpening, s.noise_reduction),
          "sharpening or noise reduction is not known")
    g.cap("usable", s.route == "positive", "a finished picture carries the scanner's contrast")
    g.cap("usable", not all(lv.scanner_noise_removed for lv in good),
          "scanner noise is not taken out (scan each frame twice)")
    g.cap("usable", len(good) < 3, "fewer than 3 densities")
    g.cap("usable", any(lv.frames_agree is None for lv in good), "a level has only one frame")
    g.cap("hint", any((lv.frames_agree or 1) > AGREE for lv in good),
          "frames disagree: one of the areas was probably not flat")
    return g.result()


def _look(m: FilmVersion) -> dict[str, Any]:
    """Compression, size and an unknown scanner do not spoil tone and colour."""
    g, s, f = _Grade(), m.scan, m.film
    photos = [p for p in m.measurements.look.photos if p.medium == "film"]
    g.cap("unusable", not photos, "no film photo in the file")
    g.cap("hint", s.edited == "on", "the colour was changed by hand after the scan")
    g.cap("usable", s.edited == "unknown", "later changes by hand are not known")
    g.cap("hint", f.process == "cross" or bool(f.push_pull) or bool(f.expired_years),
          "cross-processed, pushed, pulled or out-of-date film has a look of its own")
    result = g.result()
    result["photos"] = len(photos)
    if 0 < len(photos) < FEW_PHOTOS:
        result["why"].append(f"fewer than {FEW_PHOTOS} photos: their scenes weigh more than the "
                             "film, so confidence stays low")
    return result


def _halation(m: FilmVersion) -> dict[str, Any]:
    g, s = _Grade(), m.scan
    _common(g, m)
    g.cap("usable", m.measurements.halation.source_clipped, "strength unknown, source clipped")
    g.cap("usable", s.route == "positive", "a finished picture carries the scanner's contrast")
    g.cap("hint", s.file in LOSSY or s.sharpening == "on", "lossy or sharpened scan")
    return g.result()


_GRADERS = {"look": _look, "grain": _grain, "halation": _halation}


def derive_grades(m: FilmVersion) -> dict[str, dict[str, Any]]:
    """Grade and reasons for every measurement in the file."""
    return {k: f(m) for k, f in _GRADERS.items() if getattr(m.measurements, k) is not None}


# The most a version may claim for a reading, by its grade
CEILING: dict[str, float] = {"reference": 0.95, "usable": 0.8, "hint": 0.4, "unusable": 0.0}
FEW_CEILING = 0.5


def confidence_ceiling(m: FilmVersion, part: str, grade: dict[str, Any]) -> float:
    top = CEILING[grade["grade"]]
    if part == "look":
        photos = [p for p in m.measurements.look.photos if p.medium == "film"]
        if len(photos) < FEW_PHOTOS or len({p.light for p in photos}) < 2:
            top = min(top, FEW_CEILING)
    return top


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not a number")


def check_version(text: str) -> dict[str, Any]:
    """{ok, errors, warnings, stock, place, grades, publishable} for the text of one version file.

    The file comes from outside: it is only read as data, and its texts are not repeated in
    the result.
    """
    if len(text.encode("utf-8", "replace")) > MAX_BYTES:
        return {"ok": False, "errors": ["file larger than 2 MB"]}
    try:
        data = json.loads(text, parse_constant=_no_constant)
        m = FilmVersion.model_validate(data)
    except ValidationError as e:
        rows = e.errors(include_input=False, include_url=False, include_context=False)
        return {"ok": False, "errors": [
            f"{'.'.join(map(str, r['loc']))[:120] or 'file'}: {r['msg']}" for r in rows[:20]]}
    except (ValueError, RecursionError) as e:
        return {"ok": False, "errors": [f"not valid JSON: {e}"[:200]]}
    from lumora.filmdata.library import place

    known, stock = stocks(), m.film.stock
    warnings, errors = [], []
    if stock is not None and stock not in known:
        if found := find_film(stock):
            errors.append(f"film.stock: this film is in the list as {' or '.join(found)}")
        else:
            near = similar(stock)
            warnings.append("this film is not in stocks.json yet; add it in the same pull request"
                            + (f". Or is it {' or '.join(near)}?" if near else ""))
    elif stock and m.film.process not in (known[stock]["process"], "unknown", "cross"):
        warnings.append(f"this film is normally developed in {known[stock]['process']}")
    grades = derive_grades(m)
    for part, grade in grades.items():
        grade["confidence"] = m.confidence[part].value
        grade["at_most"] = confidence_ceiling(m, part, grade)
        if grade["confidence"] > grade["at_most"]:
            errors.append(f"confidence.{part}: {grade['confidence']:g} is above "
                          f"{grade['at_most']:g}, the most for these readings")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "stock": stock,
            "place": place(m),
            "publishable": m.provenance.rights_confirmed and m.provenance.data_licence is not None,
            "grades": grades}
