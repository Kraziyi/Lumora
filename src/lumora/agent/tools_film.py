"""Measuring film: grain from scans, and the check of a measurement file (docs/film-data.md)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import _from_request
from lumora.filmdata.schema import About, CaptureInfo, FilmInfo, OnOff, Slug, VersionName

_FRAME_MM = {"135": 36.0}


class FilmVersionInput(BaseModel):
    path: str = Field(..., description="A lumora.film_version/1 JSON file")


@tool("check_film_version", "Grade film data. Checks a version of a film before it is sent in "
      "(film-data/README.md): is it valid, may it be published, how far can each reading be "
      "trusted, with the reasons, where does it belong (`place`), is the scan in the library.",
      FilmVersionInput, category="meta")
def check_film_version(inp: FilmVersionInput) -> dict[str, Any]:
    """Check a version of a film before it is sent in ([film-data](../film-data/README.md)):
    valid, publishable, grade per reading with reasons, the most confidence it may claim, where
    the file belongs, same scans already in the library."""
    from lumora.filmdata import check_version
    from lumora.filmdata.library import fits, free_place, read, same_scans

    path = Path(inp.path)
    got = check_version(path.read_text(encoding="utf-8"))
    if got["ok"]:
        v = read(path)
        if fits(path, v):
            got["place"] = f"{path.parent.name}/{path.name}"
        else:
            got["place"] = free_place(v)
            got["warnings"].append(f"to send it in, name it versions/{got['place']}")
        if same := same_scans(v, path):
            got["warnings"].append(f"the same scans are already in {', '.join(same)}: correct "
                                   "that version with `replaces` instead of adding another")
    return got


class PrepareFilmGrainInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str] = Field(..., min_length=1, max_length=36,
                             description="Scans of one roll, one per frame, same settings")
    repeats: list[str] | None = Field(None, description="A second scan of every frame, in the "
                                      "order of files, film not moved: removes scanner noise")
    um_per_px: float | None = Field(None, gt=0, le=200, description="Size of a pixel on the "
                                    "film; default: the long side is one 35 mm frame (36 mm)")
    route: Literal["positive", "density"] = Field(
        "positive", description="positive: finished pictures. density: linear scans")
    zero: tuple[float, float, float] = Field(
        (1.0, 1.0, 1.0), description="density: stored value 0..1 of the light without film "
                                     "(or of the clear film base)")


@tool("prepare_film_grain", "Start measuring film grain: finds the smoothest areas in the "
      "scans of one roll and shows them for the AI to judge which hold nothing but grain. "
      "Then call submit_film_grain. `usable: false` means the scans hold no grain "
      "(compressed or clipped): stop there.", PrepareFilmGrainInput, category="meta",
      decision=Decision("Which areas are really smooth (sky, wall) and which are cloud, "
                        "water, skin or cloth.", "film_grain",
                        "areas whose slow variation fits grain; low confidence"))
def prepare_film_grain(inp: PrepareFilmGrainInput) -> dict[str, Any]:
    """Start measuring film grain: the smoothest areas in the scans of one roll, numbered,
    with their contrast raised; `usable: false` when compression, clipping or scene detail leaves
    no grain."""
    from dataclasses import asdict

    from lumora.ai import external
    from lumora.ai.film_areas import FILM_AREAS_TASK, Sheets, build_film_areas_request
    from lumora.ai.request import requests_root
    from lumora.filmdata import grain
    from lumora.filmdata.check import CLIPPED, FLAT
    from lumora.filmdata.library import names_in_use

    if inp.repeats is not None and len(inp.repeats) != len(inp.files):
        raise ValueError("repeats needs one second scan for every file, in the same order")
    if len({str(Path(f).resolve()) for f in [*inp.files, *(inp.repeats or [])]}) != \
            len(inp.files) + len(inp.repeats or []):
        raise ValueError("the same file is given twice")
    sheets, areas, um = Sheets(len(inp.files)), [], inp.um_per_px
    for i, f in enumerate(inp.files):
        scan = grain.read_scan(f)
        side = max(scan.values.shape[:2])
        this = inp.um_per_px or _FRAME_MM["135"] * 1000 / side
        if um is not None and abs(this / um - 1) > 0.02:
            raise ValueError(f"{Path(f).name} has another size than the scans before it; "
                             "measure them apart, or give um_per_px")
        um = um or round(this, 4)
        room = max(1, min(grain.PER_FRAME, (grain.MAX_CANDIDATES - len(areas))
                          // (len(inp.files) - i) or 1))
        found = grain.find_areas(scan, i, um)[:room]
        sheets.add(scan.values, inp.route == "density",
                   [(len(areas) + k, a) for k, a in enumerate(found)])
        areas += found
    good = [a for a in areas if a.flat_blocks <= FLAT and a.clipped <= CLIPPED
            and a.texture <= grain.TEXTURE_MAX]
    if not good:
        flat = sum(a.flat_blocks > FLAT for a in areas)
        busy = sum(a.texture > grain.TEXTURE_MAX for a in areas)
        why = (f"of the {len(areas)} smoothest areas, {flat} were wiped flat by compression or "
               f"noise reduction and {busy} hold detail of the scene instead of grain")
        return {"usable": False, "why": f"No area shows grain: {why}. Try frames with clear sky "
                "or a plain wall, and the original files from the scanner"}
    req = build_film_areas_request(areas, um, sheets.images(), names_in_use())
    d = external.prepare(FILM_AREAS_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files],
        "repeats": [str(Path(f).resolve()) for f in inp.repeats] if inp.repeats else None,
        "um_per_px": um, "route": inp.route, "zero": list(inp.zero),
        "areas": [asdict(a) for a in areas]})
    return {"usable": True, "um_per_px": um,
            **external.describe(d, include_spec=inp.include_spec)}


class ScanFacts(BaseModel):
    """What the person knows about the scan; the tool reads the rest from the files."""

    device: str = Field("unknown", max_length=80, description="Maker and model, if known")
    kind: Literal["lab", "film-scanner", "flatbed", "camera", "cinema", "unknown"] = "unknown"
    software: str | None = Field(None, max_length=80)
    encoding: Literal["linear", "srgb", "display-p3", "adobe-rgb", "prophoto", "unknown"] = \
        "unknown"
    density_zero: Literal["open-gate", "film-base", "unknown"] | None = Field(
        None, description="density route: what `zero` was read from")
    lossy_before: bool = Field(False, description="Was a JPEG or came through a chat app or "
                               "website before it became this file")
    resized: bool = Field(False, description="Scaled after the scan")
    sharpening: OnOff = "unknown"
    noise_reduction: OnOff = "unknown"
    auto_correction: OnOff = "unknown"
    edited: OnOff = Field("unknown", description="Colour or tone changed by hand afterwards")
    dust_removal: OnOff = "unknown"


def _about(levels: list[dict[str, Any]]) -> About:
    """What the rule can say without seeing: how strong the grain is."""
    from lumora.filmdata.fit import AREA

    spread = [sum(a * np.mean(b["power"]) for a, b in zip(AREA, lv["bands"], strict=True) if b)
              for lv in levels]
    std = float(np.sqrt(np.pi * np.median(spread))) * 255  # display levels in a full-size scan
    grain = "fine" if std < 2 else "medium" if std < 4 else "strong"
    return About(summary=f"{grain} grain; described by a rule, nobody has looked at the photos",
                 grain=grain)


def _name(given: VersionName | None, scan: ScanFacts) -> dict[str, Any]:
    """Scene and light as the AI calls them, and the scanner's first word when it is known."""
    name = given.model_dump() if given else {"scene": "undescribed", "light": "unknown-light"}
    if not name.get("scanner") and scan.device != "unknown":
        name["scanner"] = next(iter(re.findall(r"[a-z0-9]+", scan.device.lower())), None)
    return name


class NamedFilm(FilmInfo):
    id: str | None = Field(max_length=80, description="The film as the person or the film's "  # type: ignore[assignment]
                              "edge says it (RVP 50, Gold 200); the tool finds its id. null = "
                              "not known. Never guessed from the pictures")


class SubmitVersionInput(BaseModel):
    """What both kinds of measurement need to become a version."""

    request: str = Field(..., description="Request folder from the prepare tool")
    plan: dict[str, Any] | None = Field(None, description="Answer to the AI task of the request; "
                                        "left out: the rule decides")
    film: NamedFilm | None = Field(None, description="Needed unless add_to is given")
    capture: CaptureInfo = Field(CaptureInfo(), description="How the roll was shot, if known")
    scan: ScanFacts = Field(ScanFacts(), description="How it was scanned, if known")
    contributor: Slug | None = Field(None, description="Public handle, only if the person wants "
                                     "credit in the file")
    rights_confirmed: bool = Field(False, description="The person said they may use these scans "
                                   "and agrees to publish the numbers under CC0-1.0. Ask, never "
                                   "assume. false: the version stays in their own library")
    add_to: str | None = Field(None, description="Id of a version in the person's own library, "
                               "not published, made from the same roll and kind of files: the "
                               "new readings go into it. Film, scan and name stay as they are")
    replaces: str | None = Field(None, description="Id of the version this one corrects")
    ai_model: str | None = Field(None, max_length=80, description="The model that answered")
    source_url: str | None = Field(None, description="Only for a public data set")
    attribution: str | None = Field(None, max_length=400,
                                    description="The credit that data set asks for")
    output_path: str | None = Field(None, description="The .json file to write, not "
                                    "overwritten; default: the person's own library, "
                                    "named <scene>-<light>[-<scanner>]")


def _target(inp: SubmitVersionInput) -> tuple[Path | None, str | None]:
    """Where to write, and the film's id. Refuses before anything is measured."""
    from lumora.filmdata.names import film_id

    if inp.add_to:
        if inp.output_path or inp.replaces:
            raise ValueError("add_to goes without output_path and replaces")
        return None, None
    if inp.film is None:
        raise ValueError("film is needed: ask the person which film it is (id null = not known)")
    out = Path(inp.output_path) if inp.output_path else None
    if out and out.suffix.lower() != ".json":
        raise ValueError("output_path must end in .json")
    if out and out.exists():
        raise ValueError(f"{out.name} exists; choose another name")
    return out, film_id(inp.film.id) if inp.film.id else None


def _store(inp: SubmitVersionInput, plan: Any, by: str | None, part: str, reading: dict[str, Any],
           scan: dict[str, Any], paths: list[str], about: About, target: tuple[Path | None, Any],
           warnings: list[str]) -> dict[str, Any]:
    """Make a version of a reading, or add it to one, and check it."""
    import hashlib

    import lumora
    from lumora.filmdata import check_version
    from lumora.filmdata.check import confidence_ceiling, derive_grades
    from lumora.filmdata.library import add_part, free_place, own_folder, own_path, same_scans
    from lumora.filmdata.schema import VERSION, FilmVersion

    out, film = target
    kind = scan["file"]
    doc = {
        "format": VERSION, "name": _name(plan.name, inp.scan),
        "film": inp.film.model_dump() | {"id": film} if inp.film else None,
        "capture": inp.capture.model_dump(),
        "scan": {**inp.scan.model_dump(exclude={"lossy_before"}), "density_zero": None, **scan,
                 "file": "other-lossy" if inp.scan.lossy_before and kind != "jpeg" else kind},
        "sources": [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths],
        "measurements": {part: reading},
        "about": (plan.about or about).model_dump(),
        "confidence": {part: {"value": 0, "why": (plan.reason or "no reason given")[:400]}},
        "replaces": inp.replaces,
        "provenance": {
            "contributor": inp.contributor,
            "tool": f"lumora {lumora.__version__} submit_film_{part}/1",
            "ai_model": inp.ai_model if inp.plan is not None else None,
            "source": "dataset" if inp.source_url else "own", "source_url": inp.source_url,
            "attribution": inp.attribution,
            "data_licence": "CC0-1.0" if inp.rights_confirmed else None,
            "rights_confirmed": inp.rights_confirmed, "measured_on": date.today().isoformat()}}
    try:
        if inp.add_to:
            out = own_path(inp.add_to)
            doc = add_part(out, part, doc, describe=plan.about is not None)
        version = FilmVersion.model_validate(doc)
        top = confidence_ceiling(version, part, derive_grades(version)[part])
        sure = top / 2 if plan.confidence is None else min(plan.confidence, top)
        doc["confidence"][part]["value"] = round(sure, 2)
        version = FilmVersion.model_validate(doc)
    except ValidationError as e:
        rows = e.errors(include_input=False, include_url=False)
        return {"rejected": True, "reason": "; ".join(
            f"{'.'.join(map(str, r['loc']))}: {r['msg']}" for r in rows[:5])}
    if out is None:
        if same := same_scans(version):
            return {"rejected": True, "reason": f"these scans are already in {', '.join(same)}; "
                                                "to add to that version name it in `add_to`, to "
                                                "correct it name it in `replaces`"}
        out = own_folder() / free_place(version)
    text = version.model_dump_json(indent=1) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return {"output_path": str(out), "id": f"{out.parent.name}/{out.stem}",
            "decided_by": by or inp.ai_model or "external-agent",
            "warnings": warnings, **{k: v for k, v in check_version(text).items()
                                     if k in ("ok", "film", "place", "grades", "publishable")}}


@tool("submit_film_grain", "Film grain. Measures a roll in the chosen areas and writes "
      "it as a version of its film (lumora.film_version/1) into the person's own library, where "
      "film.grain_film can use it at once. Numbers and a description only: no picture, file name "
      "or place.", SubmitVersionInput, category="meta",
      decision=Decision("Which areas are really smooth.", "film_grain", "rule plan"))
def submit_film_grain(inp: SubmitVersionInput) -> dict[str, Any]:
    """Measure grain in the chosen areas (power in 9 bands of cycles/mm, correlation of the
    colours, by lightness) and write it with a description as a version into the person's own film
    library, named scene-light-scanner, usable at once as `film.grain_film`; publishable only with
    consent."""
    from lumora.ai.task import TaskError
    from lumora.filmdata import grain

    target = _target(inp)
    try:
        plan, by, ctx = _from_request(inp.request, inp.plan)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    if not plan.keep:
        return {"rejected": True, "reason": "no area is left, so there is nothing to measure: "
                                            "try other frames with clear sky or a plain wall"}
    um, route, zero = ctx["um_per_px"], ctx["route"], tuple(ctx["zero"])
    chosen = [grain.Area(**ctx["areas"][i]) for i in sorted(plan.keep)]
    readings, shapes, warnings, bits, kinds = [], {}, [], [], []
    for f in sorted({a.frame for a in chosen}):
        scan = grain.read_scan(ctx["files"][f])
        repeat = grain.read_scan(ctx["repeats"][f]) if ctx["repeats"] else None
        shapes[f] = scan.values.shape[:2]
        bits.append(scan.bits)
        kinds.append(scan.file)
        for a in (a for a in chosen if a.frame == f):
            r = grain.measure_area(scan, a, um, route, zero, repeat)
            readings.append(r)
            if r.note:
                warnings.append(f"frame {f}: {r.note}; scanner noise stays in")
    levels = []
    for group in grain.group_levels(readings, route):
        lv = grain.level_record(group, shapes, um)
        if not any(lv["bands"]):
            warnings.append("a level without any readable band was left out")
            continue
        levels.append(lv)
        if (lv["frames_agree"] or 1) > 2:
            strong = max(group, key=grain._power)
            warnings.append(f"frames disagree {lv['frames_agree']:.1f}x at one level; look at "
                            f"the area in frame {strong.area.frame} again, it is the strongest")
    if not levels:
        return {"rejected": True, "reason": "none of the areas gave a reading"}
    paths = [*ctx["files"], *(ctx["repeats"] or [])]
    density = route == "density"
    scan_facts = {"route": route, "bits": min(bits), "um_per_px": um,
                  "encoding": "linear" if density else inp.scan.encoding,
                  "density_zero": (inp.scan.density_zero or "unknown") if density else None,
                  "file": "jpeg" if "jpeg" in kinds else kinds[0],
                  "repeat_scans": 2 if ctx["repeats"] else 1}
    got = _store(inp, plan, by, "grain", {"levels": levels}, scan_facts, paths, _about(levels),
                 target, warnings)
    if "id" in got:
        got["levels"] = [{"mean": lv["mean"], "frames": len({r["frame"] for r in lv["regions"]}),
                          "frames_agree": lv["frames_agree"]} for lv in levels]
    return got


class PrepareFilmLookInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str] = Field(..., min_length=1, max_length=36, description="Finished photos of "
                             "one roll, as the lab or the scanner gave them; the whole roll is "
                             "better than the best pictures, small JPEGs are fine")
    um_per_px: float | None = Field(None, gt=0, le=200, description="Size of a pixel on the "
                                    "film; default: the long side is one 35 mm frame (36 mm)")


@tool("prepare_film_look", "Start measuring a film's colour: shows the photos of one roll, for "
      "the AI to say what light they were taken in and to mark things whose colour in life is "
      "known (concrete, cloud, blue sky). Then call submit_film_look.", PrepareFilmLookInput,
      category="meta",
      decision=Decision("What is grey in life, what is sky or leaves, and in which light.",
                        "film_look", "names nothing; only lightness is read"))
def prepare_film_look(inp: PrepareFilmLookInput) -> dict[str, Any]:
    """Start measuring a film's tone and colour: the finished photos of one roll, small, for the
    AI to say the light and mark things whose colour in life is known."""
    from lumora.ai import external
    from lumora.ai.film_look import FILM_LOOK_TASK, SIDE, FilmLookRequest
    from lumora.ai.request import requests_root
    from lumora.core.frames import thumbnail_jpeg
    from lumora.filmdata.library import names_in_use
    from lumora.filmdata.look import read_photo

    if len({Path(f).resolve() for f in inp.files}) != len(inp.files):
        raise ValueError("the same photo is given twice")
    images = [thumbnail_jpeg(read_photo(f), SIDE) for f in inp.files]
    req = FilmLookRequest(photos=len(images), names_in_use=names_in_use(), images=images)
    d = external.prepare(FILM_LOOK_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "um_per_px": inp.um_per_px})
    return external.describe(d, include_spec=inp.include_spec)


@tool("submit_film_look", "Film colour. Measures tone and colour in the marked places and writes "
      "them as a version of the film into the person's own library (or into a version made "
      "from the same roll, `add_to`), where film.look_film can use it at once. Numbers and a "
      "description only: no picture, file name or place.", SubmitVersionInput, category="meta",
      decision=Decision("What the photos show.", "film_look", "rule plan"))
def submit_film_look(inp: SubmitVersionInput) -> dict[str, Any]:
    """Read lightness, cast of greys and colour of things (CIELAB) and write them as a version,
    or add them to one from the same roll (`add_to`); usable at once as `film.look_film`; answers
    which greys and colours it could read and whose curve the contrast starts from."""
    from lumora.ai.task import TaskError
    from lumora.filmdata import grain
    from lumora.filmdata.colour import look_numbers
    from lumora.filmdata.look import photo_reading, read_photo, thing_reading
    from lumora.filmdata.schema import Look

    target = _target(inp)
    try:
        plan, by, ctx = _from_request(inp.request, inp.plan)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    photos, warnings, scans = [], [], []
    for seen in sorted(plan.photos, key=lambda p: p.photo):
        path = ctx["files"][seen.photo]
        scan = grain.read_scan(path)
        scans.append((scan.bits, scan.file, max(scan.values.shape[:2])))
        img, things = read_photo(path), []
        for t in seen.things:
            lab = thing_reading(img, list(t.box))
            if isinstance(lab, str):
                warnings.append(f"photo {seen.photo}, {t.kind}: {lab}; left out")
            else:
                things.append({"kind": t.kind, "lab": lab, "box": [round(v, 3) for v in t.box]})
        photos.append({"frame": seen.photo, "medium": "film", "light": seen.light,
                       **photo_reading(img), "things": things})
    if all(p["chroma"] < 4 for p in photos):
        warnings.append("the photos are black and white: only their tone says something")
    kinds = [k for _, k, _ in scans]
    scan_facts = {"route": "positive", "bits": min(b for b, _, _ in scans),
                  "file": "jpeg" if "jpeg" in kinds else kinds[0], "repeat_scans": 1,
                  "um_per_px": round(ctx["um_per_px"] or 36000 / max(s for _, _, s in scans), 4)}
    about = About(summary="Described by a rule, nobody has looked at the photos")
    got = _store(inp, plan, by, "look", {"photos": photos}, scan_facts, ctx["files"], about,
                 target, warnings)
    if "id" in got:
        n = look_numbers(Look.model_validate({"photos": photos}), got["id"].split("/")[0])
        got["reads"] = {"greys": n["greys"], "colours": [t["kind"] for t in n["things"]],
                        "contrast_from": n["curve"]}
        if not n["greys"]:
            warnings.append("no grey thing was read, so the cast rests on the darkest parts")
        if not n["curve"]:
            warnings.append("there is no maker's curve for this film, so contrast rests on these "
                            "photos and their scenes alone")
    return got
