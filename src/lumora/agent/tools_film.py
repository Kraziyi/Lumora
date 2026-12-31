"""Measuring film: grain from scans, and the check of a measurement file (docs/film-data.md)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import _from_request
from lumora.filmdata.schema import FilmInfo, OnOff, Slug

_FRAME_MM = {"135": 36.0}


class FilmMeasurementInput(BaseModel):
    path: str = Field(..., description="A lumora.film_measurement/1 JSON file")


@tool("check_film_measurement", "Grade film data. Checks a measurement before it is "
      "sent in (film-data/README.md): is it valid, and how far can each number be trusted, "
      "with the reasons. Also checks a film template (film-data/profiles).",
      FilmMeasurementInput, category="meta")
def check_film_measurement(inp: FilmMeasurementInput) -> dict[str, Any]:
    from lumora.filmdata import check_measurement

    return check_measurement(Path(inp.path).read_text(encoding="utf-8"))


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
                        "water, skin or cloth.", "film_areas",
                        "areas whose slow variation fits grain; low confidence"))
def prepare_film_grain(inp: PrepareFilmGrainInput) -> dict[str, Any]:
    from dataclasses import asdict

    from lumora.ai import external
    from lumora.ai.film_areas import FILM_AREAS_TASK, Sheets, build_film_areas_request
    from lumora.ai.frames import requests_root
    from lumora.filmdata import grain
    from lumora.filmdata.check import CLIPPED, FLAT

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
    req = build_film_areas_request(areas, um, sheets.images())
    d = external.prepare(FILM_AREAS_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files],
        "repeats": [str(Path(f).resolve()) for f in inp.repeats] if inp.repeats else None,
        "um_per_px": um, "route": inp.route, "zero": list(inp.zero),
        "areas": [asdict(a) for a in areas]})
    return {"usable": True, "um_per_px": um,
            **external.describe(d, include_spec=inp.include_spec)}


class ScanFacts(BaseModel):
    """What the person knows about the scan; the tool reads the rest from the files."""

    device: str = Field(max_length=80, description="Maker and model, or 'unknown'")
    kind: Literal["lab", "film-scanner", "flatbed", "camera", "cinema", "unknown"]
    software: str | None = Field(None, max_length=80)
    encoding: Literal["linear", "srgb", "display-p3", "adobe-rgb", "prophoto", "unknown"] = \
        "unknown"
    density_zero: Literal["open-gate", "film-base", "unknown"] | None = Field(
        None, description="density route: what `zero` was read from")
    lossy_before: bool = Field(False, description="Was a JPEG or came through a chat app or "
                               "website before it became this file")
    resized: bool
    sharpening: OnOff
    noise_reduction: OnOff
    auto_correction: OnOff
    edited: OnOff = Field("unknown", description="Colour or tone changed by hand afterwards")
    dust_removal: OnOff = "unknown"


class SubmitFilmGrainInput(BaseModel):
    request: str = Field(..., description="Request folder from prepare_film_grain")
    plan: dict[str, Any] | None = Field(None, description="{keep: [area ids], reason}; left "
                                        "out: the rule decides")
    film: FilmInfo
    scan: ScanFacts
    contributor: Slug = Field(description="Public handle the person chose")
    roll: Slug = Field(description="The person's own name for this roll")
    rights_confirmed: bool = Field(description="The person said they may use these scans and "
                                   "publish the numbers under CC0-1.0. Ask, never assume")
    ai_model: str | None = Field(None, max_length=80)
    source_url: str | None = Field(None, description="Only for a public data set")
    attribution: str | None = Field(None, max_length=400)
    output_path: str = Field(..., description="The .json file to write; not overwritten")


@tool("submit_film_grain", "Film grain. Measures a roll in the chosen areas and writes "
      "the file to send in (lumora.film_measurement/1), with its check. Numbers only: no picture, "
      "file name or place goes into it.", SubmitFilmGrainInput, category="meta",
      decision=Decision("Which areas are really smooth.", "film_areas", "rule plan"))
def submit_film_grain(inp: SubmitFilmGrainInput) -> dict[str, Any]:
    import hashlib

    import lumora
    from lumora.ai.task import TaskError
    from lumora.filmdata import check_measurement, grain
    from lumora.filmdata.schema import MEASUREMENT, FilmMeasurement

    out = Path(inp.output_path)
    if out.suffix.lower() != ".json":
        raise ValueError("output_path must end in .json")
    if out.exists():
        raise ValueError(f"{out.name} exists; choose another name")
    if not inp.rights_confirmed:
        return {"rejected": True, "reason": "ask the person first: may these scans be measured "
                                            "and the numbers published under CC0-1.0?"}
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
    facts = inp.scan.model_dump(exclude={"lossy_before"})
    kind = "jpeg" if "jpeg" in kinds else kinds[0]
    doc = {
        "format": MEASUREMENT, "film": inp.film.model_dump(),
        "scan": {**facts, "route": route, "bits": min(bits), "um_per_px": um,
                 "encoding": "linear" if route == "density" else facts["encoding"],
                 "density_zero": (facts["density_zero"] or "unknown")
                 if route == "density" else None,
                 "file": "other-lossy" if inp.scan.lossy_before and kind != "jpeg" else kind,
                 "repeat_scans": 2 if ctx["repeats"] else 1},
        "sources": [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths],
        "measurements": {"grain": {"levels": levels}},
        "provenance": {
            "contributor": inp.contributor, "roll": inp.roll,
            "tool": f"lumora {lumora.__version__} submit_film_grain/1",
            "ai_model": inp.ai_model if inp.plan is not None else None,
            "source": "dataset" if inp.source_url else "own", "source_url": inp.source_url,
            "attribution": inp.attribution, "data_licence": "CC0-1.0",
            "rights_confirmed": True, "measured_on": date.today().isoformat()}}
    try:
        text = FilmMeasurement.model_validate(doc).model_dump_json(indent=1) + "\n"
    except ValidationError as e:
        rows = e.errors(include_input=False, include_url=False)
        return {"rejected": True, "reason": "; ".join(
            f"{'.'.join(map(str, r['loc']))}: {r['msg']}" for r in rows[:5])}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return {"output_path": str(out), "decided_by": by or inp.ai_model or "external-agent",
            "levels": [{"mean": lv["mean"], "frames": len({r["frame"] for r in lv["regions"]}),
                        "frames_agree": lv["frames_agree"]} for lv in levels],
            "warnings": warnings, **{k: v for k, v in check_measurement(text).items()
                                     if k in ("ok", "stock", "grades")}}
