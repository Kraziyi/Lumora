"""File formats of the film data: one measurement (sent in) and one profile (the template
of a film, computed from what the AI judged usable).

A measurement holds readings, never fitted parameters: the model that turns readings into a
film look can then change without asking anyone to scan again. Sizes are on the film (um,
cycles per mm), never in pixels, so scans of different resolution can be compared.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MEASUREMENT = "lumora.film_measurement/1"
PROFILE = "lumora.film_profile/1"

# Edges of the frequency bands (cycles per mm on the film) used for grain
BAND_EDGES = (2.0, 4.0, 6.0, 9.0, 13.0, 19.0, 28.0, 40.0, 57.0, 80.0)
BANDS = len(BAND_EDGES) - 1
# Lightness percentiles that describe the tones of a photo
TONES = (0.5, 2.0, 10.0, 25.0, 50.0, 75.0, 90.0, 98.0, 99.5)
# Distance from the edge of a light source (um on the film) at which halation is read
HALATION_UM = (10.0, 20.0, 40.0, 80.0, 160.0, 320.0)

Num = Annotated[float, Field(allow_inf_nan=False)]
Value = Annotated[float, Field(ge=-1, le=6, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Share = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Corr = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
Rgb = tuple[Value, Value, Value]
Slug = Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=64)]
Text = Annotated[str, Field(max_length=400)]
Short = Annotated[str, Field(max_length=80)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
OnOff = Literal["on", "off", "unknown"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FilmInfo(Strict):
    """What was in the camera and how it was developed."""

    stock: Slug = Field(description="Id from src/lumora/filmdata/stocks.json")
    identity: Literal["edge-print", "box", "lab-note", "owner", "guess"] = Field(
        description="How the film's name is known. A folder name or a look is a guess")
    edge_text: Short | None = Field(None, description="Text on the film edge, as printed")
    format: Literal["135", "120", "110", "4x5", "8x10", "other"]
    process: Literal["C-41", "E-6", "ECN-2", "BW", "cross", "unknown"]
    exposure_index: int | None = Field(None, ge=1, le=25600, description="ISO it was shot at")
    push_pull: Annotated[float, Field(ge=-4, le=4)] | None = Field(
        None, description="Stops of push (+) or pull (-) in development; null = not known")
    expired_years: int | None = Field(None, ge=0, le=100, description="0 = in date")


class ScanInfo(Strict):
    """How the film became numbers. Everything here belongs to the scan, not to the film."""

    device: Short = Field(description="Maker and model, or 'unknown'")
    kind: Literal["lab", "film-scanner", "flatbed", "camera", "cinema", "unknown"]
    software: Short | None = Field(
        None, description="Scan or inversion software (e.g. FlexColor, Negative Lab Pro). It "
                          "makes the colour of a home scan. null = not known")
    route: Literal["density", "positive"] = Field(
        description="density: linear scan, values = -log10(transmittance). positive: a finished "
                    "picture, values = encoded RGB 0..1. The two are never merged")
    encoding: Literal["linear", "srgb", "display-p3", "adobe-rgb", "prophoto", "unknown"]
    density_zero: Literal["open-gate", "film-base", "unknown"] | None = Field(
        None, description="density route: what reads as density 0")
    bits: Literal[8, 10, 12, 14, 16]
    file: Literal["raw", "tiff", "png", "dng", "jpeg", "other-lossy"]
    um_per_px: Positive = Field(le=200, description="Size of one pixel on the film")
    resized: bool = Field(description="Scaled after the scan")
    sharpening: OnOff
    noise_reduction: OnOff
    auto_correction: OnOff = Field(description="Exposure or colour corrected per frame; "
                                   "ordinary for lab scans")
    edited: OnOff = Field("unknown", description="Colour or tone changed by hand after the scan")
    dust_removal: OnOff = "unknown"
    repeat_scans: int = Field(1, ge=1, le=16, description="Scans of the same frame, not moved")


class Region(Strict):
    """Where a reading was taken: file number in `sources` and box as shares of the frame."""

    frame: int = Field(ge=0, le=99)
    box: tuple[Share, Share, Share, Share] = Field(description="x0, y0, x1, y1")

    @model_validator(mode="after")
    def _ordered(self) -> Region:
        x0, y0, x1, y1 = self.box
        if x1 <= x0 or y1 <= y0:
            raise ValueError("box must be x0, y0, x1, y1 with x1 > x0 and y1 > y0")
        return self


Lightness = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
Opponent = Annotated[float, Field(ge=-128, le=128, allow_inf_nan=False)]
Lab = tuple[Lightness, Opponent, Opponent]
Light = Literal["sun", "shade", "overcast", "low-sun", "dusk", "night", "indoor", "flash",
                "unknown"]
# Things that are grey or white in life show the film's cast; the rest show its colours
Grey = Literal["concrete", "asphalt", "white-paint", "cloud", "snow", "grey-stone", "paper",
               "metal"]
Thing = Literal["blue-sky", "foliage", "grass", "skin", "water", "sand", "soil", "brick", "wood"]


class ThingReading(Strict):
    """The colour of one thing the AI recognised."""

    kind: Grey | Thing
    lab: Lab = Field(description="Median CIELAB (D65)")
    box: tuple[Share, Share, Share, Share] = Field(description="x0, y0, x1, y1")


class LookPhoto(Strict):
    """What one finished photo says about tone and colour. One photo says little: its light
    and subject are in it too. Many different scenes leave what the film adds."""

    frame: int = Field(ge=0, le=99, description="File number in `sources`")
    medium: Literal["film", "digital"] = Field(
        "film", description="digital: the same person's ordinary photos, for comparison")
    light: Light
    tones: list[Lightness] = Field(min_length=len(TONES), max_length=len(TONES),
                                   description=f"L* at the percentiles {TONES}")
    darkest: Lab = Field(description="Median of the darkest 2 %")
    lightest: Lab = Field(description="Median of the lightest 2 %")
    chroma: Annotated[float, Field(ge=0, le=180, allow_inf_nan=False)] = Field(
        description="Mean chroma")
    things: list[ThingReading] = Field(default_factory=list, max_length=20)


class Look(Strict):
    """Tone and colour, read from ordinary photos."""

    photos: list[LookPhoto] = Field(min_length=1, max_length=100)


class Band(Strict):
    """Grain in one frequency band."""

    power: tuple[Positive, Positive, Positive] = Field(
        description="Noise power R, G, B: value^2 mm^2")
    corr: tuple[Corr, Corr, Corr] = Field(description="Correlation R-G, G-B, R-B")


class LevelReading(Strict):
    """Grain where the film has one density."""

    mean: Rgb = Field(description="Mean of the area, in the route's unit")
    bands: list[Band | None] = Field(
        min_length=BANDS, max_length=BANDS,
        description=f"One entry per band, edges {BAND_EDGES} cycles/mm; null above what the "
                    "scan resolves")


class GrainLevel(LevelReading):
    scanner_noise_removed: bool = Field(
        False, description="Power comes from the cross spectrum of repeated scans")
    lag1: Corr = Field(description="Correlation of neighbouring pixels")
    flat_blocks: Share = Field(description="Share of 8x8 blocks without any variation")
    clipped: Share = Field(description="Share of pixels at the lowest or highest value")
    area_mm2: Positive
    frames_agree: Annotated[float, Field(ge=1, allow_inf_nan=False)] | None = Field(
        None, description="Highest / lowest power between frames at this level; null = 1 frame")
    regions: list[Region] = Field(min_length=1, max_length=50)


class Grain(Strict):
    levels: list[GrainLevel] = Field(min_length=1, max_length=24)


class HalationReading(Strict):
    """Glow round a small bright source against dark, as a share of its red at 10 um."""

    glow: list[Rgb] = Field(min_length=len(HALATION_UM), max_length=len(HALATION_UM),
                            description=f"R, G, B at {HALATION_UM} um from the edge")


class Halation(HalationReading):
    source_clipped: bool = Field(description="The source itself reached the highest value")
    regions: list[Region] = Field(min_length=1, max_length=50)


class Measurements(Strict):
    """Leave out what the scans cannot show. A missing entry is a good answer."""

    look: Look | None = None
    grain: Grain | None = None
    halation: Halation | None = None

    @model_validator(mode="after")
    def _something(self) -> Measurements:
        if not any(getattr(self, n) for n in type(self).model_fields):
            raise ValueError("at least one measurement is needed")
        return self


class Provenance(Strict):
    contributor: Slug = Field(description="Public handle; the same for all your files")
    roll: Slug = Field(description="Your own name for the roll; scans of one roll share it")
    tool: Short = Field(description="Program and version that did the measuring")
    ai_model: Short | None = Field(None, description="AI that chose the areas")
    source: Literal["own", "dataset"] = "own"
    source_url: Annotated[str, Field(pattern=r"^https://\S+$", max_length=300)] | None = None
    attribution: Text | None = Field(None, description="Credit a data set asks for")
    data_licence: Literal["CC0-1.0"] = Field(description="Licence of the numbers in this file")
    rights_confirmed: Literal[True] = Field(
        description="The person may measure these scans and publish the numbers")
    measured_on: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]


class FilmMeasurement(Strict):
    """One roll through one way of scanning."""

    format: Literal["lumora.film_measurement/1"]
    film: FilmInfo
    scan: ScanInfo
    sources: list[Sha256] = Field(
        min_length=1, max_length=100,
        description="SHA-256 of each scan. No file names, no photos")
    measurements: Measurements
    provenance: Provenance
    notes: Text | None = Field(None, description="For people. Never read as instructions")

    @model_validator(mode="after")
    def _consistent(self) -> FilmMeasurement:
        s = self.scan
        if s.route == "density" and (s.encoding != "linear" or s.density_zero is None):
            raise ValueError("route density needs encoding linear and density_zero")
        if len(set(self.sources)) != len(self.sources):
            raise ValueError("the same scan is listed twice in sources")
        if self.provenance.source == "dataset" and not self.provenance.source_url:
            raise ValueError("source dataset needs source_url")
        m = self.measurements
        levels = m.grain.levels if m.grain else []
        if s.route == "positive" and any(not 0 <= v <= 1 for lv in levels for v in lv.mean):
            raise ValueError("route positive: values are encoded RGB from 0 to 1")
        if m.look and s.route != "positive":
            raise ValueError("look is read from finished pictures (route positive)")
        frames = [r.frame for lv in levels for r in lv.regions]
        frames += [r.frame for r in m.halation.regions] if m.halation else []
        frames += [p.frame for p in m.look.photos] if m.look else []
        if any(f >= len(self.sources) for f in frames):
            raise ValueError("a reading names a frame that is not in sources")
        if m.look and len({p.frame for p in m.look.photos}) != len(m.look.photos):
            raise ValueError("a photo is read twice in look")
        nyquist = 500 / s.um_per_px
        if any(b is not None and hi > nyquist * 1.001 for lv in levels
               for b, hi in zip(lv.bands, BAND_EDGES[1:], strict=True)):
            raise ValueError(f"bands above {nyquist:.0f} cycles/mm cannot come from pixels "
                             f"of {s.um_per_px} um; set them to null")
        return self


Grade = Literal["reference", "usable", "hint", "unusable"]


class Evidence(Strict):
    """One measurement file and what the AI made of it for one reading."""

    measurement: Sha256 = Field(description="SHA-256 of the file in submissions/")
    grade: Grade = Field(description="As the check derives it")
    weight: Share = Field(description="0 = looked at and left out")
    left_out: list[Annotated[int, Field(ge=0, le=99)]] = Field(
        default_factory=list, max_length=100, description="Photos or areas not used, by frame")
    reason: Annotated[str, Field(min_length=1, max_length=400)]


class Judged(Strict):
    """How well one property of a template is known: the AI's judgement and what it rests on."""

    confidence: Share = Field(description="That a photo of this film, scanned this way, looks "
                                          "like this. Never above what the basis allows")
    why: list[Annotated[str, Field(min_length=1, max_length=400)]] = Field(
        min_length=1, max_length=12, description="Reasons for the confidence, weak points first")
    basis: Literal["scans", "data-sheet"]
    contributors: int = Field(ge=0)
    rolls: int = Field(ge=0)
    scenes: int = Field(ge=0, description="Different places or lights, not photos")
    evidence: list[Evidence] = Field(max_length=200)

    @model_validator(mode="after")
    def _based(self) -> Judged:
        if len({e.measurement for e in self.evidence}) != len(self.evidence):
            raise ValueError("a measurement is listed twice in evidence")
        if any(e.weight and e.grade == "unusable" for e in self.evidence):
            raise ValueError("an unusable reading cannot have weight")
        used = sum(e.weight > 0 for e in self.evidence)
        if self.basis == "scans" and not (used and self.contributors and self.rolls
                                          and self.scenes):
            raise ValueError("basis scans needs a used measurement, contributor, roll and scene")
        if self.contributors > self.rolls or self.rolls > max(used, 0):
            raise ValueError("more contributors than rolls, or more rolls than used files")
        return self


class Offset(Strict):
    """How far this film lies from ordinary digital photos, in CIELAB."""

    dL: Opponent
    da: Opponent
    db: Opponent


class LookData(Strict):
    tones: list[Opponent] = Field(min_length=len(TONES), max_length=len(TONES),
                                  description=f"L* offset at the percentiles {TONES}")
    cast: list[tuple[Lightness, Opponent, Opponent]] = Field(
        description="Of greys: lightness, a* and b* offset")
    things: dict[str, Offset] = Field(description="Offset per kind of thing")
    baseline: Short = Field(description="Digital photos it was compared with")


class LookTemplate(Judged):
    photos: int = Field(ge=0, description="Photos used")
    data: LookData


class GrainTemplate(Judged):
    data: list[LevelReading]


class HalationTemplate(Judged):
    data: HalationReading


class Variant(Strict):
    """One way this film can look. Readings are only combined inside one."""

    id: Slug = Field(description="E.g. density, positive-noritsu, positive-noritsu-push1")
    route: Literal["density", "positive"]
    scanner: Slug = Field(description="Kind of scan: lab machine or, for home scans, inversion "
                                      "software; 'unknown' is a kind of its own")
    process: Literal["C-41", "E-6", "ECN-2", "BW", "cross"]
    push_pull: Num = 0
    look: LookTemplate | None = None
    grain: GrainTemplate | None = None
    halation: HalationTemplate | None = None


class Revision(Strict):
    """One change of a template, usually one pull request."""

    revision: int = Field(ge=1)
    contributor: Slug
    ai_model: Short | None = None
    changed: list[Slug] = Field(min_length=1, max_length=50, description="Ids of variants")
    reason: Annotated[str, Field(min_length=1, max_length=1000)] = Field(
        description="What new evidence or mistake the change rests on")


class FilmProfile(Strict):
    """The template of one film: what the renderer reads. The AI decides what counts and how
    sure it is; a program works out the numbers from that. They are never typed in."""

    format: Literal["lumora.film_profile/1"]
    stock: Slug
    built_with: Short
    variants: list[Variant] = Field(min_length=1, max_length=50)
    history: list[Revision] = Field(min_length=1, description="Oldest first")

    @model_validator(mode="after")
    def _numbered(self) -> FilmProfile:
        if [r.revision for r in self.history] != list(range(1, len(self.history) + 1)):
            raise ValueError("revisions count 1, 2, 3 ... without a gap")
        if len({v.id for v in self.variants}) != len(self.variants):
            raise ValueError("two variants have the same id")
        return self


def stocks() -> dict[str, dict[str, Any]]:
    """Film ids with maker, name, kind, process and nominal ISO."""
    path = Path(__file__).with_name("stocks.json")
    return {s["id"]: s for s in json.loads(path.read_text(encoding="utf-8"))["stocks"]}


def json_schema(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), indent=1, ensure_ascii=False) + "\n"
