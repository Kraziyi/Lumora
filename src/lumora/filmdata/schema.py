"""File formats of the film data: one measurement (sent in) and one profile (built from many).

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

# Edges of the frequency bands (cycles per mm on the film) used for grain and sharpness
BAND_EDGES = (2.0, 4.0, 6.0, 9.0, 13.0, 19.0, 28.0, 40.0, 57.0, 80.0)
BANDS = len(BAND_EDGES) - 1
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
    software: Short | None = None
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
    auto_correction: OnOff = Field(description="Exposure or colour corrected per frame")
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


class PatchReading(Strict):
    """One colour of known light, and what the film made of it."""

    id: Short = Field(description="Chart field (A1..D6) or a name for a paired area")
    stops: Annotated[float, Field(ge=-8, le=8)] = Field(
        description="Exposure of the frame against the normal one")
    reference: Rgb = Field(description="Light of the patch at normal exposure, linear Rec.2020 "
                           "D65, 0.18 = mid grey")
    value: Rgb = Field(description="Mean of the patch in the scan, in the route's unit")


class Patch(PatchReading):
    region: Region


class Chart(Strict):
    """Tone and colour: readings of patches whose light is known."""

    kind: Literal["colorchecker-24", "grey-card", "step-wedge", "paired-digital"]
    reference_from: Literal["measured", "maker", "digital-raw"]
    light: Literal["daylight", "flash", "tungsten", "led", "mixed"]
    patches: list[Patch] = Field(min_length=3, max_length=1000)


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


class SharpnessReading(Strict):
    """Contrast left per frequency band: lens, film and scanner together."""

    mtf: list[Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)] | None] = Field(
        min_length=BANDS, max_length=BANDS)


class Sharpness(SharpnessReading):
    regions: list[Region] = Field(min_length=1, max_length=50)


class Base(Strict):
    """Film without light and film with all light."""

    unexposed: Rgb | None = Field(None, description="Edge or an unexposed frame")
    fully_exposed: Rgb | None = Field(None, description="Fogged leader")


class Measurements(Strict):
    """Leave out what the scans cannot show. A missing entry is a good answer."""

    chart: Chart | None = None
    grain: Grain | None = None
    halation: Halation | None = None
    sharpness: Sharpness | None = None
    base: Base | None = None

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
        if s.route == "positive" and any(not 0 <= v <= 1 for rgb in self._values() for v in rgb):
            raise ValueError("route positive: values are encoded RGB from 0 to 1")
        if any(r.frame >= len(self.sources) for r in self._regions()):
            raise ValueError("a region names a frame that is not in sources")
        nyquist = 500 / s.um_per_px
        m = self.measurements
        bands = [lv.bands for lv in m.grain.levels] if m.grain else []
        bands += [m.sharpness.mtf] if m.sharpness else []
        for row in bands:
            if any(b is not None and hi > nyquist
                   for b, hi in zip(row, BAND_EDGES[1:], strict=True)):
                raise ValueError(f"bands above {nyquist:.0f} cycles/mm cannot come from pixels "
                                 f"of {s.um_per_px} um; set them to null")
        return self

    def _values(self) -> list[Rgb]:
        m = self.measurements
        out = [p.value for p in m.chart.patches] if m.chart else []
        out += [lv.mean for lv in m.grain.levels] if m.grain else []
        out += [v for v in (m.base.unexposed, m.base.fully_exposed) if v] if m.base else []
        return out

    def _regions(self) -> list[Region]:
        m = self.measurements
        out = [p.region for p in m.chart.patches] if m.chart else []
        for lv in m.grain.levels if m.grain else []:
            out += lv.regions
        for part in (m.halation, m.sharpness):
            out += part.regions if part else []
        return out


Grade = Literal["reference", "usable", "hint", "unusable"]
Status = Literal["verified", "supported", "provisional", "estimated", "hint"]


class Merged(Strict):
    """How well one property of a profile is known."""

    status: Status
    grade: Grade
    contributors: int = Field(ge=0)
    rolls: int = Field(ge=0)
    spread: Num | None = Field(None, ge=0, description="Robust relative spread between rolls")
    measurements: list[Sha256] = Field(description="SHA-256 of the measurement files used")
    held_out: list[Sha256] = Field(default_factory=list,
                                   description="Files that disagree and wait for a person")


class ChartMerged(Merged):
    data: list[PatchReading] = Field(description="Film response on the fixed grid of lights")


class GrainMerged(Merged):
    data: list[LevelReading]


class HalationMerged(Merged):
    data: HalationReading


class SharpnessMerged(Merged):
    data: SharpnessReading


class BaseMerged(Merged):
    data: Base


class Variant(Strict):
    """One way this film can look. Values are only merged inside a variant."""

    id: Slug = Field(description="E.g. density, positive-noritsu, positive-noritsu-push1")
    route: Literal["density", "positive"]
    scanner: Slug | None = Field(None, description="positive: scanner family")
    process: Literal["C-41", "E-6", "ECN-2", "BW", "cross"]
    push_pull: Num = 0
    chart: ChartMerged | None = None
    grain: GrainMerged | None = None
    halation: HalationMerged | None = None
    sharpness: SharpnessMerged | None = None
    base: BaseMerged | None = None


class FilmProfile(Strict):
    """What the renderer reads for one film. Built by a program, never edited by hand."""

    format: Literal["lumora.film_profile/1"]
    stock: Slug
    built_with: Short
    variants: list[Variant] = Field(min_length=1)


def stocks() -> dict[str, dict[str, Any]]:
    """Film ids with maker, name, kind, process and nominal ISO."""
    path = Path(__file__).with_name("stocks.json")
    return {s["id"]: s for s in json.loads(path.read_text(encoding="utf-8"))["stocks"]}


def json_schema(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), indent=1, ensure_ascii=False) + "\n"
