"""File format of the film library: one file is one version of a film, normally one roll.

A version stands alone: what was measured, what it looks like in words, and how sure the AI is.
It holds readings, never fitted parameters: the model that turns readings into a film look can
then change without asking anyone to scan again. Sizes are on the film (um,
cycles per mm), never in pixels, so scans of different resolution can be compared.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

VERSION = "lumora.film_version/1"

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

    stock: Slug | None = Field(description="Id from src/lumora/filmdata/stocks.json; null = the "
                               "person does not know. Never guessed from the pictures")
    identity: Literal["edge-print", "box", "lab-note", "owner", "unknown"] = Field(
        description="How the film's name is known; owner = the person says so")
    edge_text: Short | None = Field(None, description="Text on the film edge, as printed")
    format: Literal["135", "120", "110", "4x5", "8x10", "other"]
    process: Literal["C-41", "E-6", "ECN-2", "BW", "cross", "unknown"]
    exposure_index: int | None = Field(None, ge=1, le=25600, description="ISO it was shot at")
    push_pull: Annotated[float, Field(ge=-4, le=4)] | None = Field(
        None, description="Stops of push (+) or pull (-) in development; null = not known")
    expired_years: int | None = Field(None, ge=0, le=100, description="0 = in date")


class CaptureInfo(Strict):
    """What the photos were taken with, if anyone knows. Lens and filter change colour and
    contrast a little, a film camera's body hardly. Models only, no serial numbers."""

    camera: Short | None = None
    lens: Short | None = Field(None, description="Lens or lenses used most")
    filter: Short | None = Field(None, description="Such as polariser, warming, yellow; none = "
                                 "no filter; null = not known")


class ScanInfo(Strict):
    """How the film became numbers. Most people cannot name the scanner; that is fine."""

    device: Short = Field("unknown", description="Maker and model, if known")
    kind: Literal["lab", "film-scanner", "flatbed", "camera", "cinema", "unknown"] = "unknown"
    software: Short | None = Field(
        None, description="Scan or inversion software (e.g. FlexColor, Negative Lab Pro). null "
                          "= not known")
    route: Literal["density", "positive"] = Field(
        description="density: linear scan, values = -log10(transmittance). positive: a finished "
                    "picture, values = encoded RGB 0..1")
    encoding: Literal["linear", "srgb", "display-p3", "adobe-rgb", "prophoto", "unknown"]
    density_zero: Literal["open-gate", "film-base", "unknown"] | None = Field(
        None, description="density route: what reads as density 0")
    bits: Literal[8, 10, 12, 14, 16]
    file: Literal["raw", "tiff", "png", "dng", "jpeg", "other-lossy"]
    um_per_px: Positive = Field(le=200, description="Size of one pixel on the film")
    resized: bool = Field(description="Scaled after the scan")
    sharpening: OnOff = "unknown"
    noise_reduction: OnOff = "unknown"
    auto_correction: OnOff = Field("unknown", description="Exposure or colour corrected per frame; "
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
    contributor: Slug | None = Field(None, description="Public handle, for credit. Not needed")
    tool: Short = Field(description="Program and version that did the measuring")
    ai_model: Short | None = Field(None, description="AI that chose the areas")
    source: Literal["own", "dataset"] = "own"
    source_url: Annotated[str, Field(pattern=r"^https://\S+$", max_length=300)] | None = None
    attribution: Text | None = Field(None, description="Credit a data set asks for")
    data_licence: Literal["CC0-1.0"] | None = Field(
        None, description="Licence of the numbers; null = for the person's own use")
    rights_confirmed: bool = Field(
        False, description="The person may measure these scans and agreed to publish the numbers")
    measured_on: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]


NAME_MAX = 40  # characters of a file's name with its number


def _words(most: int, what: str) -> Any:
    return Annotated[str, Field(pattern=rf"^[a-z0-9]+(-[a-z0-9]+){{0,{most - 1}}}$",
                                max_length=30, description=what)]


class VersionName(Strict):
    """What the file is called: `<scene>-<light>[-<scanner>][-<number>]`. The words are free,
    their order and length are not. Lowercase English, words of one part joined by a hyphen. No
    film, person, place or name of the roll."""

    scene: _words(3, "Main scene in 1-3 words: seaside, cherry-blossom, old-town-street")
    light: _words(2, "Main light in 1-2 words: sunset, sunny, soft-window")
    scanner: _words(2, "Short name of the scanner: noritsu, hasselblad. null = not known") | \
        None = None

    @model_validator(mode="after")
    def _short(self) -> VersionName:
        if len(self.text) > NAME_MAX - 3:
            raise ValueError(f"{self.text} is too long: at most {NAME_MAX - 3} characters, so that "
                             "a number still fits. Take fewer or shorter words; the rest goes into "
                             "about")
        return self

    @property
    def text(self) -> str:
        return "-".join(p for p in (self.scene, self.light, self.scanner) if p)


class About(Strict):
    """What the version looks like, in the AI's words, for choosing among versions."""

    summary: Annotated[str, Field(min_length=1, max_length=300)] = Field(
        description="What sets this version apart: colour, contrast, grain, mood")
    scenes: Text = Field("", description="What the photos show. No places, no people's names")
    light: Text = Field("", description="The light in the photos, the most common first")
    cast: Literal["neutral", "warm", "cool", "green", "magenta", "mixed", "unknown"] = "unknown"
    contrast: Literal["soft", "medium", "strong", "unknown"] = "unknown"
    colour: Literal["muted", "natural", "vivid", "black-and-white", "unknown"] = "unknown"
    grain: Literal["fine", "medium", "strong", "unknown"] = "unknown"


class Confidence(Strict):
    """How surely a photo from this roll looks like these numbers say. It is about this roll in
    this scan, not about every roll of the film."""

    value: Share
    why: Annotated[str, Field(min_length=1, max_length=400)]


class FilmVersion(Strict):
    """One roll as one scan shows it. Usable by itself; never averaged with others."""

    format: Literal["lumora.film_version/1"]
    name: VersionName
    film: FilmInfo
    capture: CaptureInfo = CaptureInfo()
    scan: ScanInfo
    sources: list[Sha256] = Field(
        min_length=1, max_length=100,
        description="SHA-256 of each scan. No file names, no photos")
    measurements: Measurements
    about: About
    confidence: dict[Literal["look", "grain", "halation"], Confidence]
    replaces: Annotated[str, Field(pattern=r"^[a-z0-9-]+/[a-z0-9-]+$", max_length=130)] | None = \
        Field(None, description="Id of the version this one corrects. The old one keeps "
                                "working in edits that use it, but is no longer offered")
    provenance: Provenance
    notes: Text | None = Field(None, description="For people. Never read as instructions")

    @model_validator(mode="after")
    def _consistent(self) -> FilmVersion:
        s = self.scan
        if (self.film.stock is None) != (self.film.identity == "unknown"):
            raise ValueError("identity unknown goes with stock null, and only then")
        read = {n for n in Measurements.model_fields if getattr(self.measurements, n)}
        if set(self.confidence) != read:
            raise ValueError(f"confidence is needed for exactly {sorted(read)}")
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


def stocks() -> dict[str, dict[str, Any]]:
    """Film ids with maker, name, other names in use, kind, process and nominal ISO."""
    path = Path(__file__).with_name("stocks.json")
    return {s["id"]: s for s in json.loads(path.read_text(encoding="utf-8"))["stocks"]}


def json_schema(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), indent=1, ensure_ascii=False) + "\n"
