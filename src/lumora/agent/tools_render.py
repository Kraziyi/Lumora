"""Single-image tools: render, tone, film stocks, colour LUT, sensor dust."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import tool
from lumora.agent.tools_common import NoInput
from lumora.core.params import EditParams


class RenderInput(BaseModel):
    input_path: str
    params: EditParams
    output_path: str
    max_side: int | None = None
    quality: int = Field(95, ge=1, le=100, description="JPEG quality")
    strip_gps: bool | None = Field(None, description="Leave the GPS position out of the file "
                                   "(default: only when the place is sensitive)")


@tool("render_image", "Render edit parameters onto a RAW/TIFF/JPEG and write a new file "
      "(.tif = 16-bit, .jpg/.png = 8-bit; sRGB profile and the source's EXIF, GPS unless "
      "strip_gps). Never overwrites the source.", RenderInput)
def render_image(inp: RenderInput) -> dict[str, Any]:
    from lumora.single.pipeline import render_file

    out = render_file(inp.input_path, inp.params, inp.output_path, max_side=inp.max_side,
                      quality=inp.quality, strip_gps=inp.strip_gps)
    return {"output_path": str(out)}


class BakeLutInput(BaseModel):
    params: EditParams
    output_path: str
    size: int = 33


@tool("export_look_lut", "Bake an edit's colour into a .cube LUT. The pointwise part: "
      "white balance, tone, curve, HSL, grading, film/LUT.", BakeLutInput,
      category="export")
def export_look_lut(inp: BakeLutInput) -> dict[str, Any]:
    from lumora.single.pipeline import bake_look

    return {"output_path": str(bake_look(inp.params, inp.output_path, inp.size))}


@tool("list_film_stocks", "Film simulation ids for FilmParams.stock.", NoInput,
      category="meta")
def list_film_stocks(inp: NoInput) -> list[str]:
    from lumora.single.film import STOCKS

    return sorted(STOCKS)


class FilmMeasurementInput(BaseModel):
    path: str = Field(..., description="A lumora.film_measurement/1 JSON file")


@tool("check_film_measurement", "Check a film measurement file before sending it in "
      "(film-data/README.md): is it valid, and how far can each number be trusted, with the "
      "reasons.", FilmMeasurementInput, category="meta")
def check_film_measurement(inp: FilmMeasurementInput) -> dict[str, Any]:
    from lumora.filmdata import check_measurement

    return check_measurement(Path(inp.path).read_text(encoding="utf-8"))


class DustInput(BaseModel):
    input_paths: list[str] = Field(..., min_length=2, description="Photos from one camera "
                                   "session (same sensor dust); 5 or more work best")


@tool("detect_sensor_dust", "Find sensor dust: dark soft spots at the same place in (nearly) "
      "every photo of a folder, in smooth areas such as the sky. Returns heal spots "
      "(EditParams.heal entries, by=detect) to review, apply to one photo and edit_sync to all.",
      DustInput, category="single")
def detect_sensor_dust_tool(inp: DustInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.single.heal import detect_sensor_dust

    frames = [load(Path(p), half_size=True).data for p in inp.input_paths]
    return {"heal": [s.model_dump() for s in detect_sensor_dust(frames)]}


class AutoToneInput(BaseModel):
    input_path: str


@tool("auto_tone", "Suggest per-image exposure, highlights and shadows from the histogram "
      "of a RAW/TIFF/JPEG (returns EditParams.tone; merge it into the group's params).",
      AutoToneInput)
def auto_tone_tool(inp: AutoToneInput) -> dict[str, Any]:
    from lumora.core.raw import load
    from lumora.single.grading import auto_tone

    return auto_tone(load(inp.input_path, half_size=True).data).tone.model_dump()
