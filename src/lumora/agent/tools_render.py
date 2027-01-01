"""Single-image tools: render, tone, film stocks, colour LUT, sensor dust."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import tool
from lumora.agent.tools_common import NoInput
from lumora.core.names import Renamed
from lumora.core.params import EditParams


class RenderInput(BaseModel):
    input_path: str
    params: EditParams = Field(description="Edit parameters, sections as in a plan")
    output_path: str
    max_side: int | None = None
    quality: int = Field(95, ge=1, le=100, description="JPEG quality")
    strip_gps: bool | None = Field(None, description="Leave the GPS position out of the file "
                                   "(default: only when the place is sensitive)")


@tool("render_image", "Render edit parameters into a new file: from a RAW/TIFF/JPEG "
      "(.tif = 16-bit, .jpg/.png = 8-bit; sRGB profile and the source's EXIF, GPS unless "
      "strip_gps). Never overwrites the source.", RenderInput)
def render_image(inp: RenderInput) -> dict[str, Any]:
    """Render edit parameters onto an image and write a new file."""
    from lumora.single.pipeline import render_file

    out = render_file(inp.input_path, inp.params, inp.output_path, max_side=inp.max_side,
                      quality=inp.quality, strip_gps=inp.strip_gps)
    return {"output_path": str(out)}


class BakeLutInput(BaseModel):
    params: EditParams = Field(description="Edit parameters, sections as in a plan")
    output_path: str
    size: int = Field(33, description="Grid points per side of the cube")


@tool("export_look_lut", "Bake an edit's colour into a .cube LUT. The pointwise part: "
      "white balance, tone, curve, HSL, grading, film/LUT.", BakeLutInput,
      category="export")
def export_look_lut(inp: BakeLutInput) -> dict[str, Any]:
    """Bake the colour part into a .cube LUT."""
    from lumora.single.pipeline import bake_look

    return {"output_path": str(bake_look(inp.params, inp.output_path, inp.size))}


@tool("list_film_stocks", "Film looks: FilmParams.stock id -> what it looks like.",
      NoInput, category="meta")
def list_film_stocks(inp: NoInput) -> dict[str, str]:
    """Film simulations: id → what it looks like (`rvp`, `rdp` slide film, negatives,
    black and white)"""
    from lumora.single.film import STOCKS

    return {k: v.about for k, v in STOCKS.items()}


class ListFilmGrainsInput(BaseModel):
    film: str | None = Field(None, description="Only versions of this film, e.g. 'provia'; a "
                             "version's id: everything about that version")


@tool("list_film_grains", "Film grains: FilmParams.grain_film id -> what the grain looks like and "
      "where the numbers come from. `library`: versions of films, one per roll, with light and "
      "look; `confidence` says what each has: grain (film.grain_film), look = tone and colour "
      "(film.look_film). Compare two or three of the named film on the photo, then pick.",
      ListFilmGrainsInput, category="meta")
def list_film_grains(inp: ListFilmGrainsInput) -> dict[str, Any]:
    """Films whose grain (`film.grain_film`) or tone and colour (`film.look_film`) can be used:
    built-in ones, measured or estimated, with the source, and the versions of the film library
    with light, look and confidence; `film` narrows to one film, a version's id shows all about
    it."""
    from lumora.filmdata.library import details, versions
    from lumora.filmdata.names import find_film, says
    from lumora.filmdata.schema import known_films
    from lumora.single.film import GRAINS

    if "/" in (inp.film or ""):
        return {"version": details(inp.film)}
    asked = [inp.film or "", *(known_films()[k]["name"] for k in find_film(inp.film or ""))]
    built_in = {k: {n: v[n] for n in ("about", "basis", "source")}
                for k, v in sorted(GRAINS.items())
                if any(says(q, f"{k} {v['about']}") for q in asked)}
    return {**built_in, "library": versions(inp.film)}


class DustInput(Renamed):
    OLD_NAMES = {"input_paths": "files"}

    files: list[str] = Field(..., min_length=2, description="Photos from one camera "
                                   "session (same sensor dust); 5 or more work best")


@tool("detect_sensor_dust", "Find sensor dust: dark soft spots at the same place in (nearly) "
      "every photo of a folder, in smooth areas such as the sky. Returns heal spots "
      "(EditParams.heal entries, by=detect) to review, apply to one photo and edit_sync to all.",
      DustInput, category="single")
def detect_sensor_dust_tool(inp: DustInput) -> dict[str, Any]:
    """Sensor dust: dark spots fixed in position across a batch (smooth areas such as sky
    only); with 5 or more frames also faint ones of 1-3 %; returns `EditParams.heal` entries
    (`by: detect`) to confirm and apply to the batch."""
    from lumora.core.raw import load
    from lumora.single.heal import detect_sensor_dust

    frames = [load(Path(p), half_size=True).data for p in inp.files]
    return {"heal": [s.model_dump() for s in detect_sensor_dust(frames)]}


class AutoToneInput(BaseModel):
    input_path: str


@tool("auto_tone", "Exposure, highlights, shadows from the histogram: suggested per image "
      "for a RAW/TIFF/JPEG (returns EditParams.tone; merge it into the group's params).",
      AutoToneInput)
def auto_tone_tool(inp: AutoToneInput) -> dict[str, Any]:
    """Exposure, highlights and shadows from the histogram."""
    from lumora.core.raw import load
    from lumora.single.grading import auto_tone

    return auto_tone(load(inp.input_path, half_size=True).data).tone.model_dump()
