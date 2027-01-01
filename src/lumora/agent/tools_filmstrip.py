"""Photos laid out as strips of 35 mm film."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.registry import tool


class FilmStripInput(BaseModel):
    files: list[str] = Field(..., min_length=1, max_length=72, description=(
        "Finished photos in the order they lie on the film (JPEG/TIFF exports, or RAW with the "
        "camera's look)"))
    output_path: str = Field(..., description=".jpg / .png (8-bit) or .tif (16-bit), sRGB")
    films: list[str] = Field(..., min_length=1, description=(
        "Film whose edge print and colour the strip gets, as people call it (RVP, Provia 100F, "
        "Portra 400): one for all, or one per strip. The person's choice"))
    rows: int = Field(1, ge=1, le=12, description="Number of strips; photos are shared evenly")
    centres: list[tuple[float, float]] | None = Field(None, description=(
        "Per photo, the point the crop to the film's 3:2 (half frame 3:4) keeps in the middle, "
        "as shares of width and height; default the middle. Look at the photos first"))
    half_frame: bool = Field(False, description=(
        "As from a half-frame camera: upright 3:4 pictures side by side on a level strip. "
        "Otherwise upright photos make strips that run downwards, as when the camera is turned"))
    strength: float = Field(1.0, ge=0, le=1, description=(
        "Of the film's colour; 0 for photos that are graded like the film already"))
    cast: float = Field(0.5, ge=0, le=1, description=(
        "How much of a measured film's cast greys take on (FilmParams.look_cast)"))
    grain: float = Field(0.75, ge=0, le=1, description="Film grain, 1 = as in a lab scan")
    first_number: int = Field(1, ge=0, le=36, description="Frame number of the first photo")
    signature_path: str | None = Field(None, description=(
        "The person's logo, a dark PNG with transparency, set below the film"))
    long_side: int = Field(6000, ge=600, le=20000, description="Pixels")
    quality: int = Field(95, ge=1, le=100, description="JPEG quality")


def _from_library(film: str, part: Literal["look", "grain"]) -> str | None:
    """The film's best version that has this part, its default first."""
    from lumora.filmdata.library import versions

    return next((v["id"] for v in versions(film)
                 if v["id"].split("/")[0] == film and part in v["confidence"]), None)


@tool("make_film_strips", "Film strips: joins finished photos into lengths of 35 mm film as they "
      "lie in a real strip, with the holes, frame gaps, numbers and edge print of the film "
      "named, and its colour and grain where known. Wide photos give level strips, upright "
      "ones strips that run down. Never changes the photos; writes no EXIF or GPS.",
      FilmStripInput, category="export")
def make_film_strips(inp: FilmStripInput) -> dict[str, Any]:
    """Join 1-72 finished photos into strips of 35 mm film (`rows`): holes, frame gaps, numbers,
    bar code and edge print of the film named (`films`: one, or one per strip; 28 films), and
    its colour and grain where the film library has them; `colour` in the result says how far
    to trust it. Wide photos give level strips, upright ones strips that run down, or level ones
    with `half_frame`. The person picks the film; the AI picks and orders the photos and says
    where to crop (`centres`). CLI: `lumora filmstrip`"""
    import cv2
    import numpy as np

    from lumora.core.io import write_preview, write_tiff16
    from lumora.core.params import EditParams, FilmParams, MonoParams
    from lumora.filmdata.schema import known_films
    from lumora.multi.filmstrip import (
        crop_to,
        draw_sheet,
        find_edge,
        picture_size,
        sheet_scale,
        split_rows,
    )
    from lumora.single.pipeline import _load_sized
    from lumora.single.render import render

    out = Path(inp.output_path)
    if out.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        raise ValueError("output_path must end in .jpg, .png or .tif")
    used = [*inp.files, *([inp.signature_path] if inp.signature_path else [])]
    if out.resolve() in {Path(f).resolve() for f in used}:
        raise ValueError("refusing to overwrite a source image")
    rows = split_rows(len(inp.files), inp.rows)
    if len(inp.films) not in (1, len(rows)):
        raise ValueError(f"films: give one film, or one for each of the {len(rows)} strips")
    if inp.centres is not None and len(inp.centres) != len(inp.files):
        raise ValueError("centres: give one point for every photo")
    edges = [find_edge(f) for f in (inp.films * len(rows) if len(inp.films) == 1
                                    else inp.films)]
    signature = None
    if inp.signature_path:
        raw = cv2.imdecode(np.fromfile(inp.signature_path, np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] != 4 or raw.dtype != np.uint8:
            raise ValueError("signature_path must be an 8-bit PNG with transparency")
        signature = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255

    photos = [_load_sized(Path(f), inp.long_side) for f in inp.files]
    tall = [img.shape[0] > img.shape[1] for _, img in photos]
    mostly_tall = sum(tall) * 2 > len(tall)
    frame = "half" if inp.half_frame else "full"
    upright = mostly_tall != inp.half_frame
    px = sheet_scale([len(r) for r in rows], inp.long_side, frame, upright,
                     signature is not None)
    along, across = picture_size(px, frame)
    size = (across, along) if upright else (along, across)  # as seen on the sheet
    strips, told, enlarged = [], [], []
    for row, (film, edge) in zip(rows, edges, strict=True):
        entry = edge.films[film]
        look = _from_library(film, "look") or entry.look or None
        stock = None if look else entry.stock or None
        grain = _from_library(film, "grain") or entry.grain
        grey = known_films()[film]["kind"] == "bw-negative"
        params = EditParams(mono=MonoParams(enabled=grey), film=FilmParams(
            look_film=look, look_cast=inp.cast, stock=stock, strength=inp.strength,
            **({"grain": inp.grain, "grain_film": grain} if grain else {})))
        pictures = []
        for i in row:
            shot, img = photos[i]
            turned = tall[i] != mostly_tall
            w, h = size[::-1] if turned else size
            img = crop_to(img, w / h, inp.centres[i] if inp.centres else (0.5, 0.5))
            if h > img.shape[0] + 1:
                enlarged.append(inp.files[i])
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA
                             if h < img.shape[0] else cv2.INTER_CUBIC)
            img = render(np.maximum(img, 0), params, meta=shot.exif)
            pictures.append(np.rot90(img) if turned else img)
        strips.append((film, edge, pictures))
        told.append({
            "film": film, "edge_print": entry.name, "files": [inp.files[i] for i in row],
            "colour": "not applied" if not inp.strength else
            f"measured on one roll ({look})" if look else
            f"by published data or by eye ({stock})" if stock else
            "black and white, plain" if grey else "none known: the photos keep theirs",
            "grain": grain or "none known"})
    sheet = draw_sheet(strips, px, inp.first_number, frame, upright, signature)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() in (".tif", ".tiff"):
        write_tiff16(sheet, out)
    else:
        write_preview(sheet, out, max_side=max(sheet.shape[:2]), quality=inp.quality, icc=True)
    notes = []
    if any(t["colour"].startswith("none") for t in told):
        notes.append("no colour is known for this film: grade the photos towards it first "
                     "(guide look/film), then make the strip")
    if any(t != mostly_tall for t in tall):
        notes.append("wide and upright photos are mixed: some lie on their side, as on a real "
                     "strip; give each kind its own sheet to avoid it")
    if enlarged:
        notes.append(f"enlarged beyond their own size: {', '.join(enlarged)}; a smaller "
                     "long_side keeps them sharp")
    return {"output_path": str(out), "size": [sheet.shape[1], sheet.shape[0]], "strips": told,
            **({"notes": notes} if notes else {})}
