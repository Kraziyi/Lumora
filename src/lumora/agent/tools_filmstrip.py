"""Photos laid out as strips of 35 mm film."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.registry import tool


class FilmStripInput(BaseModel):
    files: list[str] = Field(..., min_length=1, max_length=72, description=(
        "Finished photos in order (JPEG/TIFF exports, or RAW with the camera's look)"))
    output_path: str = Field(..., description=".jpg / .png (8-bit) or .tif (16-bit), sRGB")
    stocks: list[str] = Field(..., min_length=1, description=(
        "Film the photos look like and the edge print names (list_film_stocks): one for all, "
        "or one per strip. The person's choice, e.g. rvp (Velvia) or rdp (Provia)"))
    rows: int = Field(2, ge=1, le=12, description="Number of strips; photos are shared evenly")
    strength: float = Field(1.0, ge=0, le=1, description=(
        "Of the film look; 0 keeps the photos as they are and only prints the edge"))
    grain: float = Field(0.0, ge=0, le=1, description="Film grain, 1 = as in a lab scan")
    halation: float = Field(0.0, ge=0, le=1, description="Red glow round bright lights")
    fit: Literal["whole", "crop"] = Field("whole", description=(
        "whole: every photo keeps its shape. crop: the middle, in 3:2 like a real frame"))
    edge_text: str | None = Field(None, max_length=24, pattern=r"^[ -~]*$", description=(
        "Print this (ASCII) instead of the film's name"))
    first_number: int = Field(1, ge=0, le=99, description="Frame number of the first photo")
    background: Literal["light", "white", "dark"] = Field("light", description=(
        "What the strips lie on"))
    signature_path: str | None = Field(None, description=(
        "The person's logo as a PNG with transparency, set in the margin (a dark one on a "
        "light background)"))
    signature_at: Literal["right", "center"] = Field("right", description=(
        "Where in the margin the logo goes"))
    long_side: int = Field(6000, ge=600, le=20000, description="Pixels")
    quality: int = Field(95, ge=1, le=100, description="JPEG quality")


@tool("make_film_strips", "Film-strip sheet: 1-72 finished photos on strips of 35 mm film "
      "(sprocket holes, frame numbers, the film's name on the edge) "
      "and give them that film's colour: a "
      "contact-sheet look for sharing. Never changes the photos themselves; writes no EXIF or "
      "GPS.", FilmStripInput, category="export")
def make_film_strips(inp: FilmStripInput) -> dict[str, Any]:
    """Lay 1-72 finished photos out as strips of 35 mm film (`rows`, `fit` whole/crop,
    `background`, `signature_path`), toned as the film whose name is printed on the edge
    (`stocks`: one, or one per strip; `strength` 0 keeps the photos' own colour). The person
    picks the film. CLI: `lumora filmstrip`"""
    import cv2
    import numpy as np

    from lumora.core.io import write_preview, write_tiff16
    from lumora.core.params import EditParams, FilmParams
    from lumora.multi.filmstrip import (
        BACKGROUNDS,
        FRAME_H,
        crop_to_frame,
        draw_strips,
        edge_print,
        plan_layout,
        split_rows,
    )
    from lumora.single.film import STOCKS
    from lumora.single.pipeline import _load_sized
    from lumora.single.render import render

    out = Path(inp.output_path)
    if out.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        raise ValueError("output_path must end in .jpg, .png or .tif")
    used = [*inp.files, *([inp.signature_path] if inp.signature_path else [])]
    if out.resolve() in {Path(f).resolve() for f in used}:
        raise ValueError("refusing to overwrite a source image")
    order = split_rows(len(inp.files), inp.rows)
    if len(inp.stocks) not in (1, len(order)):
        raise ValueError(f"stocks: give one film, or one for each of the {len(order)} strips")
    stocks = inp.stocks * len(order) if len(inp.stocks) == 1 else inp.stocks
    for s in stocks:
        STOCKS.find(s)
    signature = None
    if inp.signature_path:
        raw = cv2.imdecode(np.fromfile(inp.signature_path, np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] != 4 or raw.dtype != np.uint8:
            raise ValueError("signature_path must be an 8-bit PNG with transparency")
        signature = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255

    # no picture gets more than half the sheet's long side, except when it is alone in a strip
    most = inp.long_side if len(order[0]) == 1 else inp.long_side // 2
    photos, metas = [], []
    for f in inp.files:
        frame, img = _load_sized(Path(f), most)
        photos.append(crop_to_frame(img) if inp.fit == "crop" else img)
        metas.append(frame.exif)
    lay = plan_layout([p.shape[1] / p.shape[0] for p in photos], inp.rows,
                      signature is not None)
    px = inp.long_side / max(lay.width, lay.height)
    enlarged = []
    for k, row in enumerate(lay.rows):
        params = EditParams(film=FilmParams(stock=stocks[k], strength=inp.strength,
                                            grain=inp.grain, halation=inp.halation))
        for i in row:
            _, _, w = lay.frames[i]
            size = (max(1, round(w * px)), max(1, round(FRAME_H * px)))
            if size[1] > photos[i].shape[0] + 1:
                enlarged.append(inp.files[i])
            img = cv2.resize(photos[i], size, interpolation=cv2.INTER_AREA
                             if size[1] < photos[i].shape[0] else cv2.INTER_CUBIC)
            photos[i] = render(np.maximum(img, 0), params, meta=metas[i])
    prints = [(inp.edge_text if inp.edge_text is not None else edge_print(s)[0],
               edge_print(s)[1]) for s in stocks]
    sheet = draw_strips(photos, lay, px, prints, inp.first_number,
                        BACKGROUNDS[inp.background], signature, inp.signature_at)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() in (".tif", ".tiff"):
        write_tiff16(sheet, out)
    else:
        write_preview(sheet, out, max_side=max(sheet.shape[:2]), quality=inp.quality, icc=True)
    res: dict[str, Any] = {
        "output_path": str(out), "size": [sheet.shape[1], sheet.shape[0]],
        "strips": [{"stock": stocks[k], "edge_text": prints[k][0],
                    "files": [inp.files[i] for i in row]} for k, row in enumerate(lay.rows)]}
    notes = []
    if len({length for _, _, length in lay.strips}) > 1 and len(inp.files) % len(order) == 0:
        notes.append("the strips differ in length: share wide and upright photos evenly "
                     "between them (order of files) to make them match")
    if enlarged:
        notes += [f"enlarged beyond their own size: {', '.join(enlarged)}; a smaller "
                        "long_side keeps them sharp"]
    if notes:
        res["notes"] = notes
    return res
