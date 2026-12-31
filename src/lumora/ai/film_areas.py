"""Which areas of a film scan are really smooth, so that what varies in them is grain?

The tool proposes the smoothest area of each lightness (`lumora.filmdata.grain`). Numbers
cannot always tell thin cloud, mist or water from coarse grain; whoever looks can. The model
sees the frames with the areas marked, and every area with its contrast raised.

Rule fallback: keep areas whose slow variation fits grain, and leave out clipped ones.
"""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.filmdata.check import CLIPPED, FLAT
from lumora.filmdata.schema import About, VersionName

TEXTURE_GRAIN = 2.0  # slow over middle variation; grain alone stays below
SIDE = 1000
TILE = 160


class AreaInfo(BaseModel):
    id: int
    frame: int
    mean: list[float] = Field(description="R, G, B in the file, 0..1")
    texture: float = Field(description="Slow over middle variation: 1-1.5 is typical of grain")
    flat_blocks_pct: float
    clipped_pct: float


class FilmAreasRequest(BaseModel):
    um_per_px: float
    areas: list[AreaInfo]
    names_in_use: list[str] = Field([], description="Names in the film library, as a hint")
    images: list[bytes] = Field([], exclude=True, repr=False)


class FilmAreasPlan(BaseModel):
    keep: list[int] = Field(description="Ids of areas that are smooth; may be empty")
    reason: str = ""
    about: About | None = Field(None, description="What the roll looks like")
    name: VersionName | None = Field(None, description="Scene and light, in words of your own")
    confidence: float | None = Field(None, ge=0, le=1, description="That the grain of these "
                                     "areas is this roll's grain")


SYSTEM = """You choose where film grain is measured. Only an area that was perfectly smooth
in front of the camera shows grain and nothing else.
Image 0 shows the frames with numbered boxes. Image 1 shows each box and its surroundings
with the contrast raised; the box is the inner frame. Fine, even speckle is grain and is
what we want.
Keep: clear sky, a painted wall, a defocused background, an evenly lit card.
Leave out: cloud, mist with structure, water, snow or sand, skin, cloth, leaves; areas with
an edge, a scratch, a hair or dust; areas that are empty black or white; areas with square
blocks or smears (compression or noise reduction).
Best are two or more frames at each lightness, but never keep a doubtful area to get there.
Numbers per area: texture (1-1.5 is typical of grain, above 2 is suspicious),
flat_blocks_pct (compression), clipped_pct.
Then describe the roll for people and AIs who choose among several rolls of the same film:
- about.summary: what sets it apart (colour, contrast, how strong and how coarse the grain is).
  about.scenes: what the photos show, without places or names. about.light: the light in them,
  the most common first. Cast, contrast, colour
  and grain from the lists in the schema; "unknown" where the pictures do not show it.
- name: what the file is called, for an AI that looks for a reference and reads only names.
  name.scene: the main scene in 1-3 words, such as cherry-blossom; name.light: the main light in
  1-2 words, such as sunset. Your own plain English words, lowercase, joined by hyphens, 37
  characters in all. names_in_use shows names there are: use the same word for the same thing.
  No film, place, person, or name of the roll; details belong in about.
- Never say which film it is: that comes from the person or the film's edge, not from a look.
- confidence: 0-1 that this is the roll's own grain, with the weak points in `reason`. Few
  areas, one lightness, signs of sharpening or smearing lower it.
Answer with one JSON object only: {"keep": [int, ...], "reason": str, "about": {"summary": str,
"scenes": str, "light": str, "cast": str, "contrast": str, "colour": str, "grain": str},
"name": {"scene": str, "light": str}, "confidence": number}"""


class FilmAreasTask(AITask[FilmAreasRequest, FilmAreasPlan]):
    name = "film_grain"
    old_names = ("film_areas",)
    output = FilmAreasPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: FilmAreasRequest) -> tuple[str, list[bytes]]:
        return json.dumps(req.model_dump(mode="json")), list(req.images)

    def check(self, req: FilmAreasRequest, out: FilmAreasPlan) -> None:
        unknown = sorted(set(out.keep) - {a.id for a in req.areas})
        if unknown:
            raise TaskError(f"no such area: {unknown}")
        if len(set(out.keep)) != len(out.keep):
            raise TaskError("an area is listed twice")

    def fallback(self, req: FilmAreasRequest) -> FilmAreasPlan:
        keep = [a.id for a in req.areas if a.texture <= TEXTURE_GRAIN
                and a.clipped_pct <= CLIPPED * 100 and a.flat_blocks_pct <= FLAT * 100]
        return FilmAreasPlan(keep=keep, reason="rule: slow variation no larger than grain "
                                               "leaves, not clipped, not compressed flat")

    def confidence(self, req: FilmAreasRequest, out: FilmAreasPlan) -> float:
        """A rule cannot see what is in the picture."""
        return 0.4

    def dump(self, req: FilmAreasRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.images)

    def load(self, data: dict[str, Any], images: list[bytes]) -> FilmAreasRequest:
        return FilmAreasRequest.model_validate({**data, "images": images})


FILM_AREAS_TASK = register_task(FilmAreasTask())


def _bytes(v: np.ndarray) -> np.ndarray:
    return (np.clip(v, 0, 1) * 255).round().astype(np.uint8)


def _label(img: np.ndarray, text: str, x: int, y: int) -> None:
    for colour, width in (((0, 0, 0), 4), ((255, 255, 0), 1)):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, width, cv2.LINE_AA)


def _grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = -(-len(tiles) // cols)
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, t in enumerate(tiles):
        sheet[i // cols * h:(i // cols + 1) * h, i % cols * w:(i % cols + 1) * w] = t
    return sheet


def _jpeg(img: np.ndarray) -> bytes:
    side = max(img.shape[:2])
    if side > SIDE:
        k = SIDE / side
        img = cv2.resize(img, (max(1, int(img.shape[1] * k)), max(1, int(img.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def view(values: np.ndarray, linear: bool) -> np.ndarray:
    """Something to look at: linear scans and negatives are stretched, others left alone."""
    if not linear:
        return values
    lo, hi = np.percentile(values[::4, ::4], [0.5, 99.5], axis=(0, 1))
    return np.clip((values - lo) / np.maximum(hi - lo, 1e-6), 0, 1) ** (1 / 2.2)


class Sheets:
    """Builds both images frame by frame, so only one scan is in memory at a time."""

    def __init__(self, frames: int) -> None:
        self.cols = int(np.ceil(np.sqrt(frames)))
        self.cell = SIDE // self.cols
        self.frames: list[np.ndarray] = []
        self.tiles: list[np.ndarray] = []

    def add(self, values: np.ndarray, linear: bool, areas: list[tuple[int, Any]]) -> None:
        h, w = values.shape[:2]
        k = self.cell / max(h, w)
        small = cv2.resize(values, (max(1, int(w * k)), max(1, int(h * k))),
                           interpolation=cv2.INTER_AREA)
        pic = _bytes(view(small, linear)).copy()
        for i, a in areas:
            p0, p1 = (int(a.x * k), int(a.y * k)), (int((a.x + a.size) * k),
                                                  int((a.y + a.size) * k))
            cv2.rectangle(pic, p0, p1, (255, 0, 0), 2)
            _label(pic, str(i), p0[0] + 3, max(p0[1] + 18, 18))
            self.tiles.append(self._tile(values, i, a))
        cell = np.zeros((self.cell, self.cell, 3), np.uint8)
        cell[:pic.shape[0], :pic.shape[1]] = pic
        self.frames.append(cell)

    @staticmethod
    def _tile(values: np.ndarray, i: int, a: Any) -> np.ndarray:
        h, w = values.shape[:2]
        m = a.size // 2
        y0, x0 = max(0, a.y - m), max(0, a.x - m)
        cut = values[y0:min(h, a.y + a.size + m), x0:min(w, a.x + a.size + m)]
        mean = np.asarray(a.mean, np.float32)
        inner = values[a.y:a.y + a.size, a.x:a.x + a.size]
        gain = 0.12 / max(float(inner.std((0, 1)).mean()), 1e-5)
        k = TILE / max(cut.shape[:2])
        cut = cv2.resize(cut, (max(1, int(cut.shape[1] * k)), max(1, int(cut.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
        pic = _bytes((cut - mean) * gain * 1.5 + 0.5).copy()
        p0 = (int((a.x - x0) * k), int((a.y - y0) * k))
        cv2.rectangle(pic, p0, (int(p0[0] + a.size * k), int(p0[1] + a.size * k)), (255, 0, 0), 1)
        tile = np.zeros((TILE, TILE, 3), np.uint8)
        tile[:pic.shape[0], :pic.shape[1]] = pic
        _label(tile, str(i), 4, 18)
        return tile

    def images(self) -> list[bytes]:
        out = [_jpeg(_grid(self.frames, self.cols))]
        if self.tiles:
            out.append(_jpeg(_grid(self.tiles, min(6, len(self.tiles)))))
        return out


def build_film_areas_request(areas: list[Any], um_per_px: float,
                             images: list[bytes],
                             names_in_use: list[str] | None = None) -> FilmAreasRequest:
    return FilmAreasRequest(um_per_px=um_per_px, images=images,
                            names_in_use=names_in_use or [], areas=[
        AreaInfo(id=i, frame=a.frame, mean=[round(v, 3) for v in a.mean],
                 texture=round(a.texture, 2), flat_blocks_pct=round(a.flat_blocks * 100, 1),
                 clipped_pct=round(a.clipped * 100, 1)) for i, a in enumerate(areas)])
