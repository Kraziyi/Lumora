"""The night-sets decision: what every frame of an evening is for.

A Milky Way landscape is shot in pieces: a run of sky frames (tracked, or short enough to
stack on the stars), the land on its own with several exposures and focus distances, dark
frames and flats. The model sees a contact sheet and one line per frame (settings, time,
brightness, detail, stars) and sorts them. The rule goes by the same numbers:

- darks: black, with the exposure time and ISO of photos that are not black;
- flats: evenly bright, no detail, no stars;
- sky: the largest run of equal settings that shows stars;
- foreground: the other photos. Equal exposures in which the focus travels are different
  focus positions, otherwise repeats against noise.

File names are never sent; a folder or file called "dark" or "flat" is passed on as a hint.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

BLACK = 0.02  # linear level below which a frame shows nothing
PLAIN = 0.03  # structure below which a frame shows nothing but light
MIN_STARS = 15
STAR = 0.01  # above its surroundings, linear: fainter peaks are noise in a dark's glow
TRAVEL = 0.15  # share of the land that trades sharpness: the focus was moved
PHOTO_SUFFIXES = (".tif", ".tiff", ".jpg", ".jpeg", ".png", ".heic", ".heif")
_WORDS = {"dark": r"darks?|暗场|暗電流|暗電場", "flat": r"flats?|平场|平場",
          "other": r"bias(?:es)?|offsets?|偏置"}


class NightFrame(BaseModel):
    index: int
    taken_s: float | None = Field(None, description="Seconds after the first frame")
    exposure_s: float | None = None
    iso: float | None = None
    f_number: float | None = None
    focal_length: float | None = None
    raw: bool = False
    level: float = Field(..., description="Typical brightness, linear, 1 = clipped")
    structure: float = Field(..., description="Contrast of what is in the picture, noise left "
                             "out; near 0 = nothing but even light or black")
    stars: int = 0
    elongation: float = Field(0.0, description="1 = round stars, higher = trails")
    hint: str | None = Field(None, description="What its folder or file name says")

    def settings(self) -> str:
        return f"{self.exposure_s or 0:g}s ISO{self.iso or 0:g} f/{self.f_number or 0:g}"

    def light(self) -> float:
        """Exposure in stops, up to a constant."""
        t, iso, n = self.exposure_s or 1.0, self.iso or 100.0, self.f_number or 1.0
        return round(6 * float(np.log2(t * iso / n**2))) / 6


class NightSetsRequest(BaseModel):
    frames: list[NightFrame]
    focus_travel: dict[str, float] = Field({}, description="Per settings used more than once "
                                           "outside the sky run: share of the picture in which "
                                           "sharpness moves from frame to frame")
    shown: list[int] = Field([], description="Frames on the contact sheet")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


def expand(items: Sequence[int | str]) -> list[int]:
    """[3, "5-7"] -> [3, 5, 6, 7]"""
    out: list[int] = []
    for v in items:
        if isinstance(v, int):
            out.append(v)
            continue
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", v)
        if not m:
            raise TaskError(f"frames are numbers or ranges like \"4-20\", not {v!r}")
        a, b = int(m[1]), int(m[2] or m[1])
        if b < a or b - a > 5000:
            raise TaskError(f"not a range of frames: {v!r}")
        out += range(a, b + 1)
    return out


class NightSetsPlan(BaseModel):
    sky: list[int | str] = Field(..., description='Frames to stack on the stars, e.g. ["0-39"]')
    foreground: list[list[int | str]] = Field(
        [], description="The land: one list per focus position. Different exposures in a list "
                        "are merged (HDR), equal ones averaged. Empty: the land comes from the "
                        "sky frames")
    darks: list[int | str] = []
    flats: list[int | str] = []
    reason: str = ""

    def numbers(self) -> dict[str, Any]:
        return {"sky": expand(self.sky), "foreground": [expand(p) for p in self.foreground],
                "darks": expand(self.darks), "flats": expand(self.flats)}


SYSTEM = """You sort the frames of one evening at one place for a Milky Way landscape.
Image 0 is a contact sheet (each frame stretched on its own, labelled with its index; long
runs are sampled). Per frame: taken_s, exposure settings, level (brightness), structure (near
0: even light or black), stars, elongation (1 = round), hint (what its folder is called).
focus_travel: for equal settings used more than once, how much of the land changes sharpness
between them (above about 0.15 the focus was moved).
Decide:
- sky: the frames to stack on the stars: same settings, round or nearly round stars, usually
  the longest run. Leave out test shots, clouds, passing lights only if the whole frame is lost
  (bad frames are also rejected later).
- foreground: the frames for the land: often after or before the sky, lower ISO, longer, stars
  trailed. One list per focus position; each list holds that position's exposures. Leave
  test shots and other views out. Empty when there are none: the land then comes from the sky
  frames.
- darks: lens cap on, black, same exposure time and ISO as the photos.
- flats: an evenly lit surface. Bias frames are not needed; leave them out.
Every frame at most once; "a-b" is a range.
Answer with one JSON object only:
{"sky": ["0-39"], "foreground": [[40, 41, 42], [43, 44, 45]], "darks": ["46-60"],
 "flats": ["61-80"], "reason": str}"""


class NightSetsTask(AITask[NightSetsRequest, NightSetsPlan]):
    name = "night_sets"
    output = NightSetsPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: NightSetsRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.frames)} frames; the contact sheet shows {req.shown}.",
                 "focus_travel: " + json.dumps(req.focus_travel)]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        lines += [json.dumps(f.model_dump(exclude_none=True)) for f in req.frames]
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: NightSetsRequest, out: NightSetsPlan) -> None:
        got = out.numbers()
        every = [*got["sky"], *got["darks"], *got["flats"],
                 *(i for p in got["foreground"] for i in p)]
        bad = sorted({i for i in every if not 0 <= i < len(req.frames)})
        if bad:
            raise TaskError(f"there is no frame {bad[-1]} (frames 0..{len(req.frames) - 1})")
        twice = sorted({i for i in every if every.count(i) > 1})
        if twice:
            raise TaskError(f"frame {twice[0]} is used twice")
        if len(got["sky"]) < 2:
            raise TaskError("at least 2 sky frames are needed")
        if any(not p for p in got["foreground"]):
            raise TaskError("a foreground position without frames")

    def fallback(self, req: NightSetsRequest) -> NightSetsPlan:
        fr = req.frames
        flats = [f for f in fr if f.hint != "other" and _is_flat(f)]
        black = [f for f in fr if f.level < BLACK and f.structure < PLAIN
                 and (f.stars < MIN_STARS or f.hint == "dark")]
        seen = [f for f in fr if f not in flats and f not in black and f.hint != "other"]
        used = {(f.exposure_s, f.iso) for f in seen}
        darks = [f for f in black if f.hint == "dark" or (f.hint is None and (f.exposure_s, f.iso)
                                                         in used)]
        photos = [f for f in fr if f in seen or (f in black and f not in darks
                                                 and f.hint is None)]
        sky = _sky_run(photos)
        rest = [f for f in photos if f not in sky]
        if sky:  # focusing aids: far more sensitive and shorter than the sky frames
            rest = [f for f in rest if not (
                f.iso and sky[0].iso and f.iso >= 2 * sky[0].iso
                and (f.exposure_s or 0) < 0.5 * (sky[0].exposure_s or 0))]
        else:  # nothing shows stars: stack what there is most of
            sky, rest = photos, []
        ground = _positions(rest, req.focus_travel)
        return NightSetsPlan(
            sky=[f.index for f in sky], foreground=[[f.index for f in p] for p in ground],
            darks=[f.index for f in darks], flats=[f.index for f in flats],
            reason=f"rule: {len(sky)} sky frames, {len(ground)} focus position(s) for the land, "
                   f"{len(darks)} darks, {len(flats)} flats")

    def confidence(self, req: NightSetsRequest, out: NightSetsPlan) -> float:
        got = out.numbers()
        fr, ground = req.frames, got["foreground"]
        if len(got["sky"]) < 3 or np.median([fr[i].stars for i in got["sky"]]) < MIN_STARS:
            return 0.3
        if not ground:
            return 0.5
        sets = [sorted(fr[i].light() for i in p) for p in ground]
        placed = {*got["sky"], *got["darks"], *got["flats"], *(i for p in ground for i in p)}
        if any(s != sets[0] for s in sets) or len(placed) < len(fr):
            return 0.5
        return 0.85

    def dump(self, req: NightSetsRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> NightSetsRequest:
        return NightSetsRequest.model_validate({**data, "thumbnails": images})


NIGHT_SETS_TASK = register_task(NightSetsTask())


def _is_flat(f: NightFrame) -> bool:
    even = f.level >= 0.05 and f.structure < PLAIN and f.stars < MIN_STARS
    return even or (f.hint == "flat" and f.level >= 0.05 and f.structure < 3 * PLAIN)


def _sky_run(photos: Sequence[NightFrame]) -> list[NightFrame]:
    """All frames with the settings most often used on stars, and stars like the rest of them
    (the land shot with the same settings, tracker off, has trails)."""
    runs: dict[str, list[NightFrame]] = {}
    for f in photos:
        runs.setdefault(f.settings(), []).append(f)
    best = max(runs.values(), key=lambda r: sum(f.stars >= MIN_STARS for f in r), default=[])
    starry = [f for f in best if f.stars >= MIN_STARS]
    if len(starry) < 2:
        return []
    typical = float(np.median([f.elongation for f in starry]))
    return [f for f in best if f.stars < MIN_STARS or f.elongation <= max(2.0 * typical, 2.0)]


def _positions(rest: Sequence[NightFrame], travel: dict[str, float]) -> list[list[NightFrame]]:
    """Frames of the land by focus position, in shooting order. The n-th frame of every
    exposure belongs to the n-th position, whether each position was bracketed or each exposure
    shot through all positions."""
    if not rest:
        return []
    if max((travel.get(f.settings(), 0.0) for f in rest), default=0.0) < TRAVEL:
        return [list(rest)]
    count: dict[float, int] = {}
    out: list[list[NightFrame]] = []
    for f in rest:
        k = count.get(f.light(), 0)
        count[f.light()] = k + 1
        if k == len(out):
            out.append([])
        out[k].append(f)
    return out


# ---- measuring -------------------------------------------------------------------------------

def find_files(files: Sequence[str | Path]) -> list[Path]:
    """The photos among `files`, folders searched with their subfolders. A JPEG beside a RAW
    of the same name is the same picture and left out."""
    from lumora.core.raw import is_raw
    from lumora.core.state import FOLDER_STATE

    out: list[Path] = []
    for f in map(Path, files):
        if not f.exists():
            raise ValueError(f"files not found: {f}")
        if f.is_file():
            out.append(f)
            continue
        inside = sorted(p for p in f.rglob("*") if p.is_file() and not any(
            part.startswith(".") or part.endswith(".steps") or part == FOLDER_STATE
            for part in p.relative_to(f).parts))
        raws = {p.with_suffix("") for p in inside if is_raw(p)}
        out += [p for p in inside if is_raw(p) or (p.suffix.lower() in PHOTO_SUFFIXES
                                                  and p.with_suffix("") not in raws)]
    return list(dict.fromkeys(out))


def _hint(path: Path) -> str | None:
    for text in (path.parent.name.lower(), path.stem.lower()):
        for kind, words in _WORDS.items():
            if re.search(rf"(?<![a-z])(?:{words})(?![a-z])", text):
                return kind
    return None


def _structure(y: np.ndarray) -> float:
    """Contrast of details between about 2 and 10 % of the picture's size, against its
    brightness: not noise, not hot pixels, not dark corners."""
    import cv2

    side = max(y.shape)
    x = cv2.medianBlur(y.astype(np.float32), 5)
    fine, coarse = (cv2.GaussianBlur(x, (0, 0), s * side) for s in (0.004, 0.03))
    return float(np.std(fine - coarse) / max(float(np.median(coarse)), BLACK))


def read_night(files: Sequence[Path]) -> tuple[list[Path], list[NightFrame], list[np.ndarray],
                                               dict[str, float]]:
    """(files in shooting order, measurements, small pictures, focus travel per settings)."""
    from lumora.core.color import luminance
    from lumora.core.frames import downscale
    from lumora.core.raw import load
    from lumora.multi.astro_stack import detect_stars, star_quality

    rows = []
    for order, f in enumerate(files):
        fr = load(f, half_size=True)
        small = downscale(fr.data, 1024)
        rows.append((fr.exif.get("captured_at"), order, f, fr.exif, small))
    if all(r[0] for r in rows):
        rows.sort(key=lambda r: (r[0], r[1]))
    start = rows[0][0]
    infos = []
    for i, (when, _, f, exif, small) in enumerate(rows):
        y = luminance(small)
        # a star shows in all three colours, a hot pixel only in one
        neutral = np.maximum(small.min(axis=2), 0)
        q = star_quality(neutral)
        stars = detect_stars(neutral)
        infos.append(NightFrame(
            index=i, taken_s=(when - start).total_seconds() if when and start else None,
            exposure_s=exif.get("exposure_time"), iso=exif.get("iso"),
            f_number=exif.get("f_number"), focal_length=exif.get("focal_length"),
            raw=bool(exif.get("raw")), level=round(float(np.median(y)), 5),
            structure=round(_structure(y), 4), stars=int((stars[:, 2] >= STAR).sum()),
            elongation=q["elongation"], hint=_hint(f)))
    smalls = [r[4] for r in rows]
    return [r[2] for r in rows], infos, smalls, _travel(infos, smalls)


def _land_detail(display_y: np.ndarray, land: np.ndarray, tiles: int = 12) -> np.ndarray:
    """Fine detail per tile over the land only: the sky's stars and trails are the same
    whatever the focus and would hide that it moved."""
    import cv2

    top = int(np.argmax(land.any(axis=1)))
    y, land = display_y[top:].astype(np.float32), land[top:]
    d = (cv2.GaussianBlur(y, (0, 0), 0.8) - cv2.GaussianBlur(y, (0, 0), 2.0)) ** 2 * land
    size = (tiles, tiles)
    share = cv2.resize(land, size, interpolation=cv2.INTER_AREA)
    return np.sqrt(cv2.resize(d, size, interpolation=cv2.INTER_AREA) / np.maximum(share, 0.05))


def _travel(infos: Sequence[NightFrame], smalls: Sequence[np.ndarray]) -> dict[str, float]:
    from lumora.ai.sky_join import find_sky
    from lumora.core.color import luminance
    from lumora.core.image import linear_to_srgb
    from lumora.ingest.grouping import _focus_travels

    sky = {f.index for f in _sky_run([f for f in infos if f.level >= BLACK or f.stars])}
    groups: dict[str, list[int]] = {}
    for f in infos:
        if f.index not in sky and f.structure >= PLAIN:
            groups.setdefault(f.settings(), []).append(f.index)
    out = {}
    for key, at in groups.items():
        if len(at) < 2:
            continue
        found, _ = find_sky(smalls[at[len(at) // 2]])
        land = np.ones(smalls[at[0]].shape[:2], np.float32) if found is None else (
            found < 0.5).astype(np.float32)
        if land.sum() < 100:
            continue
        shown = []
        for i in at:
            y = luminance(smalls[i])
            top = max(float(np.percentile(y[land > 0], 99)), 1e-6)
            shown.append(_land_detail(linear_to_srgb(np.clip(y / top, 0, 1)), land))
        out[key] = round(_focus_travels(shown), 2)
    return out


def build_night_sets_request(files: Sequence[Path], prompt: str | None = None
                             ) -> tuple[NightSetsRequest, list[Path]]:
    """Measure the frames and package them for a model; also returns them in shooting order,
    which is how the request numbers them."""
    from lumora.core.frames import contact_sheet, stretch

    if len(files) < 2:
        raise ValueError("give the photos of the evening (at least 2)")
    ordered, infos, smalls, travel = read_night(files)
    shape = max((s.shape for s in smalls), key=lambda s: sum(x.shape == s for x in smalls))
    odd = [p.name for p, s in zip(ordered, smalls, strict=True) if s.shape != shape]
    if odd:
        raise ValueError(f"{odd[0]} has another size than the other photos")
    # runs of equal settings are sampled, so that every short run is seen
    shown: list[int] = []
    runs: list[list[int]] = []
    for f in infos:
        if runs and infos[runs[-1][-1]].settings() == f.settings():
            runs[-1].append(f.index)
        else:
            runs.append([f.index])
    each = max(2, 30 // len(runs))
    for r in runs:
        shown += sorted({r[round(k * (len(r) - 1) / max(each - 1, 1))] for k in range(each)})
    shown = shown[:36]
    sheet, _ = contact_sheet([stretch(smalls[i]) for i in shown], [str(i) for i in shown],
                             max_tiles=len(shown))
    return NightSetsRequest(frames=infos, focus_travel=travel, shown=shown, prompt=prompt,
                            thumbnails=[sheet]), ordered
