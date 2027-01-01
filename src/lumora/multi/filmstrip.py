"""Photos as they lie on strips of 35 mm film: one length of film per strip, the pictures one
after the other, holes and edge print running through.

Everything is placed in millimetres of film (ISO 1007). What a film prints on its edge is data
(`lumora/library/film_edge/`). The small irregularities (where the camera's gate sits, its soft
edge and round corners, the film's play from frame to frame, print that varies a little) are
the amounts NegativeConverter measured on scans of real strips (`naturalFilm.js`, MIT, Copyright
(c) 2025 lex; docs/licenses.md); the same film and numbers always give the same strip.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lumora.core.color import srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.library import Entry, Library
from lumora.multi import film_letters

FILM_H = 34.98
PERF_PITCH, PERF_W, PERF_H, PERF_EDGE, PERF_R = 4.75, 1.98, 2.80, 2.00, 0.5
SLOT = 8 * PERF_PITCH  # the print repeats every eight holes, a full frame
# A camera exposes a little more than 36 x 24 mm
FRAMES: dict[str, tuple[float, float, float]] = {  # width, height, advance along the film
    "full": (36.3, 24.2, SLOT), "half": (18.0, 24.0, SLOT / 2)}
END = 5.0  # film that runs on beyond the first and the last picture
GAP, MARGIN = 4.0, 4.0
SIGNATURE_H, SIGNATURE_ROOM = 4.0, {False: 5.2, True: 8.0}  # by upright: added below
TABLE = (251, 252, 252)  # the light behind the film, sRGB 0..255
# On a light table no part of the film is black: light from the holes and from beside the film
# spills over it. Share of the light that lands beside it, and how far (sigma, mm), fitted to
# the fall from the edge of a strip inwards in a photo of Velvia 50 on a light panel.
SPILL = ((0.065, 0.8), (0.032, 2.2), (0.012, 5.0))
SPILL_ON_PICTURE = 0.35  # the pictures are what one looks at: they keep their shadows
PRINT_BLUR = 0.032  # mm


class Lines(BaseModel):
    """A coloured line along both rows of holes, on for part of every `period` holes."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    offset_mm: float = Field(description="From the middle of the holes towards the picture")
    width_mm: float
    colour: str
    period: float
    on: tuple[float, float]


class EdgeFilm(BaseModel):
    """What one film prints, and where its colour and grain come from."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(description="As printed on the edge")
    other_name: str = Field("", description="Printed instead on every other frame")
    other_name_on: Literal["odd", "even"] = "odd"
    anchor: float | None = None
    code: tuple[int, int] | None = Field(None, description="DX number, for the bar code")
    emulsion: str = ""
    lines: tuple[Lines, ...] = ()
    base: str = Field("", pattern="^(#[0-9a-f]{6})?$", description="Where it differs: Edge.base")
    look: str = Field("", description="Film of the film library whose measured colour fits; "
                                      "without it the film's own, if the library has it")
    stock: str = Field("", description="Look by eye (film_stock), where none is measured")
    grain: str = Field("", description="As FilmParams.grain_film")


class Mark(BaseModel):
    """One thing on the edge beside every frame (or every so many)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["number", "half_number", "name", "label", "emulsion", "bar_code", "arrow",
                  "outline_arrow", "triangle"]
    edge: Literal["top", "bottom"]
    at: float = Field(description="Holes from the frame number along the film")
    at_film: dict[str, float] = {}
    band: tuple[float, float] = Field((0, 0), description="mm in from the film's edge")
    letters: Literal["grotesk", "grid", "grid_chrome", "harman"] = "grid"
    stroke: float = 0.2
    digit_width: float | None = Field(None, description="Width of a 0, in capitals")
    letter_width: float = 1.0
    tracking: float = 0.2
    word_space: float = 0.6
    brand_gap: float | None = Field(None, description="Space beside the maker's name")
    suffix_scale: float = Field(1.0, description="Size from the hyphen on")
    words: str = ""
    part: tuple[int, ...] = Field((), description="Words [from, to) of the name")
    every: int = 1
    on_number: int = 0
    half: bool = False
    length_mm: float = 0
    shaft_mm: float = 0
    head_mm: float = 0
    heights: tuple[float, ...] = ()


class Edge(Entry):
    """How a printer of film sets the edge; `films` share it."""

    colour: str = Field(pattern="^#[0-9a-f]{6}$", description="Of the print in a positive")
    base: str = Field("#14130f", pattern="^#[0-9a-f]{6}$", description=(
        "Unexposed film as the eye sees it on a light table, away from holes and edges"))
    anchor: float = Field(description="Holes from a frame's first hole to its number")
    lamp_mm: float = Field(0, description="Letters made of lamps this size; 0 = smooth")
    code_module_mm: float = 0.405
    code_row_mm: float = 1.08
    films: dict[str, EdgeFilm]
    marks: tuple[Mark, ...]

    @model_validator(mode="after")
    def _printable(self) -> Edge:
        for m in self.marks:
            have = film_letters.SETS[m.letters]
            for f in self.films.values():
                for c in _spell(m.letters, {"name": f.name + f.other_name, "label": m.words,
                                            "emulsion": f.emulsion}.get(m.kind, "")):
                    if c != " " and c not in have:
                        raise ValueError(f"no letter {c!r} in {m.letters}")
            if m.kind == "bar_code" and not all(f.code for f in self.films.values()):
                raise ValueError("a bar code needs the code of every film")
        return self


EDGES = Library("film_edge", Edge, "film edge")


def find_edge(name: str) -> tuple[str, Edge]:
    """The film a name means (`lumora.filmdata.names`) and the layout of its edge."""
    from lumora.filmdata.names import find_film

    have = {f: e for e in EDGES.values() for f in e.films}
    found = [name] if name in have else find_film(name)
    if len(found) > 1:
        raise ValueError(f"{name!r} may be {' or '.join(found)}; say which one")
    if not found or found[0] not in have:
        raise ValueError(f"no edge print for {name!r}; there is one for {', '.join(sorted(have))}")
    return found[0], have[found[0]]


def split_rows(n: int, rows: int) -> list[list[int]]:
    """Photo numbers per strip, in order: strips as even as possible, longer ones first."""
    rows = min(rows, n)
    size, extra = divmod(n, rows)
    out, at = [], 0
    for r in range(rows):
        k = size + (r < extra)
        out.append(list(range(at, at + k)))
        at += k
    return out


def crop_to(img: np.ndarray, aspect: float, at: Sequence[float] = (0.5, 0.5)) -> np.ndarray:
    """The largest cut of this shape (w / h) round a point (shares of width and height)."""
    h, w = img.shape[:2]
    cw, ch = min(w, max(1, round(h * aspect))), min(h, max(1, round(w / aspect)))
    x = min(max(round(at[0] * w - cw / 2), 0), w - cw)
    y = min(max(round(at[1] * h - ch / 2), 0), h - ch)
    return img[y:y + ch, x:x + cw]


def strip_length(count: int, frame: str = "full") -> float:
    width, _, step = FRAMES[frame]
    return (count - 1) * step + width + 2 * END


def sheet_scale(counts: Sequence[int], long_side: int, frame: str, upright: bool,
                signature: bool) -> float:
    """Pixels per mm of film for a sheet with this long side."""
    along = strip_length(max(counts), frame)
    across = len(counts) * FILM_H + (len(counts) - 1) * GAP + 2 * MARGIN
    size = [across, along] if upright else [along, across]
    size[1] += SIGNATURE_ROOM[upright] if signature else 0
    return long_side / max(size)


def _colour(srgb: Sequence[float] | str) -> np.ndarray:
    if isinstance(srgb, str):
        srgb = [int(srgb[i:i + 2], 16) for i in (1, 3, 5)]
    return srgb_to_work(srgb_to_linear(np.asarray(srgb, np.float32)[None, None] / 255)
                        ).astype(np.float32)[0, 0]


def _spell(letters: str, text: str) -> str:
    return text.replace("III", "Ⅲ") if letters != "grotesk" else text


def code_blocks(product: int, generation: int, number: int, half: bool
                ) -> list[tuple[int, int]]:
    """The DX bar code of one frame (ISO 1007): (column, row) of its dark blocks. Row 0 is the
    clock towards the picture, row 1 the data at the film's edge."""
    number = min(max(number, 0), 63)
    data = [*(product >> b & 1 for b in range(6, -1, -1)), 0,
            *(generation >> b & 1 for b in range(3, -1, -1)),
            *(number >> b & 1 for b in range(5, -1, -1)), int(half), 0]
    data.append(sum(data) % 2)
    clock = [*range(5), *range(6, 31, 2), 29]
    return [*((c, 0) for c in clock), *((c, 1) for c in (0, 2, 4)),
            *((6 + i, 1) for i, b in enumerate(data) if b), (28, 1), (30, 1)]


def _wave(rng: np.random.Generator, n: int, px: float) -> np.ndarray:
    """Unevenness along an edge, mm: a long wave and a short one."""
    out = np.zeros(n, np.float32)
    for amount, period in ((0.011, 5.0), (0.004, 0.35)):
        knots = rng.uniform(-amount, amount, int(n / px / period) + 3)
        out += np.interp(np.arange(n) / px / period, np.arange(len(knots)), knots)
    return out


class _Film:
    """One strip lying on its long side, film's start left. Lengths in mm."""

    def __init__(self, film: str, edge: Edge, count: int, first: int, px: float, frame: str):
        self.edge, self.film, self.print = edge, film, edge.films[film]
        self.px, self.frame, self.first = px, frame, first
        self.size = (round(FILM_H * px), round(strip_length(count, frame) * px))
        self.rng = rng = np.random.default_rng(zlib.crc32(f"{film}/{first}".encode()))
        # this camera and this roll: the gate against the holes, the print against the holes
        self.phase, self.lift = rng.uniform(-0.3, 0.3), rng.uniform(-0.15, 0.15)
        self.print_x, self.print_y = rng.uniform(-0.25, 0.25), rng.uniform(-0.04, 0.04)
        width = FRAMES["full"][0] if frame == "full" else 2 * FRAMES["half"][2]
        self.hole0 = END + (width - 7 * PERF_PITCH - PERF_W) / 2 + self.phase
        # a stream of its own: the strip is the same at every size
        noise = np.random.default_rng(1).normal(0, 0.10, self.size).astype(np.float32)
        self.base = _colour(self.print.base or edge.base)
        self.veil = np.ones(self.size, np.float32)  # how much spilled light shows
        self.img = self.base * (1 + cv2.GaussianBlur(noise, (0, 0), 0.7)[..., None])

    def block(self, mask: np.ndarray, x: float, y: float, w: float, h: float) -> None:
        """A rectangle on `mask` with exact coverage at its sides."""
        def cover(a, b, n):
            at = np.arange(n)
            return np.clip(np.minimum(at + 1, b * self.px) - np.maximum(at, a * self.px), 0, 1)

        x0, x1 = (min(max(int(v * self.px) + d, 0), mask.shape[1])
                  for v, d in ((x, -1), (x + w, 2)))
        if x1 > x0:
            a = np.outer(cover(y, y + h, mask.shape[0]),
                         cover(x - x0 / self.px, x + w - x0 / self.px, x1 - x0))
            mask[:, x0:x1] = np.minimum(mask[:, x0:x1] + a, 1)  # no seam between neighbours

    def stamp(self, mask: np.ndarray, ink: np.ndarray, x: float, y: float) -> None:
        x0, y0 = round(x * self.px), round(y * self.px)
        a, b = max(x0, 0), min(x0 + ink.shape[1], mask.shape[1])
        c, d = max(y0, 0), min(y0 + ink.shape[0], mask.shape[0])
        if b > a and d > c:
            part = mask[c:d, a:b]
            np.maximum(part, ink[c - y0:d - y0, a - x0:b - x0], out=part)

    def lamps(self, high: float) -> int:
        """Steps over the height of a letter; odd, so that it has a middle."""
        return max(7, round(high / self.edge.lamp_mm) // 2 * 2 + 1) if self.edge.lamp_mm else 0

    def text(self, mask: np.ndarray, m: Mark, text: str, x: float, top: float) -> None:
        cap = m.band[1] - m.band[0]
        text = _spell(m.letters, text)
        zero = film_letters.advance(m.letters, "0")
        words = text.split(" ")
        small = text.find("-") if m.suffix_scale != 1 else -1
        for i, c in enumerate(text):
            if c == " ":
                # Kodak sets its name further from the rest than the other words
                beside = m.brand_gap is not None and (
                    (words[0] == "KODAK" and i == text.find(" "))
                    or (words[-1] == "KODAK" and i == text.rfind(" ")))
                x += ((m.brand_gap if beside else m.word_space) - m.tracking) * cap
                continue
            size = m.suffix_scale if 0 <= small <= i else 1.0
            widen = (m.digit_width or zero) / zero if c.isdigit() else m.letter_width
            dots = self.lamps(cap * size)
            ink = film_letters.draw(m.letters, c, cap * size * self.px, m.stroke, widen, dots)
            self.stamp(mask, ink, x, top + cap * (1 - size))
            x += (film_letters.advance(m.letters, c) * widen + m.tracking) * cap * size

    def mark(self, mask: np.ndarray, m: Mark, x: float, number: int) -> None:
        near, far = m.band
        top = (near if m.edge == "top" else FILM_H - far) + self.print_y
        top, high = min(max(top, 0), FILM_H - (far - near)), far - near
        if m.kind in ("number", "half_number"):
            if number >= 0:
                self.text(mask, m, f"{number}{'A' * (m.kind == 'half_number')}", x, top)
        elif m.kind == "name":
            odd = number % 2 == 1
            other = self.print.other_name and odd == (self.print.other_name_on == "odd")
            name = self.print.other_name if other else self.print.name
            words = name.split(" ")
            part = slice(m.part[0], m.part[1] if len(m.part) > 1 else None) if m.part \
                else slice(None)
            self.text(mask, m, " ".join(words[part]), x, top)
        elif m.kind == "label":
            self.text(mask, m, m.words, x, top)
        elif m.kind == "emulsion":
            self.text(mask, m, self.print.emulsion, x, top)
        elif m.kind == "bar_code" and number >= 0:
            step, row = self.edge.code_module_mm, self.edge.code_row_mm
            for col, r in code_blocks(*self.print.code, number, m.half):
                self.block(mask, x + col * step, FILM_H - (2 - r) * row, step * 1.02, row)
        elif m.kind == "arrow":
            self.block(mask, x, top + (high - m.shaft_mm) / 2, m.length_mm - 0.9 * m.head_mm,
                       m.shaft_mm)
            self.wedge(mask, x + m.length_mm - m.head_mm, top, m.head_mm, high)
        elif m.kind == "triangle":
            step = m.length_mm / max(1, len(m.heights))
            for i, f in enumerate(m.heights):
                self.block(mask, x + i * step, top + high * (1 - f) / 2, step, high * f)
        elif m.kind == "outline_arrow":
            dots = self.lamps(high)
            self.stamp(mask, film_letters.draw(m.letters, film_letters.ARROW, high * self.px,
                                               m.stroke, m.length_mm / high, dots), x, top)

    def wedge(self, mask, x, y, w, h) -> None:
        nx, ny = max(1, round(w * self.px)), max(1, round(h * self.px))
        u = (np.arange(nx) + 0.5) / nx
        v = np.abs((np.arange(ny) + 0.5) / ny * 2 - 1)
        ink = np.clip((1 - u[None] - v[:, None]) * ny / 2 + 0.5, 0, 1).astype(np.float32)
        self.stamp(mask, ink, x, y)

    def mottle(self, mm: float, amount: float) -> np.ndarray:
        """Unevenness in spots of about this size, `amount` up and down."""
        h, w = self.size
        n = (int(h / self.px / mm) + 3, int(w / self.px / mm) + 3)
        spots = np.random.default_rng(2).uniform(-amount, amount, n).astype(np.float32)
        y, x = ((np.arange(k, dtype=np.float32) + 0.5) / self.px / mm for k in (h, w))
        return 1 + cv2.remap(spots, *np.meshgrid(x, y), cv2.INTER_LINEAR)

    def edge_print(self) -> None:
        h, w = self.size
        deep = round((PERF_EDGE + PERF_H + 0.5) * self.px)
        mask = np.zeros((h, w), np.float32)
        lines: dict[str, np.ndarray] = {}
        anchor = self.edge.anchor if self.print.anchor is None else self.print.anchor
        for k in range(-2, int(w / self.px / SLOT) + 2):
            x = self.hole0 + k * SLOT + anchor * PERF_PITCH + self.print_x
            number = self.first + k
            for m in self.edge.marks:
                if number % m.every == m.on_number:
                    at = m.at_film.get(self.film, m.at)
                    self.mark(mask, m, x + at * PERF_PITCH, number)
            for s in self.print.lines:
                on = lines.setdefault(s.colour, np.zeros((h, w), np.float32))
                middle = PERF_EDGE + PERF_H / 2 + s.offset_mm
                for i in range(round(8 / s.period)):
                    a, b = ((v + i * s.period) * PERF_PITCH + x for v in s.on)
                    for y in (middle, FILM_H - middle):
                        self.block(on, a, y - s.width_mm / 2, b - a, s.width_mm)
        # printed by light: soft sides where only the upper layers are exposed, so redder, and
        # an exposure that wanders a little along the roll
        knots = self.rng.uniform(0.9, 1.0, int(w / self.px / 25) + 3)
        even = np.interp(np.arange(w) / self.px / 25, np.arange(len(knots)), knots)
        # lamps and emulsion are not quite even inside a letter either
        speckle = self.mottle(0.16, 0.09)
        for on, ink in ((v, _colour(c)) for c, v in [*lines.items(), (self.edge.colour, mask)]):
            for rows in (slice(0, deep), slice(h - deep, h)):
                a = cv2.GaussianBlur(on[rows], (0, 0), PRINT_BLUR * self.px)
                a = a * (speckle[rows] * even * (1.0 if rows.start == 0 else 0.93))
                a = a[..., None].astype(np.float32)
                a = np.clip(a, 0, 1) ** np.array([1.2, 1.7, 2.3], np.float32)
                self.img[rows] += (ink - self.img[rows]) * a

    def picture(self, i: int, pic: np.ndarray) -> None:
        """One finished picture, in the working space, as the gate of the camera lets it
        through: soft sides that are not quite straight, round corners."""
        px = self.px
        width, high, step = FRAMES[self.frame]
        x = END + (step - width if self.frame == "half" else 0) / 2 + i * step \
            + self.rng.uniform(-0.2, 0.2) * (1 if self.frame == "full" else 0.5)
        y = (FILM_H - high) / 2 + self.lift + self.rng.uniform(-0.015, 0.015)
        h, w = pic.shape[:2]
        u, v = (np.arange(w) + 0.5) / px, (np.arange(h) + 0.5) / px
        left, right = (_wave(self.rng, h, px)[:, None] + 0.04 for _ in "lr")
        top, bottom = (_wave(self.rng, w, px)[None] + 0.04 for _ in "tb")
        a, b = u[None] - left, w / px - u[None] - right
        c, e = v[:, None] - top, h / px - v[:, None] - bottom
        d = np.minimum(np.minimum(a, b), np.minimum(c, e))
        r0 = self.rng.uniform(0.06, 0.26)
        for p, q in ((a, c), (b, c), (b, e), (a, e)):
            r = r0 + self.rng.uniform(-0.05, 0.05)
            near = (p < r) & (q < r)
            d = np.where(near, np.minimum(d, r - np.hypot(r - p, r - q)), d)
        t = np.clip((d / 0.022 + 1) / 2, 0, 1).astype(np.float32)[..., None]
        t = t * t * (3 - 2 * t)
        x0, y0 = round(x * px), round(y * px)
        part = self.img[y0:y0 + h, x0:x0 + w]
        t = t[:part.shape[0], :part.shape[1]]
        pic = np.maximum(pic[:part.shape[0], :part.shape[1]], 0.6 * self.base)
        part += (pic - part) * t
        self.veil[y0:y0 + h, x0:x0 + w] -= (1 - SPILL_ON_PICTURE) * t[..., 0]

    def holes(self, light: np.ndarray) -> None:
        """The light behind the film through its holes."""
        px = self.px
        pad = 2 + int(np.ceil(0.08 * px))
        n, m = (int(np.ceil(v * px)) + 2 * pad for v in (PERF_W, PERF_H))
        for k in range(-1 - int(self.hole0 / PERF_PITCH), int(self.size[1] / px / PERF_PITCH) + 1):
            for y in (PERF_EDGE, FILM_H - PERF_EDGE - PERF_H):
                x = self.hole0 + k * PERF_PITCH + self.rng.normal(0, 0.004)
                x0, y0 = int(np.floor(x * px)) - pad, int(np.floor(y * px)) - pad
                gx0, gy0 = np.meshgrid(np.arange(n) + 0.5 + x0 - (x + PERF_W / 2) * px,
                                       np.arange(m) + 0.5 + y0 - (y + PERF_H / 2) * px)
                gx = np.abs(gx0) - (PERF_W / 2 - PERF_R) * px
                gy = np.abs(gy0) - (PERF_H / 2 - PERF_R) * px
                d = np.hypot(np.maximum(gx, 0), np.maximum(gy, 0)) \
                    + np.minimum(np.maximum(gx, gy), 0) - PERF_R * px
                # the punch tears the film a little, and now and then leaves a nick
                turn = np.arctan2(gy0, gx0)
                for i in (2, 5, 9, 14):
                    size, at = self.rng.normal(0, 0.0015), self.rng.uniform(0, 6.3)
                    d = d + size * px * np.cos(i * turn + at)
                nick, side, up, long = self.rng.uniform(0, 1, 4)
                if nick < 0.08:
                    along = (gy0 / px - (up - 0.5) * 1.2) / (0.05 + 0.1 * long)
                    d = d - 0.05 * px * np.exp(-along ** 2) * (gx0 * (side - 0.5) > 0)
                a = np.clip(0.5 - d / max(1.0, 0.045 * px), 0, 1).astype(np.float32)
                p, q = max(0, -x0), min(n, self.size[1] - x0)
                if q > p:
                    part = self.img[y0:y0 + m, x0 + p:x0 + q]
                    part += (light - part) * a[:, p:q, None]


def picture_size(px: float, frame: str) -> tuple[int, int]:
    """Width and height in pixels of a picture on the film (along, across)."""
    return round(FRAMES[frame][0] * px), round(FRAMES[frame][1] * px)


def _spill(sheet: np.ndarray, veil: np.ndarray, px: float) -> None:
    """Adds the light that spills over the film from all that is bright round it."""
    small = max(1, int(px * SPILL[0][1] / 3))  # its blur is wide: a small copy will do
    h, w = sheet.shape[:2]
    tiny = cv2.resize(np.clip(sheet, 0, 1), (max(1, w // small), max(1, h // small)),
                      interpolation=cv2.INTER_AREA)
    light = sum(k * cv2.GaussianBlur(tiny, (0, 0), s * px * tiny.shape[1] / w,
                                     borderType=cv2.BORDER_REPLICATE) for k, s in SPILL)
    for y in range(0, h, 512):  # strip by strip: the sheet may be large
        rows = np.arange(y, min(y + 512, h), dtype=np.float32)
        at = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) * tiny.shape[1] / w - 0.5,
                         (rows + 0.5) * tiny.shape[0] / h - 0.5)
        part = sheet[y:y + 512]
        more = cv2.remap(light, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        part += more * veil[y:y + 512, :, None] * np.clip(1 - part, 0, 1)


def draw_sheet(strips: Sequence[tuple[str, Edge, Sequence[np.ndarray]]], px: float,
               first_number: int = 1, frame: str = "full", upright: bool = False,
               signature: np.ndarray | None = None) -> np.ndarray:
    """All strips on a light table, linear working space. A strip: its film, the edge, its
    pictures in that space (`picture_size`, turned when `upright`). Strips lie one below the
    other; with `upright` they stand side by side, film's start at the top. Short strips go on
    as unexposed film. signature: RGBA 0..1, sRGB, below."""
    light = _colour(TABLE)
    most = max(len(p) for _, _, p in strips)
    per_slot = 1 if frame == "full" else 2
    done, number = [], first_number
    for film, edge, pictures in strips:
        s = _Film(film, edge, most, number, px, frame)
        s.edge_print()
        for i, pic in enumerate(pictures):
            s.picture(i, np.rot90(pic) if upright else pic)
        s.holes(light)
        done.append(tuple(np.rot90(a, -1) if upright else a for a in (s.img, s.veil)))
        number += -(-len(pictures) // per_slot)
    gap, margin = round(GAP * px), round(MARGIN * px)
    axis = 1 if upright else 0
    across = sum(s.shape[axis] for s, _ in done) + gap * (len(done) - 1) + 2 * margin
    along = done[0][0].shape[1 - axis]
    below = round(SIGNATURE_ROOM[upright] * px) if signature is not None else 0
    size = (along + below, across) if upright else (across + below, along)
    sheet = np.empty((*size, 3), np.float32)
    sheet[:] = light
    veil = np.zeros(size, np.float32)
    at = margin
    for s, film_veil in done:
        where = np.s_[:along, at:at + s.shape[1]] if upright else np.s_[at:at + s.shape[0]]
        sheet[where], veil[where] = s, film_veil
        at += s.shape[axis] + gap
    _spill(sheet, veil, px)
    if signature is not None:
        _sign(sheet, signature, px, upright)
    return sheet


def _sign(sheet: np.ndarray, signature: np.ndarray, px: float, upright: bool) -> None:
    h = round(SIGNATURE_H * px)
    w = max(1, round(signature.shape[1] * h / signature.shape[0]))
    # colours weighted by opacity, so a transparent edge brings no fringe
    rgba = signature.astype(np.float32).copy()
    rgba[..., :3] *= rgba[..., 3:]
    rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
    alpha = np.clip(rgba[..., 3:], 0, 1)
    rgb = np.clip(rgba[..., :3] / np.maximum(alpha, 1e-4), 0, 1)
    room = SIGNATURE_ROOM[upright] + (0 if upright else MARGIN)
    y = sheet.shape[0] - round((room * px + h) / 2)
    x = sheet.shape[1] - w - round(MARGIN * px)
    part = sheet[y:y + h, x:x + w]
    part += (srgb_to_work(srgb_to_linear(rgb)).astype(np.float32) - part) * alpha
