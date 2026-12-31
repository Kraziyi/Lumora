"""A set of photos laid out as strips of 35 mm film on a light table.

Everything is placed in millimetres of real 135 film (35 mm wide, 24 mm high pictures,
eight perforations per 38 mm) and drawn with OpenCV only, so the sheet is the same on every
system. The edge print follows the film the photos are rendered with; its layout is modelled
on slide film (name above, frame numbers and a bar code below), not a copy of a maker's.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from lumora.core.color import srgb_to_work
from lumora.core.image import srgb_to_linear

FILM_H, FRAME_H, FRAME_GAP = 35.0, 24.0, 2.0
PERF_PITCH, PERF_W, PERF_H, PERF_EDGE, PERF_R = 4.75, 1.98, 2.80, 2.01, 0.5
SAME_LENGTH = 0.8
LEADER = 3.0  # film before the first and after the last picture, at least
MARGIN, ROW_GAP = 9.0, 5.0
SIGNATURE_H = 5.0
LETTER_H = 1.05  # capital letters of the edge print
FULL_FRAME = 1.5  # 36 x 24

# film id -> (edge print, its sRGB colour)
AMBER, PALE = (0.98, 0.72, 0.30), (0.86, 0.86, 0.84)
EDGE_PRINT: dict[str, tuple[str, tuple[float, float, float]]] = {
    "rvp": ("RVP 50", AMBER),
    "rdp": ("RDP III", AMBER),
    "mono-classic": ("MONO CLASSIC", PALE),
}
BASE = (0.055, 0.047, 0.050)  # unexposed slide film: almost black
BACKGROUNDS = {"light": (0.955, 0.952, 0.94), "white": (1.0, 1.0, 1.0),
               "dark": (0.16, 0.16, 0.165)}


def edge_print(stock: str) -> tuple[str, tuple[float, float, float]]:
    return EDGE_PRINT.get(stock, (stock.replace("-", " ").upper(), AMBER))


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


def crop_to_frame(img: np.ndarray) -> np.ndarray:
    """The middle of a photo in the shape of a 36 x 24 frame (24 x 36 when upright)."""
    h, w = img.shape[:2]
    want = FULL_FRAME if w >= h else 1 / FULL_FRAME
    cw, ch = min(w, round(h * want)), min(h, round(w / want))
    y, x = (h - ch) // 2, (w - cw) // 2
    return img[y:y + ch, x:x + cw]


@dataclass
class Layout:
    """Where everything goes, in mm from the top left of the sheet."""

    width: float
    height: float
    strips: list[tuple[float, float, float]]  # x, y, length of each strip
    frames: dict[int, tuple[float, float, float]]  # photo -> x, y, width (height is FRAME_H)
    rows: list[list[int]] = field(default_factory=list)


def plan_layout(aspects: Sequence[float], rows: int, signature: bool = False) -> Layout:
    """Pictures keep their shape: all are 24 mm high, `aspects` (w / h) sets the width.
    Strips are cut between two perforations and centred; one that is nearly as long as the
    longest gets the same length."""
    order = split_rows(len(aspects), rows)
    need = [sum(aspects[i] * FRAME_H for i in r) + FRAME_GAP * (len(r) - 1) for r in order]
    cut = [float(np.ceil((n + 2 * LEADER) / PERF_PITCH - 1e-6) * PERF_PITCH) for n in need]
    longest = max(cut)
    strips, frames = [], {}
    for k, r in enumerate(order):
        y = MARGIN + k * (FILM_H + ROW_GAP)
        length = longest if cut[k] >= SAME_LENGTH * longest else cut[k]
        strips.append((MARGIN + (longest - length) / 2, y, length))
        x = MARGIN + (longest - need[k]) / 2
        for i in r:
            frames[i] = (x, y + (FILM_H - FRAME_H) / 2, aspects[i] * FRAME_H)
            x += aspects[i] * FRAME_H + FRAME_GAP
    bottom = MARGIN + (SIGNATURE_H if signature else 0.0)
    return Layout(longest + 2 * MARGIN, strips[-1][1] + FILM_H + bottom, strips, frames, order)


def _colour(srgb: Sequence[float]) -> np.ndarray:
    return srgb_to_work(srgb_to_linear(np.asarray(srgb, np.float32)[None, None])
                        ).astype(np.float32)[0, 0]


class _Sheet:
    def __init__(self, lay: Layout, px: float, background: Sequence[float]):
        self.px = px
        size = (max(1, round(lay.height * px)), max(1, round(lay.width * px)), 3)
        self.img = np.empty(size, np.float32)
        self.img[:] = _colour(background)

    def _paint(self, alpha: np.ndarray, colour, y: int, x: int) -> None:
        h, w = self.img.shape[:2]
        y0, x0 = max(0, y), max(0, x)
        y1, x1 = min(h, y + alpha.shape[0]), min(w, x + alpha.shape[1])
        if y1 <= y0 or x1 <= x0:
            return
        cut = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
        a = alpha[cut][..., None]
        c = colour[cut] if np.ndim(colour) == 3 else colour
        part = self.img[y0:y1, x0:x1]
        part += (c - part) * a

    def rounded(self, x: float, y: float, w: float, h: float, r: float, soft: float = 0.5
                ) -> tuple[np.ndarray, int, int]:
        """Coverage of a rounded rectangle (mm) and the pixel it starts at. soft: half the
        width of its edge, px."""
        px, pad = self.px, int(np.ceil(soft)) + 1
        x0, y0 = int(np.floor(x * px)) - pad, int(np.floor(y * px)) - pad
        nx, ny = int(np.ceil(w * px)) + 2 * pad + 1, int(np.ceil(h * px)) + 2 * pad + 1
        dx = np.abs(np.arange(nx) + 0.5 + x0 - (x + w / 2) * px) - (w / 2 - r) * px
        dy = np.abs(np.arange(ny) + 0.5 + y0 - (y + h / 2) * px) - (h / 2 - r) * px
        gx, gy = np.meshgrid(dx.astype(np.float32), dy.astype(np.float32))
        d = np.hypot(np.maximum(gx, 0), np.maximum(gy, 0)) + np.minimum(
            np.maximum(gx, gy), 0) - r * px
        return np.clip(0.5 - d / (2 * soft), 0, 1), y0, x0

    def rect(self, x, y, w, h, r, colour, strength: float = 1.0, soft: float = 0.5) -> None:
        a, y0, x0 = self.rounded(x, y, w, h, r, soft)
        self._paint(a * np.float32(strength), colour, y0, x0)

    def text(self, words: str, x: float, middle: float, colour, height: float = LETTER_H
             ) -> float:
        """Edge print starting at x with its capitals centred on `middle`; returns the end.
        '>' at the start is drawn as the small arrow beside frame numbers."""
        if words.startswith(">"):
            tri = height * 0.8
            up = 4
            n = max(2, int(np.ceil(tri * self.px * up)))
            m = np.zeros((n, n), np.uint8)
            cv2.fillPoly(m, [np.array([[0, 0], [n - 1, n // 2], [0, n - 1]])], 255)
            k = max(1, round(tri * self.px))
            a = cv2.resize(m, (k, k), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            self._paint(a, colour, round((middle - tri / 2) * self.px), round(x * self.px))
            x, words = x + tri * 1.35, words[1:]
        # measured on the ink: what getTextSize reports differs between OpenCV versions
        font, up = cv2.FONT_HERSHEY_SIMPLEX, 4

        def draw(what: str, scale: float) -> tuple[np.ndarray, int]:
            thick = max(1, round(1.4 * scale))
            (tw, th), below = cv2.getTextSize(what, font, scale, thick)
            pad = 2 * thick + int(20 * scale) + up
            m = np.zeros((th + below + 2 * pad, tw + 2 * pad), np.uint8)
            cv2.putText(m, what, (pad, pad + th), font, scale, 255, thick, cv2.LINE_AA)
            return m, pad

        def rows_of(m: np.ndarray) -> tuple[int, int]:
            at = np.flatnonzero(m.max(axis=1) > 127)
            return int(at[0]), int(at[-1]) + 1

        if not words.strip():
            return x
        top, end = rows_of(draw("H", 4.0)[0])
        scale = 4.0 * height * self.px * up / (end - top)
        top, end = rows_of(draw("H", scale)[0])
        m, pad = draw(words, scale)
        # whole pixels of the sheet: shift the ink inside the enlarged mask
        y, left = middle * self.px * up - (top + end) / 2, x * self.px * up - pad
        y0, x0 = int(np.floor(y / up)), int(np.floor(left / up))
        dy, dx = round(y - y0 * up), round(left - x0 * up)
        big = np.zeros(((m.shape[0] + dy + up - 1) // up * up,
                        (m.shape[1] + dx + up - 1) // up * up), np.uint8)
        big[dy:dy + m.shape[0], dx:dx + m.shape[1]] = m
        a = cv2.resize(big, (big.shape[1] // up, big.shape[0] // up),
                       interpolation=cv2.INTER_AREA)
        self._paint(a.astype(np.float32) / 255, colour, y0, x0)
        return x + (m.shape[1] - 2 * pad) / up / self.px

    def bars(self, number: int, x: float, y: float, colour) -> None:
        """A two-track bar code: a clock above, the frame number (binary) below."""
        step, high = 0.34, 0.5
        bits = [1, 0, 1, 0] + [(number * 37 + 1025) >> b & 1 for b in range(10, -1, -1)] + [0, 1]
        for i, b in enumerate(bits):
            if i % 2 == 0 or i in (1, len(bits) - 2):
                self.block(x + i * step, y, x + (i + 1) * step, y + high, colour)
            if b:
                self.block(x + i * step, y + high, x + (i + 1) * step, y + 2 * high, colour)

    def block(self, x0: float, y0: float, x1: float, y1: float, colour) -> None:
        """A rectangle on whole pixels, so neighbours join without a line between them."""
        px = self.px
        self.img[round(y0 * px):round(y1 * px), round(x0 * px):round(x1 * px)] = colour

    def shadow(self, lay: Layout) -> None:
        """The strips lie a little above the table."""
        h, w = self.img.shape[:2]
        k = max(1, int(self.px / 6))
        m = np.zeros((h // k + 1, w // k + 1), np.float32)
        s = self.px / k
        for x, y, length in lay.strips:
            m[round((y + 0.5) * s):round((y + FILM_H + 0.5) * s),
              round((x + 0.2) * s):round((x + length + 0.3) * s)] = 1
        m = cv2.GaussianBlur(m, (0, 0), 0.7 * s)
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        self.img *= 1 - 0.38 * m[..., None]


def draw_strips(pictures: Sequence[np.ndarray], lay: Layout, px: float,
                prints: Sequence[tuple[str, Sequence[float]]], first_number: int = 1,
                background: Sequence[float] = BACKGROUNDS["light"],
                signature: np.ndarray | None = None, signature_at: str = "right"
                ) -> np.ndarray:
    """The sheet, linear working space. pictures: finished photos in that space, any size.
    px: pixels per mm. prints: (text, sRGB colour) of each strip's edge. signature: RGBA
    0..1, sRGB, set in the margin under the last strip."""
    sheet = _Sheet(lay, px, background)
    table = _colour(background)
    sheet.shadow(lay)
    for k, ((start, top, length), row) in enumerate(zip(lay.strips, lay.rows, strict=True)):
        sheet.rect(start, top, length, FILM_H, 0.25, _colour(BASE))
        for i in range(round(length / PERF_PITCH)):
            x = start + (i + 0.5) * PERF_PITCH - PERF_W / 2
            for y in (top + PERF_EDGE, top + FILM_H - PERF_EDGE - PERF_H):
                sheet.rect(x, y, PERF_W, PERF_H, PERF_R, table)
        words, ink = prints[k][0], _colour(prints[k][1]) * np.float32(0.9)
        above, below = top + PERF_EDGE / 2, top + FILM_H - PERF_EDGE / 2
        for i in row:
            x, y, w = lay.frames[i]
            a, y0, x0 = sheet.rounded(x, y, w, FRAME_H, 0.3, soft=max(0.5, 0.03 * px))
            left, up = round(x * px), round(y * px)
            size = (max(1, round((x + w) * px) - left), max(1, round((y + FRAME_H) * px) - up))
            pic = np.asarray(pictures[i], np.float32)
            if pic.shape[1::-1] != size:
                small = size[0] < pic.shape[1]
                pic = cv2.resize(pic, size, interpolation=cv2.INTER_AREA if small
                                 else cv2.INTER_CUBIC)
            t, s = up - y0, left - x0
            pic = cv2.copyMakeBorder(pic, max(t, 0), max(a.shape[0] - t - size[1], 0),
                                     max(s, 0), max(a.shape[1] - s - size[0], 0),
                                     cv2.BORDER_REPLICATE)[:a.shape[0], :a.shape[1]]
            sheet._paint(a, np.maximum(pic, 0), y0, x0)
            n = first_number + i
            sheet.text(words, x + 0.08 * w, above, ink)
            if w > 20:
                sheet.text(words, x + 0.58 * w, above, ink)
                sheet.bars(n, x + 0.28 * w, below - 0.5, ink)
            sheet.text(f">{n}", x + 0.08 * w, below, ink)
            sheet.text(f">{n}A", x + 0.62 * w, below, ink)
    if signature is not None:
        h = round(SIGNATURE_H * px)
        w = max(1, round(signature.shape[1] * h / signature.shape[0]))
        # colours weighted by opacity, so a transparent edge brings no fringe
        rgba = signature.astype(np.float32) * np.concatenate(
            [np.repeat(signature[..., 3:], 3, 2), np.ones_like(signature[..., 3:])], 2)
        rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
        alpha = np.clip(rgba[..., 3], 0, 1)
        rgb = np.clip(rgba[..., :3] / np.maximum(alpha, 1e-4)[..., None], 0, 1)
        colour = srgb_to_work(srgb_to_linear(rgb)).astype(np.float32)
        end = lay.strips[-1][1] + FILM_H
        y = round((end + (lay.height - end - SIGNATURE_H) / 2) * px)
        wide = sheet.img.shape[1]
        x = (wide - w) // 2 if signature_at == "center" else round(
            (lay.width - MARGIN) * px) - w
        sheet._paint(alpha, colour, y, x)
    return sheet.img
