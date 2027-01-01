"""Reading tone and colour from finished photos. Numbers only; what a thing is and which light
it stood in is for the AI to say (`lumora.ai.film_look`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lumora.core.color import rgb_to_lab
from lumora.filmdata.schema import TONES

SIDE = 1200  # colour is read at this size: grain and compression average out
ONE_COLOUR = 14.0  # a box whose colours spread further (Lab, middle half) holds two things
MIN_BOX = 0.0002  # share of the photo


def read_photo(path: Path | str) -> np.ndarray:
    """A finished photo through its colour profile: linear working space, long side SIDE."""
    from lumora.core.raw import RAW_SUFFIXES, load

    path = Path(path)
    if path.suffix.lower() in RAW_SUFFIXES:
        raise ValueError(f"{path.name}: tone and colour are read from finished pictures")
    img = trim(load(path).data)
    k = SIDE / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
    return img


def trim(img: np.ndarray) -> np.ndarray:
    """Without the scan's border: even black or white strips along the edges."""
    y = np.clip(img.mean(2), 0, 1) ** (1 / 2.2)

    def edge(lines: np.ndarray) -> int:
        n = 0
        for line in lines[:len(lines) // 8]:
            lo, hi = np.percentile(line, [5, 95])
            if hi - lo > 0.04 or 0.06 < (lo + hi) / 2 < 0.97:
                break
            n += 1
        return n + 2 if n else 0  # and the blurred step beside it
    top, bottom, left, right = edge(y), edge(y[::-1]), edge(y.T), edge(y.T[::-1])
    return img[top:y.shape[0] - bottom, left:y.shape[1] - right]


def _lab3(x: np.ndarray) -> list[float]:
    lab = [round(float(v), 1) for v in np.median(x, axis=0)]
    return [min(max(lab[0], 0.0), 100.0), *lab[1:]]


def photo_reading(img: np.ndarray) -> dict[str, Any]:
    """What needs no eyes: lightness spread, darkest, lightest, chroma."""
    lab = rgb_to_lab(img).reshape(-1, 3)
    order = np.argsort(lab[:, 0])
    n = max(1, len(order) // 50)
    tones = np.clip(np.percentile(lab[:, 0], TONES), 0, 100)
    return {"tones": [round(float(v), 1) for v in tones],
            "darkest": _lab3(lab[order[:n]]), "lightest": _lab3(lab[order[-n:]]),
            "chroma": round(float(np.hypot(lab[:, 1], lab[:, 2]).mean()), 1)}


def thing_reading(img: np.ndarray, box: list[float]) -> list[float] | str:
    """Colour of what fills a box (shares of the photo), or why it has none."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) < MIN_BOX or x1 <= x0 or y1 <= y0:
        return "the box is too small"
    px = img[int(y0 * h):max(int(y1 * h), int(y0 * h) + 1),
             int(x0 * w):max(int(x1 * w), int(x0 * w) + 1)].reshape(-1, 3)
    ok = (px.max(1) < 0.985) & (px.max(1) > 0.0008)
    if ok.mean() < 0.5:
        return "more than half of the box is clipped"
    lab = rgb_to_lab(px[ok])
    lo, hi = np.percentile(lab, [25, 75], axis=0)
    if (hi - lo)[1:].max() > ONE_COLOUR or (hi - lo)[0] > 2 * ONE_COLOUR:
        return "the box holds more than one colour"
    return _lab3(lab)
