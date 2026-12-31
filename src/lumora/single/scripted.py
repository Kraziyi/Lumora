"""Pixels that an AI's own script made, as one repair among the others.

Lumora hands the photo out as a picture, a script outside changes it, and the *difference*
comes back (`measure_change`). Only that difference is stored, inside the adopted mask and
in linear light, so pixels the script did not touch keep every bit of the original and the
step can be faded, masked or taken out at any time. The script itself is never run here.

`apply_scripted` adds the stored changes to a photo of any size: a preview shows what the
export will hold.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lumora.core.color import srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import ScriptedStep

STRIP = 512
SEEN = 0.03  # display value: a step this large is visible on smooth ground
COVER_MOST = 0.8  # of the photo: a repair that changes more is worth a doubt
CLIPPED_MOST = 0.01  # of the changed pixels
NEW_EDGE_MOST = 0.1  # of the outline
GRAIN = (0.5, 2.0)  # fine detail of the new pixels against the photo around them
MIN_PIXELS = 400  # fewer say nothing about grain


@dataclass(frozen=True)
class Change:
    """delta: linear working-space difference, already multiplied by the adopted mask, for
    the box that starts at (y0, x0) of a photo of `size` (height, width)."""

    delta: np.ndarray
    y0: int
    x0: int
    size: tuple[int, int]

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            np.savez_compressed(f, delta=self.delta.astype(np.float16),
                                place=np.array([self.y0, self.x0, *self.size], np.int64))


@lru_cache(maxsize=2)
def _load(path: str, _stamp: int) -> Change:
    with np.load(path, allow_pickle=False) as z:
        y0, x0, h, w = (int(v) for v in z["place"])
        return Change(z["delta"], y0, x0, (h, w))


def load_change(step: ScriptedStep) -> Change:
    p = Path(step.file)
    if not p.is_file():
        raise ValueError(f"the stored pixels of scripted step {step.id!r} are gone ({p}); "
                         "go back to a state without it (edit_checkout) or hand them in again "
                         "(prepare_script)")
    return _load(str(p), p.stat().st_mtime_ns)


def _placed(c: Change, h: int, w: int) -> tuple[np.ndarray, int, int]:
    """The change at the size of an h x w photo, and where its box starts there."""
    full_h, full_w = c.size
    if (h, w) == (full_h, full_w):
        return c.delta.astype(np.float32), c.y0, c.x0
    dh, dw = c.delta.shape[:2]
    # average whole blocks first (what shrinking the finished photo would do), then a small
    # resize that lands on the exact place
    fy, fx = max(1, int(full_h / h)), max(1, int(full_w / w))
    top, left = c.y0 // fy * fy, c.x0 // fx * fx
    bh = -(-(c.y0 + dh - top) // fy) * fy
    bw = -(-(c.x0 + dw - left) // fx) * fx
    box = np.zeros((bh, bw, 3), np.float32)
    box[c.y0 - top:c.y0 - top + dh, c.x0 - left:c.x0 - left + dw] = c.delta
    box = cv2.resize(box, (bw // fx, bh // fy), interpolation=cv2.INTER_AREA)
    ky, kx = full_h / h, full_w / w
    y0, x0 = max(0, int(top / ky) - 1), max(0, int(left / kx) - 1)
    y1, x1 = min(h, int((top + bh) / ky) + 2), min(w, int((left + bw) / kx) + 2)
    m = np.array([[kx / fx, 0, ((x0 + 0.5) * kx - left) / fx - 0.5],
                  [0, ky / fy, ((y0 + 0.5) * ky - top) / fy - 0.5]])
    out = cv2.warpAffine(box, m, (x1 - x0, y1 - y0),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT)
    return out, y0, x0


def apply_scripted(img: np.ndarray, steps: list[ScriptedStep],
                   masks: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Linear `img` with the stored changes of `steps` added, in order."""
    from lumora.masks.render import rasterize

    out = None
    for step in steps:
        if step.strength <= 0:
            continue
        delta, y0, x0 = _placed(load_change(step), *img.shape[:2])
        if out is None:
            out = np.array(img, np.float32)
        box = np.s_[y0:y0 + delta.shape[0], x0:x0 + delta.shape[1]]
        part = np.float32(step.strength)
        if step.mask is not None:
            part = part * rasterize(step.mask, img, masks)[box][..., None]
        # light cannot be negative, but what already was (a RAW's noise) stays as it is
        out[box] = np.maximum(out[box] + delta * part, np.minimum(out[box], 0))
    return img if out is None else out


# ---- taking a result in ----------------------------------------------------------------


def read_picture(path: Path | str) -> np.ndarray:
    """An RGB picture as saved by a script (TIFF or PNG): uint8, uint16 or float."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"no file {p}")
    if p.suffix.lower() not in (".tif", ".tiff", ".png"):
        raise ValueError(f"{p.name}: save the result as a 16-bit TIFF or PNG; a JPEG changes "
                         "every pixel")
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"{p.name}: cannot be read as a picture")
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    img = img[..., 2::-1]
    if img.dtype.kind == "f" and not np.isfinite(img).all():
        raise ValueError(f"{p.name}: holds invalid numbers (NaN or infinity)")
    if img.dtype.kind != "f" and img.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{p.name}: {img.dtype} pixels; save 16-bit or float 0..1")
    if img.dtype.kind == "f" and img.size and float(img.max()) > 1.5:
        raise ValueError(f"{p.name}: float values up to {float(img.max()):.0f}; divide them so "
                         "that white is 1.0")
    return img


def _unit(a: np.ndarray) -> np.ndarray:
    if a.dtype.kind == "f":
        return np.clip(a, 0, 1).astype(np.float32)
    return a.astype(np.float32) / np.iinfo(a.dtype).max


def _tolerance(a: np.ndarray) -> float:
    """Differences up to this come from storing the picture, not from the script."""
    return 1.01 / 255 if a.dtype == np.uint8 else 1.6 / 65535


def _box(flags: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.flatnonzero(flags.any(axis=1)), np.flatnonzero(flags.any(axis=0))
    return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1


def _grain(y: np.ndarray, where: np.ndarray) -> float | None:
    """Robust strength of the finest detail of `y` in `where`."""
    if int(where.sum()) < MIN_PIXELS:
        return None
    fine = (y - cv2.GaussianBlur(y, (0, 0), 1.2))[where]
    return float(np.median(np.abs(fine))) * 1.4826


def _steepness(y: np.ndarray) -> np.ndarray:
    return np.maximum(np.abs(np.gradient(y, axis=0)), np.abs(np.gradient(y, axis=1))) * 2


def measure_change(handed: np.ndarray, result: np.ndarray, mask: np.ndarray | None = None
                   ) -> tuple[Change, dict[str, Any], list[str]]:
    """What `result` changed of the `handed` picture (both sRGB, same size), adopted inside
    `mask` (0..1, None = wherever something changed): the change, what was measured and what
    looks wrong. Raises ValueError when there is nothing that can be adopted."""
    if result.shape[:2] != handed.shape[:2]:
        (h, w), (rh, rw) = handed.shape[:2], result.shape[:2]
        raise ValueError(f"the result is {rw} x {rh}, the picture handed out {w} x {h}: keep "
                         "its size and framing")
    h, w = handed.shape[:2]
    tol = _tolerance(result)
    moved = np.zeros((h, w), bool)
    for y in range(0, h, STRIP):
        s = np.s_[y:y + STRIP]
        moved[s] = np.abs(_unit(result[s]) - _unit(handed[s])).max(axis=2) > tol
    if not moved.any():
        raise ValueError("the result is the same as the picture handed out: nothing to take in")
    inside = moved if mask is None else moved & (mask > 0.004)
    warnings: list[str] = []
    info: dict[str, Any] = {"changed_pct": round(100 * float(inside.mean()), 2)}
    if mask is not None:
        lost = moved & (mask <= 0.004)
        outside = max(1, int((mask <= 0.004).sum()))
        share = float(lost.sum()) / outside
        info["left_out_pct"] = round(100 * float(lost.mean()), 2)
        if share > 0.5:
            warnings.append(f"the script also changed {share:.0%} of the photo outside the mask "
                            "(left out): was it shifted, resized or recoloured as a whole?")
        elif lost.any():
            warnings.append(f"changes outside the mask were left out "
                            f"({info['left_out_pct']:g} % of the photo)")
    if not inside.any():
        raise ValueError("nothing changed inside the mask: nothing to take in")
    if inside.mean() > COVER_MOST:
        warnings.append(f"the step changes {float(inside.mean()):.0%} of the photo; a repair "
                        "usually has a place: give a mask, and leave colour to the grade")
    if result.dtype == np.uint8:
        warnings.append("the result has 8 bits per channel: smooth areas may show bands after "
                        "grading; save 16-bit when the script can")

    y0, y1, x0, x1 = _box(inside)
    around = max(8, round(0.01 * max(h, w)))
    ty, tx = max(0, y0 - around), max(0, x0 - around)
    box = np.s_[ty:min(h, y1 + around), tx:min(w, x1 + around)]
    a, r, on = _unit(handed[box]), _unit(result[box]), inside[box]
    m = np.ones(on.shape, np.float32) if mask is None else np.clip(
        mask[box], 0, 1).astype(np.float32)
    m = m * on
    seen = a + (r - a) * m[..., None]  # what the photo will show here

    was = (a.max(axis=2) >= 0.999) | (a.min(axis=2) <= 0.001)
    now = (seen.max(axis=2) >= 0.999) | (seen.min(axis=2) <= 0.001)
    clipped = float((now & ~was & on).sum()) / int(on.sum())
    info["newly_clipped_pct"] = round(100 * clipped, 2)
    if clipped > CLIPPED_MOST:
        warnings.append(f"{clipped:.0%} of the new pixels are pure black or white: there is no "
                        "detail for the grade to bring back")

    grey = np.array([0.2126, 0.7152, 0.0722], np.float32)
    ya, ys = a @ grey, seen @ grey
    k = np.ones((3, 3), np.uint8)
    core = cv2.erode(on.astype(np.uint8), k, iterations=2) > 0
    ring = (cv2.dilate(on.astype(np.uint8), k, iterations=min(around, 40)) > 0) & ~(
        cv2.dilate(on.astype(np.uint8), k, iterations=2) > 0)
    new, old = _grain(ys, core), _grain(ya, ring)
    if new is not None and old is not None and old > 1e-4:
        ratio = new / old
        info["fine_detail_ratio"] = round(ratio, 2)
        if ratio < GRAIN[0]:
            warnings.append(f"the new pixels hold {ratio:.0%} of the fine detail around them: "
                            "they may look like a smooth patch; add matching grain")
        elif ratio > GRAIN[1]:
            warnings.append(f"the new pixels are {ratio:.1f} times as rough as what is around "
                            "them")

    outline = on & ~(cv2.erode(on.astype(np.uint8), k) > 0)
    outline[[0, -1]] = outline[:, [0, -1]] = False
    if outline.any():
        # against the noise of the place, and against an edge that was there before
        floor = SEEN + 4 * (old or 0.0)
        soft_s, soft_a = (cv2.GaussianBlur(v, (0, 0), 0.7) for v in (ys, ya))
        edge = (_steepness(soft_s) > floor) & (_steepness(soft_s) > 1.5 * _steepness(soft_a))
        share = float((edge & outline).sum()) / int(outline.sum())
        info["new_edge_pct"] = round(100 * share, 1)
        if share > NEW_EDGE_MOST:
            warnings.append(f"a new edge runs along {share:.0%} of the outline of the change: "
                            "feather it or match the brightness around it")

    delta = srgb_to_work(srgb_to_linear(r) - srgb_to_linear(a)) * m[..., None]
    cut = np.s_[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
    info["box"] = [round(v, 4) for v in (x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h)]
    return Change(np.ascontiguousarray(delta[cut]).astype(np.float16), y0, x0, (h, w)), \
        info, warnings
