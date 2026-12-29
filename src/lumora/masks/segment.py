"""Cut out whatever is pointed at (#124): points or a box in, a soft mask out.

    m = segment(img, points=[(0.3, 0.7)], exclude=[(0.3, 0.2)])   # H x W in [0, 1]

EfficientSAM-Ti (Apache-2.0, 41 MB, trained on SA-1B by distillation from SAM) is
downloaded to the cache on first use with download=True and used whenever cached. It runs in
OpenCV's DNN module, so the core install is enough. An AI that sees the photo can name
anything it wants to grade apart (the lake, that ridge, the lit window) by pointing at it;
no class list is needed.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from lumora.core.io import to_display

_BASE = ("https://github.com/labelmeai/efficient-sam/releases/download/"
         "onnx-models-20231225/efficient_sam_vitt_")
FILES = {  # part -> sha256
    "encoder": "7a73ee65aa2c37237c89b4b18e73082f757ffb173899609c5d97a2bbd4ebb02d",
    "decoder": "e1afe46232c3bfa3470a6a81c7d3181836a94ea89528aff4e0f2d2c611989efd",
}
SIDE = 1024
EDGE_SIDE = 1400  # px; the edge of a larger photo is first laid on a copy of this size
Point = tuple[float, float]
Box = tuple[float, float, float, float]


def model_path(part: str) -> Path:
    from lumora.masks.models import cache_dir

    return cache_dir() / f"efficient_sam_vitt_{part}.onnx"


def ready() -> bool:
    return all(model_path(p).exists() for p in FILES)


def fetch(url: str, sha256: str, path: Path) -> Path:
    """Download `url` to `path` and refuse it when the checksum differs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URLs
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download of {path.name} has sha256 {digest}, expected {sha256}")
    tmp.replace(path)
    return path


def download() -> None:
    for part, digest in FILES.items():
        if not model_path(part).exists():
            fetch(f"{_BASE}{part}.onnx", digest, model_path(part))


_nets: dict[str, cv2.dnn.Net] = {}
_last: tuple[bytes, np.ndarray] | None = None  # the encoder is slow; pointing again is not


def _net(part: str):
    key = str(model_path(part))
    if key not in _nets:
        _nets[key] = cv2.dnn.readNetFromONNX(key)
    return _nets[key]


def _embed(small: np.ndarray) -> np.ndarray:
    global _last
    key = hashlib.sha256(small.tobytes()).digest() + repr(small.shape).encode()
    if _last is None or _last[0] != key:
        net = _net("encoder")
        net.setInput(small.transpose(2, 0, 1)[None].copy())
        _last = (key, net.forward().copy())
    return _last[1]


def _candidates(small: np.ndarray, coords: np.ndarray, labels: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """Three nested guesses (logits K x h x w) and the model's own opinion of each."""
    h, w = small.shape[:2]
    emb = _embed(small)
    net = _net("decoder")
    net.setInput(emb, "image_embeddings")
    net.setInput(coords.astype(np.float32)[None, None], "batched_point_coords")
    net.setInput(labels.astype(np.float32)[None, None], "batched_point_labels")
    net.setInput(np.array([h, w], np.int64), "orig_im_size")
    masks, quality = net.forward(["output_masks", "iou_predictions"])
    return masks.reshape(-1, h, w), quality.ravel()


def _shrink(img: np.ndarray, side: int = SIDE) -> np.ndarray:
    """sRGB display copy (0..1) with the long side at most `side`."""
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))),
                         interpolation=cv2.INTER_AREA)
    return np.clip(to_display(np.asarray(img, np.float32)), 0, 1).astype(np.float32)


def full_size(prob: np.ndarray, img: np.ndarray) -> np.ndarray:
    """A small mask at the size of linear `img`, its edge laid exactly on the photo's.

    A large photo is done in steps from EDGE_SIDE up. At full size the noise of single pixels
    hides a pale ridge, and the edge would stay the coarse one of the small mask there, unlike
    in a preview; this way it keeps the edge found on the reduced photo and only gets finer
    where the pixels show more."""
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    m, scale = prob, EDGE_SIDE / max(h, w)
    placed = False
    while scale < 0.8:  # always from the same size, so that a preview and an export agree
        at = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                        interpolation=cv2.INTER_AREA)
        m, placed, scale = _place_edge(m, at, placed), True, 2 * scale
    return _place_edge(m, img, placed)


def _place_edge(prob: np.ndarray, img: np.ndarray, placed: bool = False) -> np.ndarray:
    """`prob` at the size of `img` with its edge on the photo's.

    Segmentation edges are a pixel or two off, which shows as a bright or dark rim as soon as
    one side is graded. In a narrow band along the edge every pixel is therefore placed
    between the colours found just inside and just outside of the band. Where they do not tell,
    the edge of `prob` is kept, softened unless it was `placed` on a smaller copy already."""
    h, w = img.shape[:2]
    m = cv2.resize(prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    r = 8 if placed else max(3, round(0.004 * max(h, w)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    hard = (m > 0.5).astype(np.uint8)
    inner, outer = cv2.erode(hard, k), 1 - cv2.dilate(hard, k)
    band = (inner == 0) & (outer == 0)
    if not band.any():
        return m
    d = np.clip(to_display(img), 0, 1).astype(np.float32)
    size = (6 * r + 1, 6 * r + 1)

    def mean(where):
        weight = cv2.blur(where.astype(np.float32), size)
        total = cv2.blur(d * where[..., None].astype(np.float32), size)
        total /= np.maximum(weight, 1e-6)[..., None]
        square = cv2.blur((d * d).sum(axis=2) * where, size) / np.maximum(weight, 1e-6)
        spread = np.maximum(square - (total * total).sum(axis=2), 0)
        return total, weight > 1e-4, spread

    fg, has_fg, var_fg = mean(inner)
    bg, has_bg, var_bg = mean(outer)
    axis = fg - bg
    dist = (axis * axis).sum(axis=2)
    alpha = np.clip(((d - bg) * axis).sum(axis=2) / np.maximum(dist, 1e-6), 0, 1)
    # both sides alike (or one side missing): colour says nothing, keep the soft edge
    trust = np.clip((np.sqrt(dist) - 0.05) / 0.1, 0, 1)
    # a pale ridge under a pale sky: a small step is as good when both sides are even
    clean = np.sqrt(dist / (var_fg + var_bg + 1e-6))
    # and what differs by no more than the noise lies wholly on its side
    grain = np.clip(3 / np.maximum(clean, 1e-3), 0, 0.4)
    alpha = np.clip((alpha - grain) / (1 - 2 * grain), 0, 1)
    trust = np.maximum(trust, np.clip((clean - 2) / 2, 0, 1)
                       * np.clip((np.sqrt(dist) - 0.01) / 0.02, 0, 1)) * (has_fg & has_bg)
    if placed:  # single noisy pixels must not fray an edge that is already good
        trust *= np.clip((clean - 1.5) / 2, 0, 1)
    soft = m if placed else cv2.GaussianBlur(m, (0, 0), max(0.7, 0.25 * r))
    # a mask that was placed keeps the soft parts it has where the colours did not tell
    out = np.where(band, trust * alpha + (1 - trust) * soft,
                   m if placed else hard.astype(np.float32)).astype(np.float32)
    out = _joined(out, inner, outer)
    return _joined(out, inner, outer, 0.1) if placed else out


def _joined(m: np.ndarray, inner: np.ndarray, outer: np.ndarray, level: float = 0.5
            ) -> np.ndarray:
    """`m` without islands along its edge: a stone on a ridge that has the sky's colour is
    not sky, and what lies loose in the sky is not land. A low `level` also takes the faint
    streaks an edge leaves behind when it moves."""
    for side, value in ((inner, 0.0), (outer, 1.0)):
        on = (m > level) if value == 0 else (m <= 1 - level)
        n, lab = cv2.connectedComponents(on.astype(np.uint8), connectivity=4)
        home = np.zeros(n, bool)
        home[np.unique(lab[side > 0])] = True
        home[0] = True
        m = np.where(home[lab], m, np.float32(value))
    return m


def segment(img: np.ndarray, points: Sequence[Point] = (), exclude: Sequence[Point] = (),
            box: Box | None = None) -> np.ndarray:
    """Mask (H x W float32, 0..1) of everything `points` lie on, without what `exclude`
    points lie on, or of the main object in `box` (x, y, w, h). Coordinates 0..1 of `img`.

    Every point is cut out by itself and the pieces are joined; asked about all points at
    once, the model prefers one big area around them."""
    if not points and box is None:
        raise ValueError("give at least one point or a box")
    for x, y in [*points, *exclude]:
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"point ({x}, {y}) is outside the photo; use 0..1")
    small = _shrink(np.asarray(img, np.float32))
    h, w = small.shape[:2]

    def pixel(p):
        return min(h - 1, int(p[1] * h)), min(w - 1, int(p[0] * w))

    yes, no = [pixel(p) for p in points], [pixel(p) for p in exclude]

    def cut(coords, labels, avoid) -> np.ndarray:
        """The best rated guess that leaves the `avoid` pixels out, else the smallest."""
        logits, quality = _candidates(small, np.array(coords, float), np.array(labels))
        masks = logits > 0
        fine = [i for i in range(len(masks)) if not any(masks[i][p] for p in avoid)]
        if fine:
            return masks[max(fine, key=lambda i: quality[i])]
        return masks[int(np.argmin(masks.mean(axis=(1, 2))))]

    taken = np.zeros((h, w), bool)
    if box is not None:
        x, y, bw, bh = box
        taken |= cut([(x * w, y * h), ((x + bw) * w, (y + bh) * h)], [2, 3], no)
    for p in yes:
        if not taken[p]:
            taken |= cut([(p[1] + 0.5, p[0] + 0.5)], [1], no)
    for p in no:
        if taken[p]:
            taken &= ~cut([(p[1] + 0.5, p[0] + 0.5)], [1], yes)
    return full_size(_tidy(taken.astype(np.uint8), yes).astype(np.float32), img)


def _tidy(m: np.ndarray, seeds: list[tuple[int, int]]) -> np.ndarray:
    """Drop crumbs: keep parts that were pointed at or are not tiny, close pinholes."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return m
    keep = stats[:, cv2.CC_STAT_AREA] >= 0.03 * stats[1:, cv2.CC_STAT_AREA].max()
    keep[0] = False
    for p in seeds:
        keep[lab[p]] = keep[lab[p]] or lab[p] > 0
    return keep[lab].astype(np.uint8)
