"""Find objects (birds, people, animals, vehicles, ...) and cut them out (#118, #124).

    objs, by = detect_objects(img)       # [] without weights; by = "model" | "none" | ...
    mask = object_mask(img, objs[0].box) # H x W float32 in [0, 1]

Detection is YOLOX-s (Megvii, Apache-2.0, COCO classes, 36 MB), downloaded to the cache on
first use with backend="model" and used whenever cached. It runs in OpenCV's own DNN module,
so the core install is enough. The mask comes from lumora.masks.segment when its weights are
cached, else from GrabCut inside the box (colour models of both sides plus contrast-sensitive
edges), which loses parts coloured like the background.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from lumora.core.io import to_display
from lumora.masks import segment

Backend = Literal["auto", "rule", "model"]

YOLOX_URL = ("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
             "yolox_s.onnx")
YOLOX_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
SIDE = 640
MIN_SCORE = 0.35
WORK_SIDE = 512  # GrabCut runs on the box at about this size

COCO = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant "
    "stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe "
    "backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite "
    "baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork "
    "knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake "
    "chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
    "cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear "
    "hair_drier toothbrush").split()
ANIMALS = frozenset(COCO[COCO.index("bird"):COCO.index("giraffe") + 1])


@dataclass
class Found:
    """A detected object: label, score and box (x, y, w, h) normalised to the image."""

    label: str
    score: float
    box: tuple[float, float, float, float]

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]

    def to_json(self) -> dict:
        d = asdict(self)
        return {**d, "score": round(self.score, 3), "box": [round(v, 4) for v in self.box]}


def model_path() -> Path:
    from lumora.masks.models import cache_dir

    return cache_dir() / "yolox_s.onnx"


_NETS: dict[str, cv2.dnn.Net] = {}


def _net(path: Path):
    key = str(path)
    if key not in _NETS:
        _NETS.clear()
        _NETS[key] = cv2.dnn.readNetFromONNX(key)
    return _NETS[key]


def decode_yolox(out: np.ndarray, side: int = SIDE) -> np.ndarray:
    """Raw YOLOX output (N x 85, per grid cell) -> centre x, centre y, w, h in input pixels."""
    grids, strides = [], []
    for s in (8, 16, 32):
        n = side // s
        yy, xx = np.mgrid[0:n, 0:n]
        grids.append(np.stack([xx, yy], axis=2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    g, st = np.concatenate(grids), np.concatenate(strides)
    return np.hstack([(out[:, :2] + g) * st, np.exp(np.clip(out[:, 2:4], -10, 10)) * st])


def _run(bgr: np.ndarray, path: Path) -> list[Found]:
    """Detections in one picture, boxes in its pixels."""
    h, w = bgr.shape[:2]
    r = min(SIDE / h, SIDE / w)
    small = cv2.resize(bgr, (max(1, round(w * r)), max(1, round(h * r))),
                       interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    canvas = np.full((SIDE, SIDE, 3), 114, np.uint8)
    canvas[:small.shape[0], :small.shape[1]] = small
    net = _net(path)
    net.setInput(cv2.dnn.blobFromImage(canvas))
    raw = net.forward().reshape(-1, 5 + len(COCO))
    score = raw[:, 4:5] * raw[:, 5:]
    cls = score.argmax(1)
    best = score[np.arange(len(score)), cls]
    keep = best >= MIN_SCORE
    if not keep.any():
        return []
    b, cls, best = decode_yolox(raw)[keep] / r, cls[keep], best[keep]
    boxes = np.hstack([b[:, :2] - b[:, 2:] / 2, b[:, 2:]])
    chosen = cv2.dnn.NMSBoxesBatched(boxes.tolist(), best.tolist(), cls.tolist(), MIN_SCORE, 0.5)
    return [Found(COCO[cls[i]], float(best[i]), tuple(float(v) for v in boxes[i]))
            for i in np.asarray(chosen).ravel()]


def _iou(a: Found, b: Found) -> float:
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / (aw * ah + bw * bh - iw * ih)


def detect_objects(img: np.ndarray, backend: Backend = "auto") -> tuple[list[Found], str]:
    """Objects in linear working-space `img`, largest first, and what found them.

    backend: "model" downloads the weights on first use; "auto" uses them when cached;
    "rule" (and "auto" without weights) finds nothing: by = "disabled" | "none". When the
    whole photo shows nothing large, overlapping quarters are searched too, for a small bird
    in a big frame."""
    if backend == "rule":
        return [], "disabled"
    path = model_path()
    if not path.exists():
        if backend != "model":
            return [], "none"
        path = segment.fetch(YOLOX_URL, YOLOX_SHA256, path)
    h, w = img.shape[:2]
    s = min(1.0, 2 * SIDE / max(h, w))
    small = img if s >= 1 else cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                                          interpolation=cv2.INTER_AREA)
    bgr = np.ascontiguousarray((np.clip(to_display(np.asarray(small, np.float32)), 0, 1) * 255
                                + 0.5).astype(np.uint8)[..., ::-1])
    sh, sw = bgr.shape[:2]
    found = _run(bgr, path)
    if max(sh, sw) > SIDE and not any(f.area > 0.02 * sh * sw for f in found):
        tw, th = round(0.6 * sw), round(0.6 * sh)
        for y0 in (0, sh - th):
            for x0 in (0, sw - tw):
                for f in _run(np.ascontiguousarray(bgr[y0:y0 + th, x0:x0 + tw]), path):
                    f.box = (f.box[0] + x0, f.box[1] + y0, *f.box[2:])
                    twin = next((g for g in found if g.label == f.label and _iou(f, g) > 0.3),
                                None)
                    if twin is None:
                        found.append(f)
                    elif f.score > twin.score:
                        found[found.index(twin)] = f
    out = []
    for f in found:
        x0, y0 = max(0.0, f.box[0] / sw), max(0.0, f.box[1] / sh)
        x1 = min(1.0, (f.box[0] + f.box[2]) / sw)
        y1 = min(1.0, (f.box[1] + f.box[3]) / sh)
        if x1 > x0 and y1 > y0:
            out.append(Found(f.label, f.score, (x0, y0, x1 - x0, y1 - y0)))
    return sorted(out, key=lambda f: -f.area), "model"


def main_subject(objs: list[Found]) -> Found | None:
    """The object a viewer looks at first: large, near the centre, alive."""
    def rank(f: Found) -> float:
        cx, cy = f.box[0] + f.box[2] / 2, f.box[1] + f.box[3] / 2
        central = 1 - 0.6 * min(1.0, np.hypot(cx - 0.5, cy - 0.5) / 0.7)
        alive = 1.0 if f.label == "person" or f.label in ANIMALS else 0.4
        return f.score * np.sqrt(f.area) * central * alive

    return max(objs, key=rank, default=None)


def object_mask(img: np.ndarray, box: tuple[float, float, float, float],
                backend: Backend = "auto") -> np.ndarray:
    """Soft mask (H x W float32, 0..1) of the object inside `box` of linear `img`."""
    if backend == "model":
        segment.download()
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    x, y, bw, bh = box
    mx, my = 0.25 * bw, 0.25 * bh  # some background on every side
    x0, x1 = int(max(0, (x - mx) * w)), int(np.ceil(min(1, x + bw + mx) * w))
    y0, y1 = int(max(0, (y - my) * h)), int(np.ceil(min(1, y + bh + my) * h))
    out = np.zeros((h, w), np.float32)
    part = img[y0:y1, x0:x1]
    ph, pw = part.shape[:2]
    if min(ph, pw) < 8:
        return out
    if backend != "rule" and segment.ready():
        inner = ((x * w - x0) / pw, (y * h - y0) / ph, bw * w / pw, bh * h / ph)
        out[y0:y1, x0:x1] = segment.segment(part, box=inner)
        return out
    s = min(1.0, WORK_SIDE / max(ph, pw))
    sw, sh = max(8, round(pw * s)), max(8, round(ph * s))
    small = cv2.resize(part, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1 else part
    disp = np.clip(to_display(small), 0, 1).astype(np.float32)
    bgr = np.ascontiguousarray((disp * 255 + 0.5).astype(np.uint8)[..., ::-1])
    sh, sw = bgr.shape[:2]
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32) + 0.5
    # position inside the box, -1..1 from edge to edge
    u = ((xx / sw * pw + x0) / w - x) / max(bw, 1e-6) * 2 - 1
    v = ((yy / sh * ph + y0) / h - y) / max(bh, 1e-6) * 2 - 1
    inside = np.maximum(np.abs(u), np.abs(v)) <= 1.04
    seeds = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    seeds[inside] = cv2.GC_PR_BGD
    seeds[np.hypot(u, v) < 0.9] = cv2.GC_PR_FGD
    if (seeds == cv2.GC_BGD).sum() < 50:  # the object fills the picture
        seeds[inside & (np.maximum(np.abs(u), np.abs(v)) > 0.97)] = cv2.GC_BGD
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(bgr, seeds, None, np.zeros((1, 65)), np.zeros((1, 65)), 5,
                    cv2.GC_INIT_WITH_MASK)
        fg = ((seeds == cv2.GC_FGD) | (seeds == cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:  # one side has no colours to learn: keep the ellipse
        fg = (np.hypot(u, v) < 0.9).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        fg = (np.hypot(u, v) < 0.9).astype(np.uint8)
    else:
        size = stats[1:, cv2.CC_STAT_AREA]
        keep = np.concatenate([[False], size >= 0.1 * size.max()])
        fg = _fill_holes(keep[lab].astype(np.uint8), 0.02)
    m = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 0.8)
    out[y0:y1, x0:x1] = segment.full_size(m, part)
    return out


def _fill_holes(fg: np.ndarray, max_share: float) -> np.ndarray:
    """Close small holes (a pale cheek, a bright eye) but not large see-through gaps."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - fg, connectivity=4)
    limit = max_share * fg.sum()
    h, w = fg.shape
    out = fg.copy()
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area <= limit and x > 0 and y > 0 and x + bw < w and y + bh < h:
            out[lab == i] = 1
    return out
