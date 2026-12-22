"""Birds: where the bird, its head and its eye are, and masks for each (issue #118).

    birds, by = detect_birds(img)            # best first; by = "model" | "rule" | "none"
    masks = bird_masks(img, birds[0])        # bird, bird_head, bird_eye, background

The object detector (lumora.masks.objects) finds the bird. The eye is found without a model:
the small round spot inside the bird that is darker than its surroundings on every side,
with a catchlight as further evidence, away from the middle of the body. The head is the part
of the bird around the eye. A wrong eye would mislead culling and retouching, so when no spot
is convincing the bird simply has no visible eye, and no head or eye mask.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb
from lumora.masks.objects import Backend, Found, detect_objects, object_mask

BIRD_NAMES = ("bird", "bird_head", "bird_eye", "background")
WORK = 420  # longer side of the bird while looking for the eye
MIN_EYE = 0.45  # confidence from which a spot counts as the eye
HEAD_R = 7.0  # head radius in eye radii, and its limits as shares of the bird's length
HEAD_RANGE = (0.09, 0.22)


@dataclass
class Eye:
    """x, y: 0..1 of the image. r: radius as a share of the image's longer side."""

    x: float
    y: float
    r: float
    score: float


@dataclass
class Bird:
    box: tuple[float, float, float, float]
    score: float
    eye: Eye | None = None
    head: tuple[float, float, float] | None = None  # x, y, radius, like the eye
    faces: int = 0  # -1 looks to the left, 1 to the right, 0 unknown
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_json(self) -> dict:
        def r4(v):
            return [round(float(x), 4) for x in v]

        return {"box": r4(self.box), "score": round(self.score, 3),
                "eye": {k: round(v, 4) for k, v in asdict(self.eye).items()} if self.eye
                else None, "head": r4(self.head) if self.head else None,
                "faces": {-1: "left", 0: "unknown", 1: "right"}[self.faces]}


def detect_birds(img: np.ndarray, backend: Backend = "auto", assume: bool = False,
                 found: tuple[list[Found], str] | None = None) -> tuple[list[Bird], str]:
    """Birds in linear working-space `img`, the largest and clearest first.

    assume: the photo is known to show a bird. Without the detector's weights the bird is
    then guessed from what is sharp and stands out (by = "rule"); otherwise nothing is.
    found: the result of detect_objects, when the caller already has it."""
    objs, by = found or detect_objects(img, backend)
    birds = [Bird(f.box, f.score) for f in objs if f.label == "bird" and f.score >= 0.4]
    if not birds and assume and by != "model":
        box = _guess(img)
        birds, by = ([Bird(box, 0.3)], "rule") if box else ([], "rule")
    birds.sort(key=lambda b: -b.score * np.sqrt(b.box[2] * b.box[3]))
    for b in birds[:4]:
        b.mask = object_mask(img, b.box, backend)
        _find_eye(img, b)
    return birds, by


def bird_masks(img: np.ndarray, bird: Bird) -> dict[str, np.ndarray]:
    """bird, background (= 1 - bird) and, with a visible eye, bird_head and bird_eye."""
    h, w = img.shape[:2]
    m = bird.mask if bird.mask is not None else object_mask(img, bird.box)
    out = {"bird": m, "background": 1.0 - m}
    if bird.eye is None or bird.head is None:
        return out
    side = max(h, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5

    def disc(x, y, r, soft):
        d = np.hypot(xx - x * w, yy - y * h) / max(r * side, 1e-6)
        return np.clip((1 + soft - d) / (2 * soft), 0, 1)

    out["bird_head"] = (disc(*bird.head, 0.15) * m).astype(np.float32)
    e = bird.eye
    # the detector's outline may skip a dark eye; the eye is part of the bird all the same
    out["bird_eye"] = np.minimum(disc(e.x, e.y, 1.25 * e.r, 0.25), out["bird_head"])
    return out


# ---- the eye ----------------------------------------------------------------------------------

def _disc(r: float) -> np.ndarray:
    n = int(np.ceil(r))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    k = np.clip(r + 0.5 - np.hypot(xx, yy), 0, 1).astype(np.float32)
    return k / k.sum()


def _crop(img: np.ndarray, bird: Bird):
    """The bird with a margin at WORK size: display luminance, mask, and the way back."""
    h, w = img.shape[:2]
    x, y, bw, bh = bird.box
    mx, my = 0.06 * bw, 0.06 * bh
    x0, x1 = int(max(0, (x - mx) * w)), int(np.ceil(min(1, x + bw + mx) * w))
    y0, y1 = int(max(0, (y - my) * h)), int(np.ceil(min(1, y + bh + my) * h))
    s = WORK / max(x1 - x0, y1 - y0)
    size = (max(8, round((x1 - x0) * s)), max(8, round((y1 - y0) * s)))
    inter = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    lum = np.clip(luminance(np.ascontiguousarray(img[y0:y1, x0:x1])), 0, 1)
    d = linear_to_srgb(cv2.resize(lum.astype(np.float32), size, interpolation=inter))
    m = cv2.resize(np.ascontiguousarray(bird.mask[y0:y1, x0:x1]), size,
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return np.clip(d, 0, 1).astype(np.float32), m, (x0, y0, s)


def _find_eye(img: np.ndarray, bird: Bird) -> None:
    d, m, (x0, y0, s) = _crop(img, bird)
    if m.sum() < 400:
        return
    best = _best_spot(d, m)
    if best is None or best[3] < MIN_EYE:
        return
    h, w = img.shape[:2]
    side = max(h, w)
    ex, ey, r, conf = best
    bird.eye = Eye((ex / s + x0) / w, (ey / s + y0) / h, r / s / side, conf)
    solid = (m > 0.5).astype(np.uint8)
    yy, xx = np.nonzero(solid)
    length = np.sqrt(solid.sum()) * 1.6
    hr = float(np.clip(HEAD_R * r, HEAD_RANGE[0] * length, HEAD_RANGE[1] * length))
    # the head lies around the eye, inside the bird: its centre is the bird's own around there
    near = np.hypot(xx - ex, yy - ey) < hr
    cx = 0.5 * ex + 0.5 * float(xx[near].mean()) if near.any() else ex
    cy = 0.5 * ey + 0.5 * float(yy[near].mean()) if near.any() else ey
    bird.head = ((cx / s + x0) / w, (cy / s + y0) / h, hr / s / side)
    # it looks away from its body
    off = (ex - float(xx.mean())) / max(float(np.ptp(xx)), 1.0)
    bird.faces = 0 if abs(off) < 0.08 else (1 if off > 0 else -1)


def _best_spot(d: np.ndarray, m: np.ndarray) -> tuple[float, float, float, float] | None:
    """(x, y, radius, confidence 0..1) of the most eye-like spot of the masked picture."""
    area = float((m > 0.5).sum())
    size = np.sqrt(area)
    k = int(0.05 * size) | 1  # an eye the outline left out belongs to the bird
    solid = cv2.morphologyEx((m > 0.5).astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    yy, xx = np.nonzero(m > 0.5)
    cx, cy = float(xx.mean()), float(yy.mean())
    gy, gx = np.mgrid[0:d.shape[0], 0:d.shape[1]].astype(np.float32)
    away = np.hypot(gx - cx, gy - cy) / size
    up = (cy - gy) / size
    place = np.clip(0.35 + 0.65 * away, 0, 1) * np.clip(0.75 + 0.6 * up, 0.15, 1.1)
    best = None
    for r in np.geomspace(max(2.0, 0.012 * size), 0.075 * size, 9):
        inner = cv2.filter2D(d, -1, _disc(0.8 * r))
        patch = cv2.filter2D(d, -1, _disc(0.45 * r))
        sides = []
        for a in np.arange(8) * np.pi / 4:
            shift = np.float32([[1, 0, -1.75 * r * np.cos(a)], [0, 1, -1.75 * r * np.sin(a)]])
            side = cv2.warpAffine(patch, shift, d.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
            # background beside a beak or a wing tip is no evidence for an eye
            on = cv2.warpAffine(solid, shift, d.shape[::-1], flags=cv2.INTER_NEAREST)
            sides.append(np.where(on > 0, side, np.minimum(side, inner)))
        ring = np.sort(np.stack(sides), axis=0)
        dark = ring[1] - inner  # darker than nearly every side: a spot, not an edge or a line
        rel = dark / (ring[4] + 0.08)
        low = np.clip((0.55 - inner) / 0.3, 0, 1)
        n = int(np.ceil(r)) * 2 + 1
        shine = (cv2.dilate(d, (_disc(0.7 * r) > 0).astype(np.uint8))
                 - cv2.erode(d, np.ones((n, n), np.uint8)))
        light = np.clip((shine - 0.15) / 0.35, 0, 1)
        score = np.clip(rel / 0.45, 0, 1) * low * place * (0.75 + 0.25 * light) * (solid > 0)
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        v = float(score[y, x])
        if best is None or v > best[3]:
            best = (float(x), float(y), float(r), v)
    return best


# ---- without a detector -------------------------------------------------------------------------

def _guess(img: np.ndarray) -> tuple[float, float, float, float] | None:
    """Box of what is sharp and stands out, for a photo known to show a bird."""
    h, w = img.shape[:2]
    s = min(1.0, 384 / max(h, w))
    small = cv2.resize(np.asarray(img, np.float32), (max(8, round(w * s)), max(8, round(h * s))),
                       interpolation=cv2.INTER_AREA)
    y = linear_to_srgb(np.clip(luminance(small), 0, 1)).astype(np.float32)
    detail = cv2.GaussianBlur(np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.5)), (0, 0), 5)
    edge = np.concatenate([small[:4].reshape(-1, 3), small[-4:].reshape(-1, 3),
                           small[:, :4].reshape(-1, 3), small[:, -4:].reshape(-1, 3)])
    far = np.linalg.norm(np.cbrt(small) - np.cbrt(np.median(edge, axis=0)), axis=2)
    sal = detail / max(float(detail.max()), 1e-6) + far / max(float(far.max()), 1e-6)
    if float(detail.max()) < 0.004 and float(far.max()) < 0.05:
        return None
    t = float(sal.min() + 0.5 * (np.percentile(sal, 99.5) - sal.min()))
    n, _, stats, _ = cv2.connectedComponentsWithStats((sal > t).astype(np.uint8))
    if n < 2:
        return None
    x, yy, bw, bh, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    sh, sw = small.shape[:2]
    return x / sw, yy / sh, bw / sw, bh / sh
