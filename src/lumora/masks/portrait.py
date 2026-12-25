"""Portrait masks: faces, skin and face parts (issues #51 stage 1, #158).

    faces, by = detect_faces(img)        # [] when there is no face; by = "model" | "rule"
    masks = portrait_masks(img, faces)   # {"skin": H x W float32 in [0, 1], "eyes": ...}

Faces come from YuNet (OpenCV Zoo, MIT; `cv2.FaceDetectorYN` in the core OpenCV package,
a 230 KB ONNX file downloaded to the cache on first use with backend="model" and used
whenever cached) or are given. Without the weights no face is found and no portrait mask
exists (OpenCV 5 dropped the Haar cascades from the main package, and a false face in a
landscape would be worse than none). Every mask is computed deterministically from the
five landmarks
(eyes, nose tip, mouth corners) and the photo's own colours, so it follows head roll and
needs no segmentation model:

- "face": soft ellipse from hairline to chin; "skin": pixels whose colour matches skin
  sampled from the face (so neck, ears and hands are included), near a face, without eyes,
  brows and lips;
- parts placed in the face's own frame (x along the eyes, y down the face, unit = the
  distance between the eyes): "eyes", "brows", "under_eyes", "smile_lines" (nasolabial
  folds), "nose", "lips", "teeth"
  (bright, low-chroma pixels inside the mouth), "cheekbones", "jaw", "forehead".

Hair, person and clothes need a segmentation model and come later (#51). Only shapes of
light and colour are ever selected here; nothing is reshaped.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from lumora.core.color import luminance, rgb_to_lab
from lumora.core.io import to_display

LIT_TOWARD_WHITE = 0.9  # sunlit skin: at most this far from its colour toward white
LIT_BODY = 0.08  # ... in areas at least this broad (IOD): not lit strands of hair
PORTRAIT_NAMES = ("face", "skin", "eyes", "brows", "under_eyes", "smile_lines", "nose", "lips",
                  "teeth", "cheekbones", "jaw", "forehead", "person", "background", "hair",
                  "clothes")
LANDMARKS = ("eye_left", "eye_right", "nose", "mouth_left", "mouth_right")  # image left/right

Backend = Literal["auto", "rule", "model"]

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
DETECT_SIDE = 1280  # faces down to ~2% of the long side
MASK_SIDE = 1024  # masks are built at most this large, then upsampled


@dataclass
class Face:
    """A face: box (x, y, w, h) and landmarks (x, y), all normalised to the image."""

    box: tuple[float, float, float, float]
    landmarks: dict[str, tuple[float, float]]
    score: float = 1.0
    source: str = "given"  # "model" (YuNet) | "given"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_landmarks(cls, landmarks: dict[str, tuple[float, float]], score: float = 1.0,
                       source: str = "given") -> Face:
        """A face from its five landmarks alone; the box is estimated from them."""
        g = _frame(landmarks, 1.0, 1.0)
        corners = [g.to_image(x, y) for x in (-1.0, 1.0) for y in (-0.95, g.chin)]
        xs, ys = zip(*corners, strict=True)
        box = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        return cls(box=box, landmarks=dict(landmarks), score=score, source=source)

    def to_json(self) -> dict:
        return asdict(self)


# ---- detection ---------------------------------------------------------------------------

def _cache_dir() -> Path:
    return Path(os.environ.get("LUMORA_CACHE") or Path.home() / ".cache" / "lumora")


def yunet_path() -> Path:
    return _cache_dir() / "face_detection_yunet_2023mar.onnx"


def _download_yunet() -> Path:
    p = yunet_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    urllib.request.urlretrieve(YUNET_URL, tmp)  # noqa: S310 - fixed https URL
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != YUNET_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"YuNet download has sha256 {digest}, expected {YUNET_SHA256}")
    tmp.replace(p)
    return p


def faces_from_yunet(rows: np.ndarray | None, w: int, h: int) -> list[Face]:
    """YuNet output rows (x, y, w, h, right eye, left eye, nose, right and left mouth
    corner, score; the subject's right is the image left) -> faces."""
    out = []
    for r in np.asarray(rows if rows is not None else [], np.float32).reshape(-1, 15):
        pts = r[4:14].reshape(5, 2) / np.array([w, h], np.float32)
        marks = {k: (float(x), float(y)) for k, (x, y) in zip(LANDMARKS, pts, strict=True)}
        out.append(Face(box=(float(r[0] / w), float(r[1] / h), float(r[2] / w),
                             float(r[3] / h)), landmarks=marks, score=float(r[14]),
                        source="model"))
    return out


def _detect_yunet(bgr: np.ndarray, path: Path, min_score: float = 0.7) -> list[Face]:
    h, w = bgr.shape[:2]
    det = cv2.FaceDetectorYN.create(str(path), "", (w, h), min_score, 0.3, 100)
    _, rows = det.detect(bgr)
    return faces_from_yunet(rows, w, h)


def detect_faces(img: np.ndarray, backend: Backend = "auto") -> tuple[list[Face], str]:
    """Faces in linear working-space `img`, largest first, and what found them.

    backend: "model" downloads YuNet on first use; "auto" uses it when cached; "rule"
    (and "auto" without cached weights) finds no faces: by = "none".
    """
    h, w = img.shape[:2]
    s = min(1.0, DETECT_SIDE / max(h, w))
    small = img if s >= 1 else cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                                          interpolation=cv2.INTER_AREA)
    bgr = np.ascontiguousarray((np.clip(to_display(small), 0, 1) * 255 + 0.5)
                               .astype(np.uint8)[..., ::-1])
    path = yunet_path()
    if backend == "model" and not path.exists():
        path = _download_yunet()
    if backend == "rule":
        return [], "disabled"
    if not path.exists():
        return [], "none"
    faces, by = _detect_yunet(bgr, path), "model"
    faces.sort(key=lambda f: -f.box[2] * f.box[3])
    return faces, by


# ---- face frame ----------------------------------------------------------------------------

@dataclass
class _Frame:
    """Face-local coordinates: origin between the eyes, x along the eyes (image right),
    y down the face, unit = interocular distance; in pixels of a w x h grid."""

    cx: float
    cy: float
    iod: float
    ux: float
    uy: float
    nose: tuple[float, float]
    mouth: tuple[float, float]
    mouth_half: float
    chin: float

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        return (self.cx + self.iod * (x * self.ux - y * self.uy),
                self.cy + self.iod * (x * self.uy + y * self.ux))

    def local(self, xx: np.ndarray, yy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = xx - self.cx, yy - self.cy
        return ((dx * self.ux + dy * self.uy) / self.iod,
                (-dx * self.uy + dy * self.ux) / self.iod)


def _frame(marks: dict[str, tuple[float, float]], w: float, h: float) -> _Frame:
    p = {k: np.array([marks[k][0] * w, marks[k][1] * h], np.float64) for k in LANDMARKS}
    el, er = p["eye_left"], p["eye_right"]
    d = er - el
    iod = max(float(np.hypot(*d)), 1e-6)
    ux, uy = d / iod
    c = (el + er) / 2
    f = _Frame(float(c[0]), float(c[1]), iod, float(ux), float(uy), (0, 0), (0, 0), 0, 0)
    mouth_l = np.array(f.local(*p["mouth_left"]))
    mouth_r = np.array(f.local(*p["mouth_right"]))
    f.nose = tuple(float(v) for v in f.local(*p["nose"]))
    f.mouth = tuple(float(v) for v in (mouth_l + mouth_r) / 2)
    f.mouth_half = float(max(abs(mouth_r[0] - mouth_l[0]) / 2, 0.15))
    f.chin = f.mouth[1] + 0.62
    return f


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _ellipse(lx, ly, x0, y0, rx, ry, soft=0.25):
    d = np.sqrt(((lx - x0) / rx) ** 2 + ((ly - y0) / ry) ** 2)
    return 1.0 - _smooth(d, 1.0 - soft, 1.0 + soft)


TURN_GROW = 2.5  # how far the near side of a turned face reaches, per unit of nose offset


def _parts(f: _Frame, lx: np.ndarray, ly: np.ndarray) -> dict[str, np.ndarray]:
    top = -0.95
    fy0, fry = (top + f.chin) / 2, (f.chin - top) / 2
    mx, my = f.mouth
    nx, ny = f.nose
    # A turned head: the nose sits toward the far eye and the near cheek and temple reach
    # further out (real-photo round 6, 9369: acne on the near temple was never searched).
    turn = float(np.clip(nx, -0.4, 0.4))
    rx = np.where(lx * turn < 0, 1.0 + TURN_GROW * abs(turn), 1.0).astype(np.float32)
    face = _ellipse(lx, ly, 0.0, fy0, rx, fry, 0.12)
    both = np.maximum
    m = {
        "face": face,
        "eyes": both(_ellipse(lx, ly, -0.5, 0, 0.27, 0.15), _ellipse(lx, ly, 0.5, 0, 0.27, 0.15)),
        "brows": both(_ellipse(lx, ly, -0.5, -0.3, 0.32, 0.11),
                      _ellipse(lx, ly, 0.5, -0.3, 0.32, 0.11)),
        "under_eyes": both(_ellipse(lx, ly, -0.5, 0.24, 0.26, 0.11),
                           _ellipse(lx, ly, 0.5, 0.24, 0.26, 0.11)),
        "nose": _ellipse(lx, ly, nx / 2, (0.12 + ny) / 2 + 0.04, 0.17,
                         max((ny - 0.12) / 2, 0.1) + 0.1),
        "lips": _ellipse(lx, ly, mx, my, f.mouth_half + 0.1, 0.19),
        "cheekbones": both(_ellipse(lx, ly, -0.62, 0.45, 0.28, 0.17),
                           _ellipse(lx, ly, 0.62, 0.45, 0.28, 0.17)),
        "forehead": _ellipse(lx, ly, 0.0, -0.62, 0.72, 0.28),
    }
    # nasolabial folds: from each nose wing to just past the mouth corner
    folds = np.zeros_like(lx)
    for sg in (-1, 1):
        ax, ay = nx + sg * 0.3, ny + 0.06
        bx, by = mx + sg * (f.mouth_half + 0.17), my + 0.15
        vx, vy = bx - ax, by - ay
        t = np.clip(((lx - ax) * vx + (ly - ay) * vy) / max(vx * vx + vy * vy, 1e-6), 0, 1)
        d = np.hypot(lx - (ax + t * vx), ly - (ay + t * vy))
        folds = np.maximum(folds, 1.0 - _smooth(d, 0.07, 0.13))
    m["smile_lines"] = folds
    inner = _ellipse(lx, ly, 0.0, fy0, 0.78, fry * 0.8, 0.12)
    m["jaw"] = face * (1 - inner) * _smooth(ly, my - 0.1, my + 0.25)
    return m


# ---- masks ---------------------------------------------------------------------------------

def _fill_holes(m: np.ndarray) -> np.ndarray:
    """`m` (uint8 0/1) with every region not connected to the image border filled."""
    pad = np.pad(m, 1).astype(np.uint8)
    flood = pad.copy()
    cv2.floodFill(flood, np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8), (0, 0), 1)
    return (pad | (1 - flood))[1:-1, 1:-1].astype(np.uint8)


def _skin_colour(img: np.ndarray, sample: np.ndarray, lit_zone: np.ndarray | None = None,
                 lit_body: int = 3) -> np.ndarray | None:
    """Likelihood that each pixel has the sampled skin's colour.

    Compared in rg chromaticity (R, G over R + G + B in linear light), which does not change
    with shading, so the shadow side of a strongly lit face stays skin; only pixels more than
    about four stops darker than the sampled skin (hair, deep shadow) are left out.

    Within `lit_zone` (round the face), skin in strong light counts too: much brighter
    than the sample, its colour runs from the skin's toward white (a sunlit temple read
    as near-white and fell out of the mask, so its acne was never looked at; 9369).
    Only broad lit areas count, at least `lit_body` pixels across: lit strands of hair
    and an eye's glint are as pale but thin (9390).
    """
    x = np.maximum(np.asarray(img, np.float32), 0)
    # Skin is red-dominant in any light a portrait is taken in; a sample reaching past the
    # face (a profile whose hidden eye sits in the sky) must not teach the sky's colour
    # (real-photo round 6).
    sample = sample & (x[..., 0] > x[..., 1]) & (x[..., 0] > x[..., 2])
    if int(sample.sum()) < 20:
        return None
    tot = x.sum(axis=2)
    rg = x[..., :2] / np.maximum(tot, 1e-6)[..., None]
    px = rg[sample]
    mu = np.median(px, axis=0)
    # spread from the bulk of the sample (lips, stubble or a strand of hair at its edge
    # would widen it to anything)
    d0 = np.hypot(*(px - mu).T)
    px = px[d0 <= max(3.0 * 1.4826 * float(np.median(d0)), 0.01)]
    cov = np.cov((px - mu).T) + np.eye(2) * 0.012 ** 2
    inv = np.linalg.inv(cov).astype(np.float32)
    d = (rg - mu.astype(np.float32)).reshape(-1, 2)
    m2 = np.einsum("ij,jk,ik->i", d, inv, d).reshape(rg.shape[:2])
    like = 1.0 - _smooth(np.sqrt(m2), 2.5, 4.0)
    y = luminance(x)
    y_s = max(float(np.median(y[sample])), 1e-6)
    stops_below = np.log2(y_s / np.maximum(y, 1e-6))
    out = like * (1.0 - _smooth(stops_below, 3.5, 4.5))
    if lit_zone is not None:
        white = np.full(2, 1 / 3, np.float32)
        v = (white - mu).astype(np.float32)
        t = ((rg - mu.astype(np.float32)) @ v) / max(float(v @ v), 1e-9)
        tc = np.clip(t, 0, LIT_TOWARD_WHITE)
        dp = (rg - (mu.astype(np.float32) + tc[..., None] * v)).reshape(-1, 2)
        m2p = np.einsum("ij,jk,ik->i", dp, inv, dp).reshape(rg.shape[:2])
        lit = (1.0 - _smooth(np.sqrt(m2p), 2.5, 4.0)) * _smooth(-stops_below, 0.7, 1.2) \
            * (t <= LIT_TOWARD_WHITE) * np.clip(lit_zone, 0, 1)
        k = max(3, int(lit_body) | 1)
        broad = cv2.morphologyEx((lit > 0.5).astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        broad = cv2.dilate(broad, np.ones((3, 3), np.uint8)) > 0
        out = np.maximum(out, lit * broad)
    return out.astype(np.float32)


def portrait_masks(img: np.ndarray, faces: list[Face],
                   names: tuple[str, ...] | list[str] | set[str] = PORTRAIT_NAMES
                   ) -> dict[str, np.ndarray]:
    """Masks of `names` (H x W float32 in [0, 1]) for `faces` in linear `img`; {} without
    faces."""
    if not faces:
        return {}
    from lumora.masks.semantic import guided_upsample

    h, w = img.shape[:2]
    s = min(1.0, MASK_SIDE / max(h, w))
    sw, sh = max(1, round(w * s)), max(1, round(h * s))
    small = img if s >= 1 else cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32) + 0.5
    acc = {k: np.zeros((sh, sw), np.float32) for k in PORTRAIT_NAMES}
    near = np.zeros((sh, sw), np.float32)
    lab = rgb_to_lab(np.asarray(small, np.float32))
    skin_c = np.zeros((sh, sw), np.float32)
    for face in faces:
        f = _frame(face.landmarks, sw, sh)
        lx, ly = f.local(xx, yy)
        parts = _parts(f, lx, ly)
        for k, v in parts.items():
            acc[k] = np.maximum(acc[k], v)
        feature = np.maximum.reduce([parts["eyes"], parts["brows"], parts["lips"]])
        core = _ellipse(lx, ly, 0.0, 0.3, 0.7, 0.9, 0.05)
        sample = (core > 0.5) & (feature < 0.05)
        # a turned head's near temple lies far out in the frontal frame (9369: lx -1.6)
        lit_zone = (np.hypot(lx / 1.8, (ly - 0.4) / 1.6) < 1).astype(np.float32)
        # not the eyes, lashes and lids included: a lit eye's white and glint are pale
        # too, and healed as skin they turned pinkish grey (9390)
        eye_k = max(3, int(round(0.25 * f.iod)) | 1)
        lit_zone *= 1.0 - (cv2.dilate((parts["eyes"] > 0.05).astype(np.uint8),
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                (eye_k, eye_k))) > 0)
        like = _skin_colour(small, sample, lit_zone,
                            max(3, int(round(LIT_BODY * f.iod))))
        if like is not None:
            skin_c = np.maximum(skin_c, like)
        r = np.hypot(lx, (ly - 0.6) / 1.6)  # within a few face sizes (neck, hands)
        near = np.maximum(near, 1.0 - _smooth(r, 3.0, 5.0))
    mouth = acc["lips"]
    rel_l = lab[..., 0] - np.percentile(lab[..., 0][mouth > 0.5], 50) if (mouth > 0.5).any() \
        else np.zeros_like(near)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    acc["teeth"] = mouth * _smooth(rel_l, 6.0, 14.0) * (1.0 - _smooth(chroma, 14.0, 24.0))
    acc["lips"] = mouth * (1.0 - _smooth(acc["teeth"], 0.2, 0.6))
    feature = np.maximum.reduce([acc["eyes"], acc["brows"], mouth])
    acc["skin"] = skin_c * near * (1.0 - feature)
    # The face-shaped parts are geometric (from five landmarks); on a profile or a
    # three-quarter view they reach past the face's outline into the background (#179).
    # Keep them on the head: skin-coloured pixels plus the features, with holes of feature
    # size closed and a thin margin.
    if skin_c.any():
        iod = max(_frame(fc.landmarks, sw, sh).iod for fc in faces)
        # Features count only where skin surrounds them: on a profile the hidden eye's
        # landmark sits in the sky in front of the nose bridge (real-photo round 6).
        k = max(3, int(round(0.45 * iod)) | 1)
        head = cv2.morphologyEx((skin_c > 0.35).astype(np.uint8), cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        head = _fill_holes(head)
        g = max(3, int(round(0.04 * iod)) | 1)
        head = cv2.dilate(head, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))
        support = cv2.GaussianBlur(head.astype(np.float32), (0, 0), max(0.6, 0.02 * iod))
        for k_ in ("face", "jaw", "cheekbones", "forehead", "nose", "under_eyes",
                   "smile_lines", "eyes", "brows", "lips", "teeth"):
            acc[k_] = acc[k_] * support
    guide = cv2.cvtColor(to_display(np.asarray(img, np.float32)), cv2.COLOR_RGB2GRAY) \
        if s < 1 else None
    out = {}
    from lumora.masks.person import PERSON_NAMES, person_masks

    wanted_person = [k for k in names if k in PERSON_NAMES]
    if wanted_person or "skin" in names:
        pm = person_masks(img, faces, acc["skin"], PERSON_NAMES)
        out.update({k: v for k, v in pm.items() if k in wanted_person})
        if "person" in pm:
            # skin-coloured pixels off the person (a warm backlit sky, a wall) are not skin
            # (real-photo round 2: the skin mask was an ellipse over the sky round the head)
            on = cv2.resize(pm["person"], (sw, sh), interpolation=cv2.INTER_AREA) \
                if s < 1 else pm["person"]
            acc["skin"] = acc["skin"] * np.clip(on, 0, 1)
    for k in names:
        if k not in acc or k in PERSON_NAMES:
            continue
        m = acc[k].astype(np.float32)
        if s < 1:
            m = guided_upsample(m, guide.astype(np.float32)) if k in ("skin", "teeth",
                                                                       "face") else \
                cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        out[k] = np.clip(m, 0, 1).astype(np.float32)
    return out
