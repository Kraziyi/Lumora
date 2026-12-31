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

- "face": soft ellipse from hairline to chin, widened over the temples; "brows": the
  brows the photo shows (a dark band above each eye, followed out to its fading tail),
  else ellipses from the eyes; "skin": pixels whose colour matches skin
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
LIT_STOPS_MIN = 0.2  # ... and this many stops brighter than the sample, plus
LIT_STOPS_PER_WHITE = 0.9  # ... this many per unit of the way toward white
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


TEMPLE_Y, TEMPLE_RX, TEMPLE_RY = -0.35, 1.12, 0.65  # IOD: the head across the temples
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
    # the temples: a head is wider above the eyes than the ellipse down to the chin, and
    # the face faded out across them (Mac round 5, 9369: the bump cluster there got a third
    # of the refine strength); not down to the ears, beside and below the eyes
    face = both(face, _ellipse(lx, ly, 0.0, TEMPLE_Y, TEMPLE_RX * rx, TEMPLE_RY, 0.12))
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


BROW_SEARCH = (-0.9, -0.16)  # IOD, along the face: where a brow can lie above the eye
BROW_DARK = 0.12  # log2 darker than the skin round it: a brow's hair, not skin
BROW_SEED = 0.25  # ... clearly darker: the brow's body, where the search starts
BROW_FIT = 0.07  # IOD: a column's darkest point this close to the arc is the brow
BROW_TAIL_AROUND = 0.06  # IOD: the skin round a tail's thin band
BROW_TAIL_DARK = 0.04  # log2 darker than that: still the brow


def _fit_brows(ly_img: np.ndarray, skin_like: np.ndarray, f: _Frame, turn: float
               ) -> np.ndarray | None:
    """The brows the photo shows (Mac round 5, 9369: the ellipse placed from the eyes sat
    below the real brow and covered only its inner part, so the faint tail was smoothed as
    skin). Per column of the face above each eye, the first clearly dark band against the
    skin round it (the hair above can be darker); a line fitted through the brow's body,
    robustly, then followed column by column out to the tail and in to the head while a
    thin faint band stays on it. None when no clear brow is found (fair brows): the
    ellipses stay."""
    iod = f.iod
    # against the skin round it only: dark hair beyond the temple would make it look bright
    sig = max(1.0, 0.2 * iod)
    wgt = np.clip(skin_like, 0, 1).astype(np.float32)
    ref = cv2.GaussianBlur(ly_img * wgt, (0, 0), sig) / np.maximum(
        cv2.GaussianBlur(wgt, (0, 0), sig), 1e-3)
    d = np.where(cv2.GaussianBlur(wgt, (0, 0), sig) > 0.05, ly_img - ref, 0.0)
    d = cv2.GaussianBlur(d, (0, 0), max(0.6, 0.025 * iod))
    # a fading tail is a thin, faint band: darker than the skin just round it
    sig_t = max(1.0, BROW_TAIL_AROUND * iod)
    fine = ly_img - cv2.GaussianBlur(ly_img * wgt, (0, 0), sig_t) / np.maximum(
        cv2.GaussianBlur(wgt, (0, 0), sig_t), 1e-3)
    fine = np.where(cv2.GaussianBlur(wgt, (0, 0), sig_t) > 0.05, fine, 0.0)
    fine = cv2.GaussianBlur(fine, (0, 0), max(0.6, 0.012 * iod))
    h, w = d.shape
    out = np.zeros((h, w), np.float32)
    rows = np.linspace(*BROW_SEARCH, 49)
    found = 0
    for sg in (-1, 1):
        reach = 1.15 * ((1.0 + TURN_GROW * abs(turn)) if sg * turn < 0 else 1.0)
        cols = sg * np.linspace(0.1, reach, 40)
        gx, gy = np.meshgrid(cols, rows)
        px = f.cx + iod * (gx * f.ux - gy * f.uy)
        py = f.cy + iod * (gx * f.uy + gy * f.ux)
        inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        prof = cv2.remap(d, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        prof = np.where(inside, prof, 0.0)
        tail = np.where(inside, cv2.remap(fine, px.astype(np.float32), py.astype(np.float32),
                                          cv2.INTER_LINEAR), 0.0)
        # per column the first clear valley above the eye: the hair above the brow can be
        # darker still, but the brow comes first
        valley = (prof[1:-1] < prof[:-2]) & (prof[1:-1] <= prof[2:]) & (-prof[1:-1] > BROW_SEED)
        valley = np.vstack([np.zeros((1, len(cols)), bool), valley,
                            np.zeros((1, len(cols)), bool)])
        last = len(rows) - 1 - np.argmax(valley[::-1], 0)
        at = np.where(valley.any(0), last, prof.argmin(0))
        depth = np.where(valley.any(0), -prof[at, np.arange(len(cols))], 0.0)
        # seed: the brow's body above the eye, the darkest band there
        body = np.nonzero((np.abs(cols) >= 0.25) & (np.abs(cols) <= 0.6)
                          & (depth > BROW_DARK))[0]
        if len(body) < 6:
            continue
        x, y, dw = cols[body], rows[at[body]], depth[body]
        keep = np.ones(len(x), bool)
        for _ in range(4):  # robust: columns off the arc drop out
            c = np.polyfit(x[keep], y[keep], 1, w=dw[keep])
            keep = np.abs(np.polyval(c, x) - y) < BROW_FIT
            if keep.sum() < 5:
                break
        if keep.sum() < 5:
            continue
        on = np.zeros(len(cols), bool)
        yat = np.full(len(cols), np.nan)
        on[body[keep]] = True
        yat[body[keep]] = y[keep]
        step = rows[1] - rows[0]
        win = max(1, int(round(BROW_FIT / step)))
        # follow the arc out to the tail and in to the head, column by column: the darkest
        # valley near where the brow so far points (hair beyond the temple is darker, but
        # off the arc; a fading tail is only a shallow valley)
        top = int(np.min(at[body[keep]]))  # the arch's highest row
        for out_, order in ((True, range(int(body[keep].max()) + 1, len(cols))),
                            (False, range(int(body[keep].min()) - 1, -1, -1))):
            miss = 0
            last = int(at[body[keep].max()])
            for i in order:
                sel = on.copy()
                deg = 2 if sel.sum() >= 10 else 1
                c = np.polyfit(cols[sel], yat[sel], deg)
                r0 = int(round((np.polyval(c, cols[i]) - rows[0]) / step))
                lo_r, hi_r = max(1, r0 - win), min(len(rows) - 1, r0 + win + 1)
                if out_:
                    # past the arch a tail only falls toward the eye: rising again it has
                    # left the brow for the temple's hair or marks (e0e73: half a pixel
                    # of landmark shift ran the band across the temple to the hairline)
                    lo_r = max(lo_r, top, last - 1)
                if lo_r >= hi_r:
                    break
                k = lo_r + int(np.argmin(tail[lo_r:hi_r, i]))
                v = tail[k, i]
                a_ = tail[max(0, k - win - 1), i]
                b_ = tail[min(len(rows) - 1, k + win + 1), i]
                # a thin valley across the column, not an edge running on into the hair
                if -v > BROW_TAIL_DARK and v < a_ - 0.5 * BROW_TAIL_DARK \
                        and v < b_ - 0.5 * BROW_TAIL_DARK:
                    on[i], yat[i], at[i], miss = True, rows[k], k, 0
                    last = k if out_ else last
                else:
                    miss += 1
                    if miss > 2:
                        break
        idx = np.nonzero(on)[0]
        lo, hi = int(idx.min()), int(idx.max())
        if hi - lo < 6:
            continue
        c = np.polyfit(cols[on], yat[on], 2)
        # thickness: how far each column stays darker than half its darkest, round it
        half = []
        for i in idx:
            k, v = at[i], prof[at[i], i]
            if v > -BROW_DARK:
                continue
            up = k
            while up > 0 and prof[up - 1, i] < 0.5 * v:
                up -= 1
            dn = k
            while dn < len(rows) - 1 and prof[dn + 1, i] < 0.5 * v:
                dn += 1
            half.append((dn - up + 1) * step / 2)
        th = float(np.clip(np.median(half), 0.035, 0.12)) if half else 0.06
        inner, outer = sorted((abs(float(cols[lo])), abs(float(cols[hi]))))
        lx, lyy = f.local(*np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5))
        al = np.abs(lx)
        along = np.clip((al - inner) / max(outer - inner, 1e-6), 0, 1)
        thick = th * (1.25 - 0.5 * np.clip((along - 0.6) / 0.4, 0, 1))
        dist = np.abs(lyy - np.polyval(c, lx)) / thick
        span = _smooth(al, inner - 0.04, inner + 0.02) * (1 - _smooth(al, outer - 0.02,
                                                                       outer + 0.05))
        out = np.maximum(out, (1 - _smooth(dist, 0.8, 1.3)) * span * (sg * lx > 0))
        found += 1
    return out if found else None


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
        # the further toward white, the brighter it must be: sun bleaches skin only a
        # little at first (9369's near temple: under a stop brighter, a third toward
        # white), while a near-white patch must be well lit to be skin, not a pale shirt
        need = LIT_STOPS_MIN + LIT_STOPS_PER_WHITE * tc
        lit = (1.0 - _smooth(np.sqrt(m2p), 2.5, 4.0)) \
            * _smooth(-stops_below - need, -0.25, 0.25) \
            * (t <= LIT_TOWARD_WHITE) * np.clip(lit_zone, 0, 1)
        k = max(3, int(lit_body) | 1)
        broad = cv2.morphologyEx((lit > 0.5).astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        broad = cv2.dilate(broad, np.ones((3, 3), np.uint8)) > 0
        out = np.maximum(out, lit * broad)
    return out.astype(np.float32)


FRINGE_AROUND = 0.11  # IOD: how far round the strands' direction is taken
FRINGE_MANY = 0.25  # light rising and falling across this share of the strands is many
FRINGE_SMOOTH = 0.15  # IOD: ... and the strand map smoothed
FRINGE_STRANDS = 0.45  # straight and down the face this much: hair, not skin
FRINGE_RUN = 0.15  # IOD: a column of strands at least this long counts
FRINGE_WIDE = 0.6  # IOD: least width of a fringe
FRINGE_LOW = -0.1  # IOD above the eyes: how low a fringe is looked for
FRINGE_REACH = (1.6, 1.8)  # IOD: across and above the eyes


def _fringe(ly_img: np.ndarray, f: _Frame, eyes: np.ndarray, like: np.ndarray
            ) -> np.ndarray:
    """Hair hanging over the forehead (IMG_9476: a blond fringe the colour of the lit skin
    was 0.9 skin, and the skin steps blurred it): many straight strands running down the
    face, above the eyes, and everything above them up to the hairline. Skin has no such
    texture: pores are round, a forehead's lines run across it. 0..1."""
    h, w = ly_img.shape
    iod = f.iod
    b = cv2.GaussianBlur(ly_img, (0, 0), 0.7)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    ga, gb = gx * f.ux + gy * f.uy, -gx * f.uy + gy * f.ux  # across, down the face
    sa = max(1.0, FRINGE_AROUND * iod)
    jaa, jbb, jab = (cv2.GaussianBlur(v, (0, 0), sa) for v in (ga * ga, gb * gb, ga * gb))
    coh = np.sqrt((jaa - jbb) ** 2 + 4 * jab ** 2) / np.maximum(jaa + jbb, 1e-12)
    across = jaa / np.maximum(jaa + jbb, 1e-12)  # strands down the face: light varies across
    # many strands: light rises and falls across them; a single step of light (the sun's
    # edge down a temple) rises one way only
    # (one way: about 0.03 on the turned head's sunlit temple; 0.3-1 over 9476's fringe,
    # whose lower strands are few, so only a near-pure step is let go)
    many = 1 - np.abs(cv2.GaussianBlur(ga, (0, 0), sa)) / np.maximum(
        cv2.GaussianBlur(np.abs(ga), (0, 0), sa), 1e-12)
    many = np.clip(many / FRINGE_MANY, 0, 1)
    strands = cv2.GaussianBlur(coh * across * many, (0, 0), max(1.0, FRINGE_SMOOTH * iod))
    # in the face's own frame, columns down the face, 1 px apart
    wx, wy = FRINGE_REACH
    nc, nr = max(2, int(2 * wx * iod)), max(2, int((wy + FRINGE_LOW) * iod))
    gxl, gyl = np.meshgrid(np.linspace(-wx, wx, nc), np.linspace(-wy, FRINGE_LOW, nr))
    px = (f.cx + iod * (gxl * f.ux - gyl * f.uy)).astype(np.float32)
    py = (f.cy + iod * (gxl * f.uy + gyl * f.ux)).astype(np.float32)
    st = cv2.remap(strands, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                   borderValue=0.0)
    ey = cv2.remap(eyes.astype(np.float32), px, py, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    # only hair the skin's colour is at stake: dark hair is no skin already, and the
    # edge between the face and dark hair runs down the face too
    lk = cv2.remap(like.astype(np.float32), px, py, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    sel = ((st > FRINGE_STRANDS) & (ey < 0.3) & (lk > 0.5)).astype(np.uint8)
    run = max(2, int(round(FRINGE_RUN * iod)))
    k = np.ones((run, 1), np.uint8)
    sel = cv2.dilate(cv2.erode(sel, k), k)  # columns of strands long enough
    # a fringe is a broad band across the forehead, not a strip of short hair at the
    # temple (e0e73: the sunlit temple's bumps beside the sideburn)
    n, lab, st_, _ = cv2.connectedComponentsWithStats(sel, connectivity=8)
    wide = np.zeros(n, bool)
    wide[1:] = st_[1:, cv2.CC_STAT_WIDTH] >= FRINGE_WIDE * iod
    sel = wide[lab].astype(np.uint8)
    if not sel.any():
        return np.zeros((h, w), np.float32)
    # a fringe hangs from the hairline: all above its lowest strands is hair too
    low = np.where(sel.any(0), nr - 1 - np.argmax(sel[::-1], 0), -1)
    grid = (np.arange(nr)[:, None] <= low[None, :]).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    lx, lyl = f.local(xx, yy)
    mx = ((lx + wx) / (2 * wx) * (nc - 1)).astype(np.float32)
    my = ((lyl + wy) / (wy + FRINGE_LOW) * (nr - 1)).astype(np.float32)
    out = cv2.remap(grid, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0)
    return cv2.GaussianBlur(out, (0, 0), max(0.6, 0.02 * iod))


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
    ly_small = np.log2(np.maximum(luminance(small), 1e-6)).astype(np.float32)
    fringe = np.zeros((sh, sw), np.float32)
    for face in faces:
        f = _frame(face.landmarks, sw, sh)
        lx, ly = f.local(xx, yy)
        parts = _parts(f, lx, ly)
        for k, v in parts.items():
            if k != "brows":  # below: the brow the photo shows, where there is one
                acc[k] = np.maximum(acc[k], v)
        brows = parts["brows"]
        feature = np.maximum.reduce([parts["eyes"], parts["brows"], parts["lips"]])
        core = _ellipse(lx, ly, 0.0, 0.3, 0.7, 0.9, 0.05)
        sample = (core > 0.5) & (feature < 0.05)
        # a turned head's near temple lies far out in the frontal frame (9369: lx -1.6)
        lit_zone = (np.hypot(lx / 1.8, (ly - 0.4) / 1.6) < 1).astype(np.float32)
        # ... and all of the face's own reach (9369's near temple lay beyond the ellipse)
        lit_zone = np.maximum(lit_zone, (parts["face"] > 0.05).astype(np.float32))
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
            fitted = _fit_brows(ly_small, like, f, float(np.clip(f.nose[0], -0.4, 0.4)))
            if fitted is not None:
                brows = fitted
        acc["brows"] = np.maximum(acc["brows"], brows)
        if like is not None:
            fringe = np.maximum(fringe, _fringe(ly_small, f, parts["eyes"], like))
        r = np.hypot(lx, (ly - 0.6) / 1.6)  # within a few face sizes (neck, hands)
        near = np.maximum(near, 1.0 - _smooth(r, 3.0, 5.0))
    mouth = acc["lips"]
    rel_l = lab[..., 0] - np.percentile(lab[..., 0][mouth > 0.5], 50) if (mouth > 0.5).any() \
        else np.zeros_like(near)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    acc["teeth"] = mouth * _smooth(rel_l, 6.0, 14.0) * (1.0 - _smooth(chroma, 14.0, 24.0))
    acc["lips"] = mouth * (1.0 - _smooth(acc["teeth"], 0.2, 0.6))
    feature = np.maximum.reduce([acc["eyes"], acc["brows"], mouth])
    acc["skin"] = skin_c * near * (1.0 - feature) * (1.0 - fringe)
    for k_ in ("face", "forehead"):  # a fringe over the forehead is hair, not face
        acc[k_] = acc[k_] * (1.0 - fringe)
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
        if "hair" in out and fringe.any():
            big = fringe if s >= 1 else cv2.resize(fringe, (w, h),
                                                    interpolation=cv2.INTER_LINEAR)
            if "person" in pm:
                big = big * pm["person"]
            out["hair"] = np.maximum(out["hair"], big).astype(np.float32)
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



NOT_FACE_BAND = 0.03  # of the face size: how far the outline may move from the one drawn
NOT_FACE_SIDE = 512  # the outline is snapped at most this large: previews and full agree
FACE_KEYS = tuple(k for k in PORTRAIT_NAMES
                  if k not in ("person", "background", "hair", "clothes"))


def _snap_area(img: np.ndarray, poly: np.ndarray, band: float) -> np.ndarray:
    """The drawn outline `poly` (pixels of `img`) moved to the edge of what it holds:
    GrabCut, sure inside the outline shrunk by `band` and sure outside it grown by `band`,
    on the area round it at most NOT_FACE_SIDE large. uint8 0/1 at `img`'s size."""
    h, w = img.shape[:2]
    out = np.zeros((h, w), np.uint8)
    x0, y0 = np.maximum(poly.min(0) - 2 * band, 0).astype(int)
    x1, y1 = np.minimum(poly.max(0) + 2 * band + 1, (w, h)).astype(int)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return out
    s = min(1.0, NOT_FACE_SIDE / max(x1 - x0, y1 - y0))
    sw, sh = max(8, round((x1 - x0) * s)), max(8, round((y1 - y0) * s))
    part = cv2.resize(img[y0:y1, x0:x1], (sw, sh), interpolation=cv2.INTER_AREA)
    rough = np.zeros((sh, sw), np.uint8)
    cv2.fillPoly(rough, [np.round((poly - (x0, y0)) * (sw / (x1 - x0), sh / (y1 - y0)))
                         .astype(np.int32)], 1)
    b = max(1, round(band * s))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * b + 1,) * 2)
    seeds = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    seeds[cv2.dilate(rough, k) > 0] = cv2.GC_PR_BGD
    seeds[rough > 0] = cv2.GC_PR_FGD
    seeds[cv2.erode(rough, k) > 0] = cv2.GC_FGD
    disp = np.clip(to_display(part), 0, 1).astype(np.float32)
    bgr = np.ascontiguousarray((disp * 255 + 0.5).astype(np.uint8)[..., ::-1])
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(bgr, seeds, None, np.zeros((1, 65)), np.zeros((1, 65)), 5,
                    cv2.GC_INIT_WITH_MASK)
        fg = ((seeds == cv2.GC_FGD) | (seeds == cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:  # one side has no colours to learn: keep the outline drawn
        fg = rough
    fg = _fill_holes(fg)  # a nail, a crease's shadow inside the hand
    out[y0:y1, x0:x1] = cv2.resize(fg, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return out


KEEP_MAX_RADIUS = 0.02  # of the width: a kept mark's hole in the skin steps' masks
KEEP_FEATHER = 0.5  # the hole fades out over this share of its radius past it


def without_marks(masks: dict[str, np.ndarray], marks: list[tuple[float, float, float]]
                  ) -> dict[str, np.ndarray]:
    """`masks` with a soft hole at each kept mark ([x, y, radius] in 0..1 of the width) in
    the face, the skin and the face's parts, so the skin steps leave a kept mole as it is
    (9476: the skin steps faded the man's mole by the eye from 44 to 37 levels; the Mac
    cut it out of its own mask by hand). Masks are returned at their own size; others
    are the same arrays."""
    if not marks:
        return masks
    out = dict(masks)
    for name in FACE_KEYS:
        if name not in masks:
            continue
        m = np.asarray(masks[name], np.float32)
        h, w = m.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        keep = np.ones((h, w), np.float32)
        for x, y, r in marks:
            rad = max(1.0, min(r, KEEP_MAX_RADIUS) * w)
            d = np.hypot(xx + 0.5 - x * w, yy + 0.5 - y * h)
            t = np.clip((d - rad) / (KEEP_FEATHER * rad + 1.0), 0, 1)
            keep = np.minimum(keep, t * t * (3 - 2 * t))
        out[name] = (m * keep).astype(np.float32)
    return out


def without_not_face(img: np.ndarray, masks: dict[str, np.ndarray],
                     areas: list[list[tuple[float, float]]], fs: float | None = None
                     ) -> dict[str, np.ndarray]:
    """`masks` with each of `areas` (an outline of x, y in 0..1, drawn round a hand or
    finger lying over the face: retouch.not_face) taken out of the face, the skin and the
    face's parts. The outline is snapped to the hand's own edge within NOT_FACE_BAND of the
    face size (Mac, 9362: the finger's outline is broken where it meets the face, so no
    split by light could follow it). Masks are returned at their own size; others are the
    same arrays. `fs`: the face's size in pixels of `img` when the masks show only part of
    it (a crop)."""
    if not areas or "face" not in masks:
        return masks
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    face = np.asarray(masks["face"], np.float32)
    if fs is None:
        fs = float(np.sqrt((face > 0.5).sum() * (h * w) / face.size))
    if fs < 8:
        return masks
    cut = np.zeros((h, w), np.uint8)
    for area in areas:
        if len(area) < 3:
            continue
        poly = np.array([(x * w, y * h) for x, y in area], np.float32)
        cut |= _snap_area(img, poly, NOT_FACE_BAND * fs)
    if not cut.any():
        return masks
    keep_full = 1 - cv2.GaussianBlur(cut.astype(np.float32), (0, 0), 1.0)
    out = dict(masks)
    for name in FACE_KEYS:
        if name not in masks:
            continue
        m = np.asarray(masks[name], np.float32)
        keep = keep_full if m.shape == (h, w) else cv2.resize(
            keep_full, m.shape[1::-1], interpolation=cv2.INTER_AREA)
        out[name] = (m * keep).astype(np.float32)
    return out
