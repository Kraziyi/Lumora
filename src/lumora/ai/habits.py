"""What the photographer's finished photos have in common, learned from examples.

    learn("raw/", "finished/")            # pairs by file name; photos are only read
    load("landscape")                     # [Habit("light", -0.35, ...), ...]

Every finished photo is laid over the camera's picture of its original (crops and
straightening are found first), and the same six things are measured on both: light, deep
tones, highlights, contrast, colour, warmth. A difference that most photos share is a habit;
one that varies is the photographer's judgement of the scene and is left alone.

The profile is a small file of numbers in the user's configuration folder: no pictures, names
or paths. The natural finish sees the habits as a direction (docs/ai-core.md); a crafted
finish does not, and landscapes and portraits are learned apart.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

Kind = Literal["landscape", "portrait"]
FILE = "habits.json"
VERSION = "lumora.habits/1"
SIDE = 768
MIN_PHOTOS = 5
AGREE = 0.75  # share of the photos that go the same way
UNEDITED = 0.012  # mean difference of two sRGB pictures that only differ by compression
FINISHED = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic"}

# name -> (smallest value worth a word, (word when lower, word when higher), number format)
ASPECTS: dict[str, tuple[float, tuple[str, str], str]] = {
    "light": (0.1, ("darker", "brighter"), "{:.2f} stops"),
    "deep_tones": (0.015, ("deeper darkest tones", "lifted darkest tones"), "{:.2f} luma"),
    "highlights": (0.03, ("lower highlights", "higher highlights"), "{:.2f} luma"),
    "contrast": (8.0, ("less contrast", "more contrast"), "{:.0f} %"),
    "colour": (8.0, ("less colour", "more colour"), "{:.0f} %"),
    "warmth": (0.08, ("cooler", "warmer"), "{:.2f} stops of red against blue"),
}


@dataclass
class Habit:
    name: str
    value: float  # the median over the photos
    low: float  # half of the photos lie between low and high
    high: float
    photos: int
    kind: str = "landscape"


# ---- measuring -----------------------------------------------------------------------------

def _linear(d: np.ndarray) -> np.ndarray:
    return np.where(d <= 0.04045, d / 12.92, ((d + 0.055) / 1.055) ** 2.4)


def _luma(d: np.ndarray) -> np.ndarray:
    return d @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def difference(before: np.ndarray, after: np.ndarray, valid: np.ndarray | None = None
               ) -> dict[str, float]:
    """How `after` differs from `before` (sRGB display, same place in every pixel)."""
    if valid is None:
        valid = np.ones(before.shape[:2], bool)
    a, b = (np.clip(x[valid], 0, 1).astype(np.float32) for x in (before, after))
    la, lb = _linear(a), _linear(b)
    ya, yb = _luma(la), _luma(lb)
    # black and burnt-out places say nothing about the exposure
    mid = (ya > 0.004) & (ya < 0.9) & (yb < 0.97)
    if mid.sum() < 0.1 * mid.size:
        mid = np.ones_like(mid)
    stops = np.log2(np.maximum(yb[mid], 1e-4) / np.maximum(ya[mid], 1e-4))
    warm = [np.log2(np.maximum(x[mid, 0], 1e-3) / np.maximum(x[mid, 2], 1e-3))
            for x in (la, lb)]
    da, db = _luma(a), _luma(b)

    def spread(y: np.ndarray) -> float:  # in stops, so that a darker copy measures the same
        lo, hi = np.percentile(np.log2(np.maximum(y, 0.002)), [15, 85])
        return float(hi - lo)

    def colour(x: np.ndarray) -> float:  # share of the light that is not grey
        x = x[mid]
        return float((x.max(1) - x.min(1)).sum() / max(float(x.max(1).sum()), 1e-6))

    out = {
        "light": np.median(stops),
        "deep_tones": np.percentile(db, 5) - np.percentile(da, 5),
        "highlights": np.percentile(db, 95) - np.percentile(da, 95),
        "contrast": 100 * (spread(yb) / max(spread(ya), 0.2) - 1),
        "colour": 100 * (colour(lb) / max(colour(la), 0.03) - 1),
        "warmth": np.median(warm[1] - warm[0]),
    }
    return {k: round(float(v), 3) for k, v in out.items()}


def _fit(d: np.ndarray, side: int = SIDE) -> np.ndarray:
    from lumora.ai.request import downscale

    return np.clip(downscale(np.asarray(d, np.float32), side), 0, 1)


def _grey(d: np.ndarray) -> np.ndarray:
    g = (_luma(d) * 255).astype(np.uint8)
    return cv2.createCLAHE(3.0, (8, 8)).apply(g)


def _alike(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    """Correlation of the brightness order: grading keeps it, another picture does not."""
    x, y = (cv2.GaussianBlur(_luma(v), (0, 0), 3)[valid][::7] for v in (a, b))
    rx, ry = (np.argsort(np.argsort(v)).astype(np.float64) for v in (x, y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(rx) > 50 else 0.0


def _is_crop(move: np.ndarray) -> bool:
    """Turned by less than 20 degrees and enlarged at most five times."""
    scale = float(np.hypot(move[0, 0], move[1, 0]))
    turn = abs(float(np.degrees(np.arctan2(move[1, 0], move[0, 0]))))
    return 0.5 < scale < 5 and turn < 20


def lay_over(camera: np.ndarray, finished: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(`camera` moved onto `finished`, `finished`, where both exist), None when they do not
    show the same picture."""
    cam, fin = _fit(camera), _fit(finished)
    h, w = fin.shape[:2]
    tries = []
    sift = cv2.SIFT_create(2000)
    (ka, fa), (kb, fb) = (sift.detectAndCompute(_grey(x), None) for x in (cam, fin))
    if fa is not None and fb is not None and min(len(ka), len(kb)) >= 12:
        pairs = cv2.BFMatcher().knnMatch(fb, fa, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) >= 12:
            src = np.float32([ka[m.trainIdx].pt for m in good])
            dst = np.float32([kb[m.queryIdx].pt for m in good])
            cv2.setRNGSeed(0)
            move, ok = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3.0)
            if move is not None and ok.sum() >= 6 and _is_crop(move):
                # few points in common (calm skies): the overlay itself has to convince
                tries.append((move, 0.7 if ok.sum() >= max(10, 0.3 * len(good)) else 0.9))
    if abs(np.log((cam.shape[1] / cam.shape[0]) / (w / h))) < 0.02:  # not cropped
        tries.append((np.float64([[w / cam.shape[1], 0, 0], [0, h / cam.shape[0], 0]]), 0.7))
    for move, least in tries:
        moved = cv2.warpAffine(cam, move, (w, h), flags=cv2.INTER_AREA)
        inside = cv2.warpAffine(np.ones(cam.shape[:2], np.float32), move, (w, h)) > 0.99
        if inside.mean() > 0.6 and _alike(moved, fin, inside) > least:
            return moved, fin, inside
    return None


# ---- pairs of files ------------------------------------------------------------------------

def _original_of(name: str, originals: dict[str, Path]) -> Path | None:
    """IMG_1-Edit, IMG_1_2 and "IMG_1 (1)" belong to IMG_1; IMG_10 does not."""
    stem = name.lower()
    for end in range(len(stem), 0, -1):
        if stem[:end] in originals and (end == len(stem) or not stem[end].isalnum()):
            return originals[stem[:end]]
    return None


def camera_picture(path: Path) -> np.ndarray | None:
    """The camera's picture of an original, sRGB display values."""
    from lumora.core.io import read_image, to_display
    from lumora.core.raw import embedded_preview, is_raw

    if is_raw(path):
        return embedded_preview(path)
    return to_display(_fit_linear(read_image(path).data))


def _fit_linear(data: np.ndarray) -> np.ndarray:
    from lumora.ai.request import downscale

    return downscale(np.asarray(data, np.float32), 2 * SIDE)


def _pairs(originals: Path, finished: Path) -> tuple[list[tuple[Path, Path]], list[dict]]:
    from lumora.core.raw import is_raw

    files = sorted(p for p in originals.iterdir() if p.is_file())
    known: dict[str, Path] = {}
    for p in files:
        if is_raw(p) or p.suffix.lower() in FINISHED:
            old = known.get(p.stem.lower())
            if old is None or (is_raw(p) and not is_raw(old)):
                known[p.stem.lower()] = p
    pairs, skipped = [], []
    for p in sorted(finished.iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in FINISHED:
            continue
        o = _original_of(p.stem, known)
        if o is None or o == p:
            skipped.append({"file": p.name, "reason": "no original with this name"})
        else:
            pairs.append((o, p))
    return pairs, skipped


# ---- the profile ---------------------------------------------------------------------------

def profile_path() -> Path:
    from lumora.ai.config import user_config_path

    return user_config_path().with_name(FILE)


def _read() -> dict[str, dict[str, Any]]:
    """{photo key: {"kind", "values"}}; empty when there is no usable profile."""
    try:
        data = json.loads(profile_path().read_text(encoding="utf-8"))
        return {k: {"kind": str(v["kind"]),
                    "values": {n: float(v["values"][n]) for n in ASPECTS}}
                for k, v in data["photos"].items()} if data["version"] == VERSION else {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def forget() -> bool:
    """Delete the profile. True when there was one."""
    p = profile_path()
    if not p.exists():
        return False
    p.unlink()
    return True


def load(kind: Kind = "landscape") -> list[Habit]:
    """The habits the learned photos of this kind agree on."""
    rows = [v["values"] for v in _read().values() if v["kind"] == kind]
    if len(rows) < MIN_PHOTOS:
        return []
    out = []
    for name, (least, _, _) in ASPECTS.items():
        v = np.array([r[name] for r in rows])
        mid = float(np.median(v))
        if abs(mid) >= least and (np.sign(v) == np.sign(mid)).mean() >= AGREE:
            low, high = np.percentile(v, [25, 75])
            out.append(Habit(name, round(mid, 3), round(float(low), 3), round(float(high), 3),
                             len(rows), kind))
    return out


def learn(originals: Path | str, finished: Path | str, kind: Kind = "landscape"
          ) -> dict[str, Any]:
    """Measure every finished photo in `finished` against its original in `originals` and add
    it to the profile. Learning a photo again replaces what was known of it."""
    originals, finished = Path(originals), Path(finished)
    for d in (originals, finished):
        if not d.is_dir():
            raise NotADirectoryError(f"{d} is not a folder")
    pairs, skipped = _pairs(originals, finished)
    photos, learned = _read(), set()
    for orig, done in pairs:
        reason, values = _measure_pair(orig, done)
        if values is None:
            skipped.append({"file": done.name, "reason": reason})
            continue
        key = hashlib.sha256(str(orig.resolve()).encode("utf-8")).hexdigest()[:16]
        photos[key] = {"kind": kind, "values": values}
        learned.add(key)
    if learned:
        p = profile_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        tmp.write_text(json.dumps({"version": VERSION, "photos": photos}, indent=1),
                       encoding="utf-8")
        tmp.replace(p)
    found = load(kind)
    have = sum(v["kind"] == kind for v in photos.values())
    if found:
        message = describe(found)
    elif have < MIN_PHOTOS:
        message = f"{have} {kind} photos so far; it takes at least {MIN_PHOTOS} to see a habit"
    else:
        message = f"the {have} {kind} photos share no clear habit"
    return {"learned_from": len(learned), "kind": kind, "photos": have,
            "habits": [asdict(h) for h in found], "message": message, "skipped": skipped}


def _measure_pair(orig: Path, done: Path) -> tuple[str, dict[str, float] | None]:
    from lumora.core.io import read_image, to_display

    try:
        cam = camera_picture(orig)
        fin = to_display(_fit_linear(read_image(done).data))
    except Exception as e:  # noqa: BLE001 - one unreadable file must not stop the others
        return f"cannot be read ({type(e).__name__})", None
    if cam is None:
        return "the original has no camera picture inside", None
    both = lay_over(cam, fin)
    if both is None:
        return "does not show the same picture as its original", None
    a, b, inside = both
    if np.abs(a - b)[inside].mean() < UNEDITED:
        return "unedited: the same as the camera's picture", None
    return "", difference(a, b, inside)


# ---- telling the AI ------------------------------------------------------------------------

def _say(name: str, value: float) -> str:
    _, (lower, higher), fmt = ASPECTS[name]
    return f"{lower if value < 0 else higher} by {fmt.format(abs(value))}"


def describe(found: list[Habit], now: dict[str, float] | None = None) -> str:
    """The habits in words, each with its usual range; with `now`, how far this edit is."""
    if not found:
        return ""
    lines = [f"Against the camera's picture, the photographer's {found[0].photos} finished "
             f"{found[0].kind} photos are usually:"]
    for h in found:
        fmt = ASPECTS[h.name][2].split(" ")[0]
        line = (f"- {_say(h.name, h.value)} (half of them between "
                f"{'+' if h.low > 0 else '-'}{fmt.format(abs(h.low))} and "
                f"{'+' if h.high > 0 else '-'}{fmt.format(abs(h.high))})")
        if now is not None:
            v = now.get(h.name, 0.0)
            line += f"; this edit so far: {'+' if v >= 0 else '-'}{fmt.format(abs(v))}"
        lines.append(line)
    return "\n".join(lines)
