"""What the photographer's finished photos have in common, learned from examples.

    learn("raw/", "finished/")            # pairs by file name; photos are only read
    load("landscape")                     # [Habit("light", -0.35, ...), ...]

Every finished photo is laid over the camera's picture of its original (crops and
straightening are found first), and the same things are measured on both: light, deep
tones, highlights, contrast, colour, warmth, tint. A difference that most photos share is a habit;
one that varies is the photographer's judgement of the scene and is left alone. Photos taken
together (a burst, one evening's walk) have one vote.

Many photographers finish a blue-hour peak and a street in bloom in opposite ways, so habits
are also learned for each kind of scene. Lumora does not guess the kind: the person or the AI
that looks at the photos names it, here (`name_scenes`) and for the photo being edited.

The profile is a small file in the user's configuration folder: numbers, capture times and the
names of the scenes, no pictures, file names or paths. The natural finish sees the habits as a
direction (docs/ai-core.md); a crafted finish does not, and landscapes and portraits are
learned apart.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

Kind = Literal["landscape", "portrait"]
FILE = "habits.json"
VERSION = "lumora.habits/4"
SIDE = 768
MIN_VOTES = 5  # occasions it takes to call something a general habit
PAUSE_S = 600  # a longer pause between two photos starts a new occasion
MAX_SCENES = 12
CAST_PRICE = 0.1
AGREE = 0.75  # share of the occasions that go the same way
UNEDITED = 0.012  # mean difference of two sRGB pictures that only differ by compression
FINISHED = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic"}

# name -> (smallest value worth a word, (word when lower, word when higher), number format)
ASPECTS: dict[str, tuple[float, tuple[str, str], str]] = {
    "light": (0.1, ("darker", "brighter"), "{:.2f} stops"),
    "deep_tones": (0.015, ("deeper darkest tones", "lifted darkest tones"), "{:.2f} luma"),
    "highlights": (0.03, ("lower highlights", "higher highlights"), "{:.2f} luma"),
    "contrast": (8.0, ("less contrast", "more contrast"), "{:.0f} %"),
    "colour": (8.0, ("less colour", "more colour"), "{:.0f} %"),
    "warmth": (0.1, ("cooler", "warmer"), "{:.2f} stops of red against blue"),
    "tint": (0.1, ("greener", "more magenta"), "{:.2f} stops of green"),
    # beyond the cast of the whole picture
    **{f"{part}_{name}": (0.1, tuple(f"{part[:-1]} areas {w} than the rest" for w in words), fmt)
       for part in ("lights", "darks") for name, words, fmt in (
           ("warmth", ("cooler", "warmer"), "{:.2f} stops of red against blue"),
           ("tint", ("greener", "more magenta"), "{:.2f} stops of green"))},
}


@dataclass
class Habit:
    name: str
    value: float  # the median over the photos
    low: float  # half of the photos lie between low and high
    high: float
    photos: int
    kind: str = "landscape"
    scene: str = ""  # the name the person or an AI gave this kind of scene, "" for all


# ---- measuring -----------------------------------------------------------------------------

def _linear(d: np.ndarray) -> np.ndarray:
    return np.where(d <= 0.04045, d / 12.92, ((d + 0.055) / 1.055) ** 2.4)


def _luma(d: np.ndarray) -> np.ndarray:
    return d @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def _cast(a: np.ndarray, b: np.ndarray) -> dict[str, float] | None:
    """Where the greys went, in stops. Darkening, contrast and colour strength move the
    colours a photo already has away from grey; that is one factor for all of them. Only what
    is left over is a cast. In a photo of a single colour the two cannot be told apart, and
    the factor is believed. None when too few pixels can tell."""
    # a channel at black or white says nothing about the others
    whole = (np.minimum(a, b).min(1) > 0.004) & (np.maximum(a, b).max(1) < 0.95)
    if whole.sum() < max(500, 0.02 * whole.size):
        return None
    u, v = (np.log2(x[whole].astype(np.float64)) for x in (a, b))
    u, v = u - u.mean(1, keepdims=True), v - v.mean(1, keepdims=True)
    mu, mv = u.mean(0), v.mean(0)
    # least squares of v = k u + c, with a small price on c
    keep = 1 / (1 + CAST_PRICE)
    k = ((u * v).sum(1).mean() - keep * mu @ mv) / max((u * u).sum(1).mean() - keep * mu @ mu,
                                                       1e-9)
    c = mv - k * mu
    return {"warmth": c[0] - c[2], "tint": (c[0] + c[2]) / 2 - c[1]}


def _casts(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """The cast of the whole, and how far the lightest and darkest thirds are from it."""
    none = {"warmth": 0.0, "tint": 0.0}
    out = _cast(a, b) or none
    y = _luma(a)
    low, high = np.percentile(y, [33, 67])
    for part, where in (("lights", y >= high), ("darks", y <= low)):
        own = _cast(a[where], b[where]) or out
        out |= {f"{part}_{k}": own[k] - out[k] for k in none}
    return out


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
        **_casts(la[mid], lb[mid]),
    }
    return {k: round(float(v), 3) for k, v in out.items()}


def _fit(d: np.ndarray, side: int = SIDE) -> np.ndarray:
    from lumora.core.frames import downscale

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
    from lumora.core.frames import downscale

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
    from lumora.core.config import user_config_path

    return user_config_path().with_name(FILE)


def _key(original: Path) -> str:
    return hashlib.sha256(str(original.resolve()).encode("utf-8")).hexdigest()[:16]


def _same(a: str, b: str) -> bool:
    return " ".join(a.casefold().split()) == " ".join(b.casefold().split())


def _read() -> dict[str, dict[str, Any]]:
    """{photo key: {"kind", "scene", "taken", "values"}}; empty without a usable profile."""
    try:
        data = json.loads(profile_path().read_text(encoding="utf-8"))
        return {k: {"kind": str(v["kind"]), "scene": str(v.get("scene") or ""),
                    "taken": None if v.get("taken") is None else float(v["taken"]),
                    "values": {n: float(v["values"][n]) for n in ASPECTS}}
                for k, v in data["photos"].items()} if data["version"] == VERSION else {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _write(photos: dict[str, dict[str, Any]]) -> None:
    p = profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps({"version": VERSION, "photos": photos}, indent=1,
                              ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def forget() -> bool:
    """Delete the profile. True when there was one."""
    p = profile_path()
    if not p.exists():
        return False
    p.unlink()
    return True


def _occasions(photos: dict[str, dict[str, Any]]) -> list[list[str]]:
    """Photo keys taken shortly after one another, and named alike, together. Without a
    capture time a photo stands alone."""
    out: list[list[str]] = []
    timed = sorted((k for k, v in photos.items() if v["taken"] is not None),
                   key=lambda k: photos[k]["taken"])
    open_: dict[str, list[str]] = {}  # scene name -> its newest occasion
    for k in timed:
        name = photos[k]["scene"].casefold()
        last = open_.get(name)
        if last and photos[k]["taken"] - photos[last[-1]]["taken"] <= PAUSE_S:
            last.append(k)
        else:
            open_[name] = [k]
            out.append(open_[name])
    return out + [[k] for k, v in photos.items() if v["taken"] is None]


def _of(kind: str, scene: str | None = None) -> dict[str, dict[str, Any]]:
    return {k: v for k, v in _read().items() if v["kind"] == kind
            and (scene is None or (v["scene"] and _same(v["scene"], scene)))}


def load(kind: Kind = "landscape", scene: str | None = None) -> list[Habit]:
    """What the learned photos of this kind agree on, each occasion with one vote. With
    `scene`, what the photos given that name share: there a single photo is an example."""
    photos = _of(kind, scene)
    votes = _occasions(photos)
    if not votes or (scene is None and len(votes) < MIN_VOTES):
        return []
    name = next(iter(photos.values()))["scene"] if scene is not None else ""
    out = []
    for aspect, (least, _, _) in ASPECTS.items():
        v = np.array([np.median([photos[k]["values"][aspect] for k in keys])
                      for keys in votes])
        mid = float(np.median(v))
        if abs(mid) >= least and (np.sign(v) == np.sign(mid)).mean() >= AGREE:
            low, high = np.percentile(v, [25, 75])
            out.append(Habit(aspect, round(mid, 3), round(float(low), 3),
                             round(float(high), 3), len(photos), kind, name))
    return out


def scene_list(kind: Kind = "landscape") -> list[dict[str, Any]]:
    """The named kinds of scene, the most photographed first."""
    count: dict[str, list[Any]] = {}
    for v in _of(kind).values():
        if v["scene"]:
            count.setdefault(v["scene"].casefold(), [v["scene"], 0])[1] += 1
    return [{"scene": n, "photos": c}
            for n, c in sorted(count.values(), key=lambda x: (-x[1], x[0]))]


def _named(folder: Path, names: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """({photo key: scene}, names of files that are not in `folder`). A file is given by name,
    with or without its suffix."""
    files: dict[str, list[Path]] = {}
    for p in folder.iterdir():
        if p.is_file():
            for n in {p.name.lower(), p.stem.lower()}:
                files.setdefault(n, []).append(p)
    out, unknown = {}, []
    for name, scene in names.items():
        found = files.get(name.lower(), [])
        if not found:
            unknown.append(name)
        for p in found:
            out[_key(p)] = " ".join(scene.split())[:60]
    return out, unknown


def name_scenes(originals: Path | str, names: dict[str, str]) -> dict[str, Any]:
    """Say what kind of scene learned photos show: {"IMG_1": "snow peak, blue hour"}. The
    person or an AI that looked at them decides; an empty name takes it back."""
    keys, unknown = _named(Path(originals), names)
    photos = _read()
    n = _put_names(photos, keys)
    if n:
        _write(photos)
    return {"named": n, "unknown": unknown}


def _put_names(photos: dict[str, dict[str, Any]], names: dict[str, str]) -> int:
    """Name these photos, and with them the unnamed ones of the same occasion (after the
    nearest in time). Returns how many got a name."""
    names = {k: n for k, n in names.items() if k in photos}
    more = {}
    for keys in _occasions({k: {**v, "scene": ""} for k, v in photos.items()}):
        given = [k for k in keys if names.get(k)]
        for k in keys if given else []:
            if k not in names and not photos[k]["scene"]:
                near = min(given, key=lambda g: abs(photos[g]["taken"] - photos[k]["taken"]))
                more[k] = names[near]
    for k, n in {**more, **names}.items():
        photos[k]["scene"] = n
    return len(names) + len(more)


def learn(originals: Path | str, finished: Path | str, kind: Kind = "landscape",
          scenes: dict[str, str] | None = None) -> dict[str, Any]:
    """Measure every finished photo in `finished` against its original in `originals` and add
    it to the profile. Learning a photo again replaces what was known of it, except the name of
    its scene. `scenes` names them as `name_scenes` does."""
    originals, finished = Path(originals), Path(finished)
    for d in (originals, finished):
        if not d.is_dir():
            raise NotADirectoryError(f"{d} is not a folder")
    pairs, skipped = _pairs(originals, finished)
    names, unknown = _named(originals, scenes or {})
    photos, learned = _read(), {}
    for orig, done in pairs:
        reason, values = _measure_pair(orig, done)
        if values is None:
            skipped.append({"file": done.name, "reason": reason})
            continue
        key = _key(orig)
        photos[key] = {"kind": kind, "taken": _taken(orig), "values": values,
                       "scene": photos.get(key, {}).get("scene", "")}
        learned[key] = orig.name
    if learned:
        _put_names(photos, names)
        _write(photos)
    found, mine = load(kind), {k: v for k, v in photos.items() if v["kind"] == kind}
    votes = len(_occasions(mine))
    unnamed = [sorted(learned[k] for k in keys) for keys in
               _occasions({k: photos[k] for k in learned if not photos[k]["scene"]})]
    if found:
        message = describe(found)
    elif votes < MIN_VOTES:
        message = (f"{len(mine)} {kind} photos from {votes} occasion{'s' * (votes != 1)} so far; "
                   f"it takes at least {MIN_VOTES} occasions to see a general habit")
    else:
        message = f"the {len(mine)} {kind} photos share no clear habit"
    if unnamed:
        message += ("\nLook at one photo of each group in `unnamed` and name its kind of scene "
                    "(`scenes`): habits are then learned per kind of scene too.")
    out = {"learned_from": len(learned), "kind": kind, "photos": len(mine), "occasions": votes,
           "habits": [asdict(h) for h in found], "scenes": scene_list(kind),
           "unnamed": sorted(unnamed), "message": message, "skipped": skipped}
    return {**out, "unknown": unknown} if unknown else out


def _taken(path: Path) -> float | None:
    from lumora.core.exif import read_exif

    when = read_exif(path).get("captured_at")
    try:
        when = datetime.fromisoformat(when) if isinstance(when, str) else when
        return when.replace(tzinfo=UTC).timestamp()  # the camera's clock, only for distances
    except (ValueError, AttributeError):
        return None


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
        return ("could not be lined up with its original (a very tight crop or another "
                "picture)"), None
    a, b, inside = both
    if np.abs(a - b)[inside].mean() < UNEDITED:
        return "unedited: the same as the camera's picture", None
    return "", difference(a, b, inside)


# ---- telling the AI ------------------------------------------------------------------------

def _say(name: str, value: float) -> str:
    _, (lower, higher), fmt = ASPECTS[name]
    return f"{lower if value < 0 else higher} by {fmt.format(abs(value))}"


def _signed(name: str, value: float) -> str:
    fmt = ASPECTS[name][2].split(" ")[0]
    return ("+" if value >= 0 else "-") + fmt.format(abs(value))


def describe(found: list[Habit], now: dict[str, float] | None = None) -> str:
    """The habits in words, each with its usual range; with `now`, how far this edit is."""
    if not found:
        return ""
    one = found[0].photos == 1
    lines = [f"Against the camera's picture, the photographer's {found[0].photos} finished "
             f"{found[0].scene or found[0].kind} photo{'' if one else 's'} "
             f"{'is' if one else 'are usually'}:"]
    for h in found:
        line = f"- {_say(h.name, h.value)}"
        if h.low != h.high:
            line += (f" (half of them between {_signed(h.name, h.low)} and "
                     f"{_signed(h.name, h.high)})")
        if now is not None:
            line += f"; this edit so far: {_signed(h.name, now.get(h.name, 0.0))}"
        lines.append(line)
    return "\n".join(lines)


def describe_scenes(kind: Kind = "landscape") -> str:
    """One line for each named kind of scene that has something in common."""
    lines = []
    for s in scene_list(kind)[:MAX_SCENES]:
        if rows := load(kind, s["scene"]):
            lines.append(f"- {s['scene']} ({s['photos']} photo{'s' * (s['photos'] != 1)}): "
                         + ", ".join(_say(h.name, h.value) for h in rows))
    return ("How the photographer finished these kinds of scene, against the camera's "
            "picture:\n" + "\n".join(lines)) if lines else ""
