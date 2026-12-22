"""Group a shoot by capture time, exposure pattern and image content (issues #4, #50).

1. Time and exposure (`classify`): consecutive frames within `gap_s` seconds form a burst;
   exposure steps of >= 0.7 EV make a bracket, long high-ISO exposures an astro sequence,
   many frames at a regular interval a timelapse.
2. Content (`refine`): a burst with constant exposure is looked at. Frames that show
   another scene are split off; a view that moves sideways is a panorama; a still view
   whose sharp area moves from frame to frame is a focus stack; the rest is a burst.
   Single photos that show the same view as their neighbour are near-duplicates.

Every group carries a `confidence`; below 0.6 the AI task `grouping_review` is asked
(lumora.ai.cull), with the rules as fallback.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

KINDS = ("single", "burst", "near_duplicate", "bracket", "focus_stack", "panorama",
         "astro_stack", "timelapse")
MERGE_KINDS = ("bracket", "focus_stack", "panorama", "astro_stack", "timelapse")
THUMB = 192  # long side of the grey thumbnails compared here


@dataclass
class ShotInfo:
    file: str
    captured_at: datetime
    ev: float | None = None
    exposure_s: float | None = None
    iso: float | None = None
    camera: str | None = None
    focal_length: float | None = None
    faces: int = 0


@dataclass
class ShotGroup:
    kind: str
    shots: list[ShotInfo] = field(default_factory=list)
    confidence: float = 1.0
    why: str = ""


def _bursts(shots: list[ShotInfo], gap_s: float) -> list[list[ShotInfo]]:
    shots = sorted(shots, key=lambda s: s.captured_at)
    out: list[list[ShotInfo]] = []
    for s in shots:
        prev = out[-1][-1] if out else None
        exp = (prev.exposure_s or 0) if prev else 0
        if prev and (s.captured_at - prev.captured_at).total_seconds() <= gap_s + exp:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def classify(burst: list[ShotInfo], timelapse_min: int = 30) -> str:
    """Kind from time and exposure alone; "focus_or_pano" still needs a look (`refine`)."""
    if len(burst) == 1:
        return "single"
    evs = [s.ev for s in burst if s.ev is not None]
    if len(evs) == len(burst) and np.ptp(evs) >= 0.7:
        return "bracket"
    exps = [s.exposure_s or 0 for s in burst]
    if len(burst) >= timelapse_min:
        dts = np.diff([s.captured_at.timestamp() for s in burst])
        if np.std(dts) < 0.25 * max(np.mean(dts), 1e-6):
            return "timelapse"
    if min(exps) >= 5 and min((s.iso or 0) for s in burst) >= 800:
        return "astro_stack"
    return "focus_or_pano"


def group_shots(shots: list[ShotInfo], gap_s: float = 3.0) -> list[ShotGroup]:
    return [ShotGroup(kind=classify(b), shots=b) for b in _bursts(shots, gap_s)]


# ---- content -------------------------------------------------------------------------------

def grey_thumb(display_y: np.ndarray, side: int = THUMB) -> np.ndarray:
    h, w = display_y.shape
    s = side / max(h, w)
    return cv2.resize(display_y.astype(np.float32), (max(8, round(w * s)), max(8, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def view_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """How the view moved from grey thumbnail `a` to `b`: (dx, dy) as fractions of the frame
    and the similarity (-1..1) of the part both show."""
    if a.shape != b.shape:
        return 0.0, 0.0, 0.0
    h, w = a.shape
    ga, gb = (t - cv2.GaussianBlur(t, (0, 0), 8) for t in (a, b))
    pad = [cv2.copyMakeBorder(t, 0, h, 0, w, cv2.BORDER_CONSTANT, value=0) for t in (ga, gb)]
    fa, fb = np.fft.rfft2(pad[0]), np.fft.rfft2(pad[1])
    cross = fa * np.conj(fb)
    corr = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-9) ** 0.7, s=pad[0].shape)
    best = (0.0, 0.0, _ncc(ga, gb))
    for idx in np.argsort(corr.ravel())[::-1][:12]:
        dy, dx = divmod(int(idx), 2 * w)
        dy, dx = (dy - 2 * h if dy > h else dy), (dx - 2 * w if dx > w else dx)
        if abs(dx) > 0.8 * w or abs(dy) > 0.8 * h:
            continue
        y0, y1, x0, x1 = max(0, dy), min(h, h + dy), max(0, dx), min(w, w + dx)
        pa, pb = ga[y0:y1, x0:x1], gb[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        sim = _ncc(pa, pb)
        if sim > best[2] + 0.03:
            best = (dx / w, dy / h, sim)
    if best[:2] != (0.0, 0.0):
        still = _still_background(ga, gb, best[0], best[1])
        if still is not None:
            return 0.0, 0.0, still
    return best


def _still_background(ga: np.ndarray, gb: np.ndarray, fx: float, fy: float) -> float | None:
    """The match found may only follow a contrasty subject while the camera stood still. Every
    part of the frame gets one vote, so a soft background outvotes the subject. Returns the
    typical similarity without any shift when that explains more of the frame, else None."""
    h, w = ga.shape
    dx, dy, t = round(fx * w), round(fy * h), max(8, min(h, w) // 6)
    still, moved = [], []
    for y in range(0, h - t + 1, t):
        for x in range(0, w - t + 1, t):
            yb, xb = y - dy, x - dx
            if not (0 <= yb <= h - t and 0 <= xb <= w - t):
                continue
            a = ga[y:y + t, x:x + t]
            if a.std() < 0.002:  # nothing to match, only noise
                continue
            still.append(_ncc(a, gb[y:y + t, x:x + t]))
            moved.append(_ncc(a, gb[yb:yb + t, xb:xb + t]))
    if len(still) < 4:
        return None
    s, m = np.array(still), np.array(moved)
    return float(np.median(s)) if (s > m).mean() > 0.6 and np.median(s) > 0.5 else None


def _focus_travels(thumbs_sharp: Sequence[np.ndarray]) -> float:
    """How much of the textured area trades sharpness between two frames, 0..1.

    In a focus stack one frame is clearly sharper here and another one there; in a burst with
    a few blurred frames the same frame wins everywhere, so nothing is traded."""
    s = np.stack(thumbs_sharp)  # n x T x T: sharp energy per tile, comparable across frames
    top = s.max(axis=0)
    textured = top > 0.15 * np.percentile(top, 95)
    if textured.sum() < 6:
        return 0.0
    t = np.maximum(s[:, textured], 1e-9)
    # share[i, j]: how much of the frame is clearly sharper in i than in j
    share = (t[:, None] > 1.4 * t[None]).mean(axis=2)
    return float(min(1.0, 2 * np.minimum(share, share.T).max()))


def sharp_energy(display_y: np.ndarray, tiles: int = 12) -> np.ndarray:
    """Fine-detail energy per tile, for comparing where each frame of a set is in focus."""
    y = display_y.astype(np.float32)
    d = cv2.GaussianBlur(y, (0, 0), 0.8) - cv2.GaussianBlur(y, (0, 0), 2.0)
    return np.sqrt(cv2.resize(d * d, (tiles, tiles), interpolation=cv2.INTER_AREA))


def refine(burst: list[ShotInfo], thumbs: Sequence[np.ndarray],
           sharp: Sequence[np.ndarray]) -> list[ShotGroup]:
    """Split and name a constant-exposure burst by looking at it."""
    moves = [view_shift(a, b) for a, b in zip(thumbs[:-1], thumbs[1:], strict=True)]
    parts, cur = [], [0]
    for i, (_, _, sim) in enumerate(moves, 1):
        people = burst[i - 1].faces and burst[i - 1].faces == burst[i].faces
        if sim < (0.1 if people else 0.3):  # a person moves and the photographer follows
            parts.append(cur)
            cur = []
        cur.append(i)
    parts.append(cur)
    out = []
    for p in parts:
        shots = [burst[i] for i in p]
        if len(p) == 1:
            out.append(ShotGroup("single", shots))
            continue
        mv = [moves[i - 1] for i in p[1:]]
        step = float(np.median([np.hypot(dx, dy) for dx, dy, _ in mv]))
        sim = float(np.median([s for *_, s in mv]))
        e = np.max([sharp[i] for i in p], axis=0)
        # a small subject crossing a plain sky is not a moving view
        plain = float((e > 0.15 * np.percentile(e, 98)).mean()) < 0.3
        if step >= 0.12 and not plain:
            v = np.array([(dx, dy) for dx, dy, _ in mv])
            steady = float(np.linalg.norm(v.sum(0)) / max(np.linalg.norm(v, axis=1).sum(), 1e-9))
            conf = 0.9 if sim > 0.55 and (steady > 0.7 or len(p) > 6) else 0.5
            out.append(ShotGroup("panorama", shots, conf,
                                 f"the view moves {step:.0%} of the frame per photo"))
            continue
        travel = _focus_travels([sharp[i] for i in p]) if step < 0.05 else 0.0
        if travel >= 0.35 and any(s.faces for s in shots):
            # people move between frames, which trades sharpness just like a focus stack
            out.append(ShotGroup("burst", shots, 0.7, "same people, same exposure"))
        elif travel >= 0.35:
            out.append(ShotGroup("focus_stack", shots, 0.9 if travel >= 0.5 else 0.55,
                                 f"still view, focus moves over {travel:.0%} of it"))
        else:
            unsure = 0.12 <= travel or (step >= 0.07 and not plain)
            out.append(ShotGroup("burst", shots, 0.5 if unsure else 0.9,
                                 "same view, same exposure"))
    return out


def merge_near_duplicates(groups: list[ShotGroup], thumb: dict[str, np.ndarray],
                          within_s: float = 120.0, min_sim: float = 0.8) -> list[ShotGroup]:
    """Join neighbouring singles that show the same view (retakes a few seconds apart)."""
    out: list[ShotGroup] = []
    for g in groups:
        prev = out[-1] if out else None
        if (prev and g.kind == "single" and prev.kind in ("single", "near_duplicate")
                and (g.shots[0].captured_at - prev.shots[-1].captured_at).total_seconds()
                <= within_s and prev.shots[-1].camera == g.shots[0].camera):
            dx, dy, sim = view_shift(thumb[prev.shots[-1].file], thumb[g.shots[0].file])
            if sim >= min_sim and np.hypot(dx, dy) < 0.1:
                out[-1] = ShotGroup("near_duplicate", prev.shots + g.shots, 0.8,
                                    "same view retaken")
                continue
        out.append(g)
    return out


def group_photos(shots: list[ShotInfo], thumb: dict[str, np.ndarray],
                 sharp: dict[str, np.ndarray], gap_s: float = 3.0) -> list[ShotGroup]:
    """Group a shoot with its content. thumb / sharp: `grey_thumb` and `sharp_energy` of
    every file."""
    out: list[ShotGroup] = []
    for g in group_shots(shots, gap_s):
        if g.kind == "focus_or_pano":
            out += refine(g.shots, [thumb[s.file] for s in g.shots],
                          [sharp[s.file] for s in g.shots])
        elif g.kind == "timelapse" and min((s.exposure_s or 0) for s in g.shots) >= 5:
            out.append(ShotGroup("timelapse", g.shots, 0.5,
                                 "regular long exposures: timelapse, star trails or a stack"))
        elif g.kind == "bracket":
            evs = [s.ev for s in g.shots]
            out.append(ShotGroup("bracket", g.shots, 0.9 if len(set(evs)) == len(evs) else 0.6,
                                 f"exposures span {np.ptp(evs):.1f} EV"))
        else:
            out.append(g)
    return merge_near_duplicates(out, thumb)
