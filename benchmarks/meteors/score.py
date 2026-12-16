"""Score meteor detections against hand-confirmed ground truth.

A detection matches a truth meteor when it is on the same frame (or within `frame_tol`
frames of it) and, if the truth has endpoints, the detection's centre lies within
`dist_tol_px` of the truth segment and their directions differ by at most
`angle_tol_deg`. Matching is one-to-one, closest pairs first. Frame-only truth matches
the brightest unmatched detection on that frame.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from benchmarks.meteors.truth import TruthMeteor, TruthSet

LENGTH_BUCKETS = ((0, 50, "<50px"), (50, 150, "50-150px"), (150, 400, "150-400px"),
                  (400, math.inf, ">=400px"))


@dataclass
class Detection:
    file: str
    x0: float
    y0: float
    x1: float
    y1: float
    length_px: float = 0.0
    peak: float = 0.0
    frames_present: int = 1
    label: str | None = None  # from the review (rule fallback or a model)
    id: str = ""


@dataclass
class Score:
    name: str
    truth: int
    detected: int
    matched: int
    recall: float
    precision: float | None  # None when the truth is not complete
    missed: list[dict] = field(default_factory=list)
    false_positives: list[dict] = field(default_factory=list)
    recall_by_length: dict[str, list[int]] = field(default_factory=dict)  # bucket: [hit, n]
    recall_by_label: dict[str, list[int]] = field(default_factory=dict)
    false_positives_by_label: dict[str, int] = field(default_factory=dict)
    runtime_s: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _bucket(length: float | None) -> str:
    if length is None:
        return "unknown"
    return next(name for lo, hi, name in LENGTH_BUCKETS if lo <= length < hi)


def _segment_distance(px: float, py: float, t: TruthMeteor) -> float:
    dx, dy = t.x1 - t.x0, t.y1 - t.y0
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - t.x0) * dx + (py - t.y0) * dy) / L2))
    return math.hypot(px - (t.x0 + u * dx), py - (t.y0 + u * dy))


def _angle_diff(d: Detection, t: TruthMeteor) -> float:
    a = math.degrees(math.atan2(d.y1 - d.y0, d.x1 - d.x0))
    b = math.degrees(math.atan2(t.y1 - t.y0, t.x1 - t.x0))
    diff = abs(a - b) % 180
    return min(diff, 180 - diff)


def score(truth: TruthSet, detections: Sequence[Detection], files: Sequence[str],
          frame_tol: int = 1, dist_tol_px: float = 20.0,
          angle_tol_deg: float = 15.0) -> Score:
    """Match `detections` to `truth`. `files` is the sequence in order (frame indices)."""
    index = {f: i for i, f in enumerate(files)}
    unknown = sorted({m.file for m in truth.meteors} - set(index))
    if unknown:
        raise ValueError(f"truth names a file that is not in the sequence: {unknown[0]}")
    pairs: list[tuple[float, int, int]] = []  # (cost, truth i, detection j)
    for i, t in enumerate(truth.meteors):
        ti = index[t.file]
        for j, d in enumerate(detections):
            df = abs(index.get(d.file, -10**9) - ti)
            if df > frame_tol:
                continue
            if t.has_line:
                cx, cy = (d.x0 + d.x1) / 2, (d.y0 + d.y1) / 2
                dist = _segment_distance(cx, cy, t)
                if dist > dist_tol_px or _angle_diff(d, t) > angle_tol_deg:
                    continue
                cost = df * 1e6 + dist
            else:
                cost = df * 1e6 - d.peak * max(d.length_px, 1.0)
            pairs.append((cost, i, j))
    pairs.sort()
    t_hit: dict[int, int] = {}
    d_used: set[int] = set()
    for _, i, j in pairs:
        if i not in t_hit and j not in d_used:
            t_hit[i] = j
            d_used.add(j)

    by_len: dict[str, list[int]] = {}
    by_label: dict[str, list[int]] = {}
    missed = []
    for i, t in enumerate(truth.meteors):
        hit = i in t_hit
        for table, key in ((by_len, _bucket(t.length_px)), (by_label, t.label or "unlabelled")):
            row = table.setdefault(key, [0, 0])
            row[0] += hit
            row[1] += 1
        if not hit:
            missed.append(t.model_dump(exclude_none=True))
    fps = [d for j, d in enumerate(detections) if j not in d_used]
    n_t, n_d, n_m = len(truth.meteors), len(detections), len(t_hit)
    return Score(
        name=truth.name, truth=n_t, detected=n_d, matched=n_m,
        recall=round(n_m / n_t, 4) if n_t else 1.0,
        precision=(round(n_m / n_d, 4) if n_d else 1.0) if truth.complete else None,
        missed=missed,
        false_positives=[asdict(d) for d in fps] if truth.complete else [],
        recall_by_length=dict(sorted(by_len.items())),
        recall_by_label=dict(sorted(by_label.items())),
        false_positives_by_label=dict(Counter(d.label or "unreviewed" for d in fps))
        if truth.complete else {})
