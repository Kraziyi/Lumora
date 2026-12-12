"""Group a shoot by capture time and exposure pattern.

Heuristics (phase 1), refined later with image similarity:
- consecutive frames within `gap_s` seconds form a burst;
- a burst whose EV values differ in steps of >= 0.7 EV -> bracket (HDR);
- a burst with constant exposure, >= 2 frames, long exposures (>= 5 s) and high ISO -> astro stack;
- a burst with constant exposure and many frames at a regular interval -> timelapse;
- constant exposure, short burst, same framing -> focus stack candidate (needs sharpness map check);
- otherwise singles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class ShotInfo:
    file: str
    captured_at: datetime
    ev: float | None = None
    exposure_s: float | None = None
    iso: float | None = None


@dataclass
class ShotGroup:
    kind: str
    shots: list[ShotInfo] = field(default_factory=list)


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
    return "focus_or_pano"  # resolved in phase 1 by overlap + sharpness analysis


def group_shots(shots: list[ShotInfo], gap_s: float = 3.0) -> list[ShotGroup]:
    return [ShotGroup(kind=classify(b), shots=b) for b in _bursts(shots, gap_s)]
