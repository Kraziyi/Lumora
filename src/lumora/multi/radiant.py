"""Meteor-shower radiants: where a shower's meteors come from, in the frame (issue #79).

- `SHOWERS`: the major showers of the IMO working list (2023 Meteor Shower Calendar):
  maximum (solar longitude), activity window, radiant at maximum and its daily drift
  (read from the calendar's radiant-position table).
- `radiant_at`: the radiant for a capture time (the drift moves it about 1 degree a day).
- `radiant_offset`: with a plate solution, the angle on the sky between a streak's line and
  the direction away from the radiant, and whether the streak lies on the far side of its
  start (a shower meteor never crosses its radiant).
- `line_radiant`: fallback without a plate solution: the point most streak lines meet at
  (RANSAC over pairs), in image pixels, when at least 3 streaks agree.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from lumora.core.wcs import Wcs, angular_distance, position_angle

DEG_PER_DAY = 0.98565  # mean motion of the Sun in solar longitude


@dataclass(frozen=True)
class Shower:
    code: str
    name: str
    lambda_max: float  # solar longitude of the maximum, deg (J2000)
    days_before: int  # activity starts this many days before the maximum
    days_after: int
    ra: float  # radiant at the maximum, deg
    dec: float
    dra: float  # drift per day, deg
    ddec: float


SHOWERS: dict[str, Shower] = {s.code: s for s in (
    Shower("QUA", "Quadrantids", 283.15, 7, 8, 230, 49, 0.6, -0.2),
    Shower("LYR", "Lyrids", 32.32, 9, 7, 271, 34, 1.1, 0.0),
    Shower("ETA", "eta Aquariids", 45.5, 17, 22, 338, -1, 0.9, 0.4),
    Shower("SDA", "Southern delta Aquariids", 127.0, 18, 24, 340, -16, 0.7, 0.3),
    Shower("PER", "Perseids", 140.0, 27, 11, 48, 58, 1.2, 0.2),
    Shower("DRA", "Draconids", 195.4, 3, 1, 262, 54, 0.0, 0.0),
    Shower("ORI", "Orionids", 208.0, 20, 16, 95, 16, 0.7, 0.1),
    Shower("STA", "Southern Taurids", 223.0, 46, 15, 52, 15, 0.8, 0.2),
    Shower("NTA", "Northern Taurids", 230.0, 23, 28, 58, 22, 0.8, 0.2),
    Shower("LEO", "Leonids", 235.27, 12, 12, 152, 22, 0.6, -0.4),
    Shower("GEM", "Geminids", 262.2, 10, 6, 112, 33, 1.0, -0.1),
    Shower("URS", "Ursids", 270.7, 6, 3, 217, 76, 0.0, -0.4),
)}


def find_shower(name: str) -> Shower:
    key = name.strip().lower().replace("_", " ").replace("-", " ")
    for s in SHOWERS.values():
        if key in (s.code.lower(), s.name.lower(), s.name.lower().rstrip("s")):
            return s
    raise ValueError(f"unknown shower {name!r}; known: "
                     + ", ".join(f"{s.code} ({s.name})" for s in SHOWERS.values()))


def solar_longitude(when: datetime) -> float:
    """Apparent solar longitude (deg, about 0.01 deg accuracy) at `when` (UTC if naive)."""
    if when.tzinfo is not None:
        when = when.astimezone(UTC).replace(tzinfo=None)
    jd = (when - datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    lon = 280.460 + 0.9856474 * jd
    g = np.radians(357.528 + 0.9856003 * jd)
    return float((lon + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360)


def _days_from_max(s: Shower, when: datetime) -> float:
    d = (solar_longitude(when) - s.lambda_max + 180) % 360 - 180
    return d / DEG_PER_DAY


def active_showers(when: datetime) -> list[Shower]:
    """Showers active at `when`, closest maximum first."""
    out = [(abs(d), s) for s in SHOWERS.values()
           if -s.days_before <= (d := _days_from_max(s, when)) <= s.days_after]
    return [s for _, s in sorted(out, key=lambda t: t[0])]


def radiant_at(s: Shower, when: datetime | None) -> tuple[float, float]:
    """Radiant (RA, Dec in degrees) at `when`; the maximum's when None."""
    d = 0.0 if when is None else _days_from_max(s, when)
    return (s.ra + s.dra * d) % 360, float(np.clip(s.dec + s.ddec * d, -90, 90))


# ---- per-streak measurements ---------------------------------------------------------------

@dataclass(frozen=True)
class RadiantFit:
    offset_deg: float  # angle between the streak line and the direction away from it
    direction_ok: bool  # the streak lies beyond its start, as seen from the radiant


def radiant_offset(wcs: Wcs, seg: Sequence[float], radiant: tuple[float, float]
                   ) -> RadiantFit:
    """Offset of streak `seg` = (x0, y0, x1, y1) from the radiant, measured on the sky."""
    x0, y0, x1, y1 = seg
    ra, dec = wcs.pixel_to_world([x0, x1, (x0 + x1) / 2], [y0, y1, (y0 + y1) / 2])
    rr, rd = radiant
    dist = angular_distance(ra[:2], dec[:2], rr, rd)
    near, far = (0, 1) if dist[0] <= dist[1] else (1, 0)
    pa_streak = position_angle(ra[2], dec[2], ra[far], dec[far])
    pa_away = (position_angle(ra[2], dec[2], rr, rd) + 180) % 360
    off = abs((pa_streak - pa_away + 180) % 360 - 180)
    seg_len = angular_distance(ra[0], dec[0], ra[1], dec[1])
    # a shower meteor starts on the radiant side and never crosses it
    ok = bool(dist[far] >= seg_len - 1e-9 and off < 90)
    return RadiantFit(round(float(off), 2), ok)


def offset_px(seg: Sequence[float], radiant_xy: tuple[float, float]) -> RadiantFit:
    """The same in the image plane, for a radiant found from the streak lines."""
    x0, y0, x1, y1 = seg
    rx, ry = radiant_xy
    p = np.array([[x0, y0], [x1, y1]], np.float64)
    d = np.hypot(p[:, 0] - rx, p[:, 1] - ry)
    near, far = (0, 1) if d[0] <= d[1] else (1, 0)
    mid = p.mean(axis=0)
    v_streak = p[far] - p[near]
    v_away = mid - np.array([rx, ry])
    c = float(np.dot(v_streak, v_away) / max(np.linalg.norm(v_streak)
                                             * np.linalg.norm(v_away), 1e-12))
    off = float(np.degrees(np.arccos(np.clip(c, -1, 1))))
    ok = bool(d[far] >= np.linalg.norm(v_streak) - 1e-9 and off < 90)
    return RadiantFit(round(off, 2), ok)


def line_radiant(segs: Sequence[Sequence[float]], tol_deg: float = 5.0, min_agree: int = 3
                 ) -> tuple[float, float] | None:
    """The image point most streak lines point back to, or None when fewer than
    `min_agree` streaks agree. Deterministic: every pair of lines is tried."""
    segs = [tuple(map(float, s)) for s in segs]
    if len(segs) < min_agree:
        return None
    best, best_in = None, []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            pt = _intersect(segs[i], segs[j])
            if pt is None:
                continue
            inl = [k for k, s in enumerate(segs) if offset_px(s, pt).offset_deg <= tol_deg
                   and offset_px(s, pt).direction_ok]
            if len(inl) > len(best_in):
                best, best_in = pt, inl
    if best is None or len(best_in) < min_agree:
        return None
    return _least_squares_point([segs[k] for k in best_in]) or best


def _intersect(a, b) -> tuple[float, float] | None:
    p, r = np.array(a[:2]), np.array(a[2:]) - np.array(a[:2])
    q, s = np.array(b[:2]), np.array(b[2:]) - np.array(b[:2])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9 * np.linalg.norm(r) * np.linalg.norm(s):
        return None
    t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / den
    x = p + t * r
    return float(x[0]), float(x[1])


def _least_squares_point(segs) -> tuple[float, float] | None:
    A, b = [], []
    for x0, y0, x1, y1 in segs:
        d = np.array([x1 - x0, y1 - y0])
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-12)
        A.append(n)
        b.append(n @ np.array([x0, y0]))
    sol, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
    return float(sol[0]), float(sol[1])
