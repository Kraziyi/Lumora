"""Celestial coordinates of image pixels: a TAN (gnomonic) WCS, as plate solvers write it.

Pixel coordinates here are Lumora's: 0-based, x to the right, y down from the top row.
FITS headers count from 1 with y up from the bottom row; `Wcs.from_header` converts. No
astropy needed: the headers solvers write are plain 80-character cards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Wcs:
    ra0: float  # deg, sky position of the reference pixel
    dec0: float
    x0: float  # reference pixel, Lumora convention
    y0: float
    cd: tuple[tuple[float, float], tuple[float, float]]  # deg per px (Lumora x, y)
    width: int
    height: int

    # ---- conversions ---------------------------------------------------------------------
    def pixel_to_world(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        dx = np.asarray(x, np.float64) - self.x0
        dy = np.asarray(y, np.float64) - self.y0
        cd = np.asarray(self.cd)
        xi = np.radians(cd[0, 0] * dx + cd[0, 1] * dy)
        eta = np.radians(cd[1, 0] * dx + cd[1, 1] * dy)
        a0, d0 = np.radians(self.ra0), np.radians(self.dec0)
        den = np.cos(d0) - eta * np.sin(d0)
        ra = a0 + np.arctan2(xi, den)
        dec = np.arctan2(np.sin(d0) + eta * np.cos(d0), np.hypot(xi, den))
        return np.degrees(ra) % 360, np.degrees(dec)

    def world_to_pixel(self, ra, dec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(x, y, in_front): in_front is False for points 90 degrees or more from the
        reference, where the projection does not exist (their x, y are meaningless)."""
        a, d = np.radians(np.asarray(ra, np.float64)), np.radians(np.asarray(dec, np.float64))
        a0, d0 = np.radians(self.ra0), np.radians(self.dec0)
        cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
        front = cosc > 1e-9
        c = np.where(front, cosc, 1.0)
        xi = np.degrees(np.cos(d) * np.sin(a - a0) / c)
        eta = np.degrees((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c)
        inv = np.linalg.inv(np.asarray(self.cd))
        dx = inv[0, 0] * xi + inv[0, 1] * eta
        dy = inv[1, 0] * xi + inv[1, 1] * eta
        return dx + self.x0, dy + self.y0, front

    def scaled(self, s: float) -> Wcs:
        """The same sky for the image resized by `s` (pixel centres kept)."""
        cd = tuple(tuple(v / s for v in row) for row in self.cd)
        return Wcs(self.ra0, self.dec0, (self.x0 + 0.5) * s - 0.5, (self.y0 + 0.5) * s - 0.5,
                   cd, round(self.width * s), round(self.height * s))

    def pixel_scale_deg(self) -> float:
        return float(np.sqrt(abs(np.linalg.det(np.asarray(self.cd)))))

    def to_dict(self) -> dict:
        return {"ra0": self.ra0, "dec0": self.dec0, "x0": self.x0, "y0": self.y0,
                "cd": [list(r) for r in self.cd], "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, d: dict) -> Wcs:
        return cls(d["ra0"], d["dec0"], d["x0"], d["y0"],
                   tuple(tuple(r) for r in d["cd"]), d["width"], d["height"])

    # ---- FITS headers --------------------------------------------------------------------
    @classmethod
    def from_header(cls, cards: dict[str, str], width: int | None = None,
                    height: int | None = None) -> Wcs:
        """From FITS keywords of a TAN solution (CRVAL, CRPIX, CD or CDELT + CROTA2). The
        image size comes from IMAGEW/IMAGEH, NAXIS1/2 or the arguments."""
        def num(k, default=None):
            if k in cards:
                return float(cards[k])
            if default is None:
                raise ValueError(f"WCS header has no {k}")
            return default

        ctype = cards.get("CTYPE1", "RA---TAN").strip("'\" ")
        if not ctype.startswith("RA") or "TAN" not in ctype:
            raise ValueError(f"only RA/Dec TAN solutions are supported, got {ctype}")
        w = int(num("IMAGEW", num("NAXIS1", float(width or 0)))) or width
        h = int(num("IMAGEH", num("NAXIS2", float(height or 0)))) or height
        if not w or not h:
            raise ValueError("WCS header has no image size (IMAGEW/IMAGEH or NAXIS1/2)")
        if "CD1_1" in cards:
            cd = np.array([[num("CD1_1"), num("CD1_2", 0.0)], [num("CD2_1", 0.0), num("CD2_2")]])
        else:
            c1, c2 = num("CDELT1"), num("CDELT2")
            r = np.radians(num("CROTA2", 0.0))
            cd = np.array([[c1 * np.cos(r), -c2 * np.sin(r)], [c1 * np.sin(r), c2 * np.cos(r)]])
        # FITS: 1-based, y up from the bottom row; Lumora: 0-based, y down from the top
        cd = cd @ np.diag([1.0, -1.0])
        return cls(num("CRVAL1"), num("CRVAL2"), num("CRPIX1") - 1.0, h - num("CRPIX2"),
                   tuple(tuple(float(v) for v in row) for row in cd), int(w), int(h))

    def to_header(self) -> bytes:
        """FITS header cards (as a solver's .wcs file) for this solution."""
        cd = np.asarray(self.cd) @ np.diag([1.0, -1.0])
        vals = [("CTYPE1", "'RA---TAN'"), ("CTYPE2", "'DEC--TAN'"),
                ("CRVAL1", repr(self.ra0)), ("CRVAL2", repr(self.dec0)),
                ("CRPIX1", repr(self.x0 + 1.0)), ("CRPIX2", repr(self.height - self.y0)),
                ("CD1_1", repr(float(cd[0, 0]))), ("CD1_2", repr(float(cd[0, 1]))),
                ("CD2_1", repr(float(cd[1, 0]))), ("CD2_2", repr(float(cd[1, 1]))),
                ("IMAGEW", str(self.width)), ("IMAGEH", str(self.height))]
        cards = [f"{k:<8}= {v:>20}".ljust(80) for k, v in vals] + ["END".ljust(80)]
        raw = "".join(cards).encode("ascii")
        return raw + b" " * (-len(raw) % 2880)

    @classmethod
    def read(cls, path: str | Path, width: int | None = None, height: int | None = None
             ) -> Wcs:
        return cls.from_header(parse_header(Path(path).read_bytes()), width, height)


def parse_header(raw: bytes) -> dict[str, str]:
    """Keyword -> value text of a FITS header (80-character cards, with or without line
    breaks, as astrometry.net and ASTAP write .wcs files)."""
    text = raw.decode("ascii", errors="replace")
    lines = text.splitlines() if "\n" in text[:81] else \
        [text[i:i + 80] for i in range(0, len(text), 80)]
    cards: dict[str, str] = {}
    for line in lines:
        key = line[:8].strip()
        if key == "END":
            break
        if len(line) > 9 and line[8] == "=":
            val = line[10:]
            if val.lstrip().startswith("'"):
                v = val.lstrip()[1:]
                val = v[:v.find("'")] if "'" in v else v
            else:
                val = val.split("/", 1)[0]
            cards[key] = val.strip()
    return cards


def angular_distance(ra1, dec1, ra2, dec2) -> np.ndarray:
    a1, d1, a2, d2 = (np.radians(np.asarray(v, np.float64)) for v in (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def position_angle(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Direction from point 1 to point 2 on the sky, degrees east of north."""
    a1, d1, a2, d2 = (np.radians(np.asarray(v, np.float64)) for v in (ra1, dec1, ra2, dec2))
    y = np.sin(a2 - a1) * np.cos(d2)
    x = np.cos(d1) * np.sin(d2) - np.sin(d1) * np.cos(d2) * np.cos(a2 - a1)
    return np.degrees(np.arctan2(y, x)) % 360
