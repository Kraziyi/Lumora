"""Plate solving through external solvers run as subprocesses (issue #79).

ASTAP (MPL-2.0) and astrometry.net's `solve-field` (BSD-3, some GPL files) are installed
by the user; Lumora never imports or ships them. The solver only ever gets a downscaled,
sky-only, metadata-free 16-bit FITS (no EXIF, no GPS) written by `write_solve_image`.
The answer is a TAN WCS (lumora.core.wcs), scaled back to the caller's image.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.wcs import Wcs
from lumora.engines.base import ExternalTool


class Solver:
    name = "solver"

    def available(self) -> bool:
        raise NotImplementedError

    def solve(self, fits_path: Path, fov_deg: float | None) -> Path | None:
        """Solve `fits_path`; return the .wcs file it wrote, or None when unsolved."""
        raise NotImplementedError


@dataclass
class _CliSolver(Solver):
    tool: ExternalTool
    timeout_s: float = 300.0

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.tool.name

    def available(self) -> bool:
        return self.tool.available()


class AstapSolver(_CliSolver):
    """`astap_cli -f img.fits -r 180 -fov <height deg> -wcs`: writes img.wcs. Wide fields
    need ASTAP's wide-field star database (e.g. W08)."""

    def solve(self, fits_path: Path, fov_deg: float | None) -> Path | None:
        exe = self.tool.path()
        if not exe:
            return None
        args = [exe, "-f", str(fits_path), "-r", "180", "-z", "0", "-wcs",
                "-fov", f"{fov_deg:.2f}" if fov_deg else "0"]
        subprocess.run(args, capture_output=True, text=True, timeout=self.timeout_s,
                       check=False)
        out = fits_path.with_suffix(".wcs")
        return out if out.exists() else None


class AstrometryNetSolver(_CliSolver):
    """Local astrometry.net: `solve-field --no-plots --no-tweak ...`: writes img.wcs
    (TAN only, no SIP). Needs index files covering the field size."""

    def solve(self, fits_path: Path, fov_deg: float | None) -> Path | None:
        exe = self.tool.path()
        if not exe:
            return None
        args = [exe, "--no-plots", "--overwrite", "--no-tweak", "--no-verify",
                "--dir", str(fits_path.parent), "--cpulimit", str(int(self.timeout_s))]
        if fov_deg:
            args += ["--scale-units", "degwidth", "--scale-low", f"{0.5 * fov_deg:.2f}",
                     "--scale-high", f"{2.0 * fov_deg:.2f}"]
        subprocess.run([*args, str(fits_path)], capture_output=True, text=True,
                       timeout=self.timeout_s + 30, check=False)
        out = fits_path.with_suffix(".wcs")
        return out if out.exists() else None


SOLVERS: dict[str, Solver] = {
    "astap": AstapSolver(ExternalTool("astap", "astap_cli", "https://www.hnsky.org/astap.htm "
                                      "(plus a star database, e.g. W08 for wide fields)",
                                      "MPL-2.0")),
    "astrometry": AstrometryNetSolver(ExternalTool(
        "astrometry", "solve-field", "brew install astrometry-net / apt install "
        "astrometry.net (plus index files)", "BSD-3-Clause (some GPL files)")),
}


def pick_solver(name: str | None) -> Solver | None:
    """The named solver, or the first one installed; None when none is."""
    if name:
        if name not in SOLVERS:
            raise ValueError(f"unknown solver {name!r}; known: {', '.join(SOLVERS)}")
        return SOLVERS[name]
    return next((s for s in SOLVERS.values() if s.available()), None)


def write_solve_image(img: np.ndarray, path: Path, sky_mask: np.ndarray | None = None,
                      max_side: int = 1600) -> tuple[Path, float]:
    """Write a downscaled, sky-only, metadata-free 16-bit FITS for a solver; returns (path,
    scale). Rows are stored bottom-up (FITS convention); the header has only the
    keywords a FITS reader needs."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    y = luminance(cv2.resize(img, size, interpolation=cv2.INTER_AREA)).astype(np.float32)
    if sky_mask is not None:
        y = y * (cv2.resize(sky_mask.astype(np.float32), size,
                            interpolation=cv2.INTER_AREA) > 0.5)
    lo, hi = np.percentile(y, [1, 99.95])
    u16 = (np.clip((y - lo) / max(hi - lo, 1e-9), 0, 1) * 65535).astype(np.int32)
    data = (np.flipud(u16) - 32768).astype(">i2")
    cards = ["SIMPLE  =                    T", "BITPIX  =                   16",
             "NAXIS   =                    2", f"NAXIS1  = {size[0]:>20}",
             f"NAXIS2  = {size[1]:>20}", "BZERO   =                32768",
             "BSCALE  =                    1", "END"]
    head = "".join(c.ljust(80) for c in cards).encode("ascii")
    head += b" " * (-len(head) % 2880)
    body = data.tobytes()
    body += b"\0" * (-len(body) % 2880)
    path.write_bytes(head + body)
    return path, s


def solve_image(img: np.ndarray, solver: Solver | None, sky_mask: np.ndarray | None = None,
                fov_deg: float | None = None, max_side: int = 1600
                ) -> tuple[Wcs | None, str | None]:
    """Plate-solve `img`; returns (WCS for `img`, None) or (None, reason)."""
    if solver is None:
        return None, "no plate solver installed (ASTAP or astrometry.net solve-field)"
    if not solver.available():
        return None, f"plate solver {solver.name} is not installed"
    with tempfile.TemporaryDirectory(prefix="lumora-solve-") as d:
        path, s = write_solve_image(img, Path(d) / "sky.fits", sky_mask, max_side)
        h, w = img.shape[:2]
        try:
            out = solver.solve(path, fov_deg)
        except (OSError, subprocess.SubprocessError) as e:
            return None, f"plate solver {solver.name} failed: {e}"
        if out is None:
            return None, f"plate solver {solver.name} found no solution"
        try:
            sw, sh = max(1, round(w * s)), max(1, round(h * s))
            wcs = Wcs.read(out, sw, sh)
        except (OSError, ValueError) as e:
            return None, f"plate solver {solver.name} wrote an unusable WCS: {e}"
    return wcs.scaled(w / wcs.width), None


def read_fits_image(path: Path) -> np.ndarray:
    """Read back a file written by `write_solve_image` (top row first), for tests and
    debugging."""
    raw = Path(path).read_bytes()
    from lumora.core.wcs import parse_header

    cards = parse_header(raw[:2880 * 4])
    w, h = int(cards["NAXIS1"]), int(cards["NAXIS2"])
    end = raw.find(b"END" + b" " * 77)
    start = (end // 2880 + 1) * 2880
    data = np.frombuffer(raw[start:start + 2 * w * h], ">i2").reshape(h, w)
    return np.flipud(data.astype(np.int32) + 32768)
