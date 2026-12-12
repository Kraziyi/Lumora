"""3D LUTs: read/apply .cube and Hald CLUT images, and bake pointwise looks to .cube.

LUTs are applied to sRGB-encoded values (converted from and back to the working space),
which is what almost all creative LUTs expect. Check each third-party LUT pack's licence
before bundling it.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np

from lumora.core.color import srgb_to_work, work_to_srgb
from lumora.core.image import linear_to_srgb, srgb_to_linear


class LUT3D:
    """A size^3 x 3 table indexed [r, g, b] over [domain_min, domain_max]."""

    def __init__(self, table: np.ndarray, domain_min=(0.0, 0.0, 0.0),
                 domain_max=(1.0, 1.0, 1.0), title: str = "") -> None:
        if table.ndim != 4 or table.shape[3] != 3 or len(set(table.shape[:3])) != 1:
            raise ValueError(f"expected N x N x N x 3 table, got {table.shape}")
        self.table = table.astype(np.float32, copy=False)
        self.domain_min = np.asarray(domain_min, np.float32)
        self.domain_max = np.asarray(domain_max, np.float32)
        self.title = title

    @property
    def size(self) -> int:
        return self.table.shape[0]

    @classmethod
    def identity(cls, size: int = 33) -> LUT3D:
        g = np.linspace(0, 1, size, dtype=np.float32)
        r, gg, b = np.meshgrid(g, g, g, indexing="ij")
        return cls(np.stack([r, gg, b], axis=-1))

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """Trilinear lookup of display-encoded values."""
        n = self.size
        x = (rgb - self.domain_min) / (self.domain_max - self.domain_min)
        x = np.clip(x, 0, 1) * (n - 1)
        i0 = np.minimum(np.floor(x).astype(np.int32), n - 2)
        f = x - i0
        r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
        fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
        t = self.table

        def c(dr, dg, db):
            return t[r0 + dr, g0 + dg, b0 + db]

        c00 = c(0, 0, 0) * (1 - fr) + c(1, 0, 0) * fr
        c01 = c(0, 0, 1) * (1 - fr) + c(1, 0, 1) * fr
        c10 = c(0, 1, 0) * (1 - fr) + c(1, 1, 0) * fr
        c11 = c(0, 1, 1) * (1 - fr) + c(1, 1, 1) * fr
        c0 = c00 * (1 - fg) + c10 * fg
        c1 = c01 * (1 - fg) + c11 * fg
        return (c0 * (1 - fb) + c1 * fb).astype(np.float32, copy=False)


def read_cube(path: Path | str) -> LUT3D:
    size, title = None, ""
    dmin, dmax = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    rows: list[list[float]] = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key = line.split()[0].upper()
        if key == "TITLE":
            title = line[5:].strip().strip('"')
        elif key == "LUT_3D_SIZE":
            size = int(line.split()[1])
        elif key == "LUT_1D_SIZE":
            raise ValueError("1D .cube LUTs are not supported; use a tone curve instead")
        elif key == "DOMAIN_MIN":
            dmin = tuple(float(v) for v in line.split()[1:4])
        elif key == "DOMAIN_MAX":
            dmax = tuple(float(v) for v in line.split()[1:4])
        elif key[0].isdigit() or key[0] in "-.":
            rows.append([float(v) for v in line.split()[:3]])
    if size is None or len(rows) != size**3:
        raise ValueError(f"{path}: expected LUT_3D_SIZE^3 rows, got {len(rows)}")
    # .cube order: red changes fastest -> reshape as [b, g, r] then transpose to [r, g, b]
    table = np.asarray(rows, np.float32).reshape(size, size, size, 3).transpose(2, 1, 0, 3)
    return LUT3D(table, dmin, dmax, title)


def write_cube(lut: LUT3D, path: Path | str, title: str = "Lumora look") -> Path:
    n = lut.size
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {n}", ""]
    flat = lut.table.transpose(2, 1, 0, 3).reshape(-1, 3)
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in flat]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)


def read_hald(path: Path | str) -> LUT3D:
    """Hald CLUT image (level L: L^3 x L^3 pixels encoding an L^2 cube)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise FileNotFoundError(path)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    rgb = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32, copy=False) / scale
    n = round(rgb.shape[0] * rgb.shape[1]) ** (1 / 3)
    size = int(round(n))
    if size**3 != rgb.shape[0] * rgb.shape[1]:
        raise ValueError(f"{path}: not a Hald CLUT")
    table = rgb.reshape(size, size, size, 3).transpose(2, 1, 0, 3)  # red fastest
    return LUT3D(table)


@lru_cache(maxsize=8)
def load_lut(path: str) -> LUT3D:
    p = Path(path).expanduser()
    if p.suffix.lower() == ".cube":
        return read_cube(p)
    return read_hald(p)


def apply_lut(img: np.ndarray, lut: LUT3D, strength: float = 1.0) -> np.ndarray:
    """Apply to a working-space image; out-of-range parts outside sRGB [0, 1] are kept."""
    srgb = work_to_srgb(img)
    inside = np.clip(srgb, 0, 1)
    looked = srgb_to_linear(np.clip(lut.apply(linear_to_srgb(inside)), 0, 1))
    delta = srgb_to_work((looked - inside).astype(np.float32, copy=False))
    return (img + delta * strength).astype(np.float32, copy=False)


def bake(fn: Callable[[np.ndarray], np.ndarray], size: int = 33) -> LUT3D:
    """Bake a pointwise working-space colour transform into an sRGB-encoded LUT."""
    ident = LUT3D.identity(size).table
    lin = srgb_to_work(srgb_to_linear(ident.reshape(1, -1, 3)).astype(np.float32))
    out = linear_to_srgb(work_to_srgb(np.asarray(fn(lin), np.float32))).reshape(ident.shape)
    return LUT3D(np.clip(out, 0, 1))
