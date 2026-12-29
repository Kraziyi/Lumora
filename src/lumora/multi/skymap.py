"""Sky alignment across cameras and lenses: every frame onto one shared sky.

Frames from different cameras (a 14 mm and a 35 mm on a tracker, a 180 degree fisheye on a
fixed tripod) show the sky at different scales and through different projections, so a 2D
shift/rotation (`astro_stack.register_sky`) cannot relate them. Here each frame gets

- a `Lens`: projection (rectilinear, equidistant / equisolid / stereographic fisheye),
  focal length in pixels, principal point and one radial distortion term, mapping pixels
  to unit rays in the camera frame (x right, y down, z forward) and back; and
- a rotation `R` from its camera frame to the reference frame (the reference camera, or
  later the celestial frame once plate solving exists): ray_ref = R @ ray_cam.

Stars are points at infinity, so two cameras that see the same sky differ only by a 3D
rotation (plus lens errors). `match_rotation` finds it from star patterns: triangles of
neighbouring stars, described by their angular sides (invariant under rotation, nearly
invariant to a few percent of focal-length error through the side ratios), RANSAC over
Kabsch rotations, then a least-squares refinement of the rotation, the focal length and k1
of the frame being solved. `align_sky` solves a set of frames, each against the frame it
matches best among those already solved (so a 35 mm can attach through a 14 mm).

Pure NumPy + OpenCV (core dependencies). Deterministic: no random sampling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import cv2
import numpy as np

from lumora.core.color import luminance

Projection = Literal["rectilinear", "equidistant", "equisolid", "stereographic"]
PROJECTIONS: tuple[str, ...] = ("rectilinear", "equidistant", "equisolid", "stereographic")
FULL_FRAME_WIDTH_MM = 36.0


# ---- lenses -------------------------------------------------------------------------------------

def _r_of_theta(projection: str, theta: np.ndarray) -> np.ndarray:
    """Undistorted image radius over focal length for an off-axis angle theta."""
    if projection == "rectilinear":
        return np.tan(theta)
    if projection == "equidistant":
        return theta
    if projection == "equisolid":
        return 2 * np.sin(theta / 2)
    if projection == "stereographic":
        return 2 * np.tan(theta / 2)
    raise ValueError(f"unknown projection {projection!r}")


def _theta_of_r(projection: str, r: np.ndarray) -> np.ndarray:
    if projection == "rectilinear":
        return np.arctan(r)
    if projection == "equidistant":
        return r
    if projection == "equisolid":
        return 2 * np.arcsin(np.clip(r / 2, -1, 1))
    if projection == "stereographic":
        return 2 * np.arctan(r / 2)
    raise ValueError(f"unknown projection {projection!r}")


def max_theta(projection: str) -> float:
    """Largest off-axis angle a projection can image (radians)."""
    return {"rectilinear": np.radians(85.0), "equidistant": np.pi,
            "equisolid": np.pi, "stereographic": np.radians(170.0)}[projection]


@dataclass
class Lens:
    """Pixel <-> camera ray model. Distortion: r_d = r * (1 + k1 * r^2), r in focal units.

    max_angle_deg: the image circle of a circular fisheye (pixels further off-axis are
    black, not sky); None when the whole rectangle is image."""

    projection: str
    focal_px: float
    cx: float
    cy: float
    width: int
    height: int
    k1: float = 0.0
    max_angle_deg: float | None = None

    def __post_init__(self) -> None:
        if self.projection not in PROJECTIONS:
            raise ValueError(f"unknown projection {self.projection!r}; use one of "
                             f"{', '.join(PROJECTIONS)}")
        if self.focal_px <= 0:
            raise ValueError("focal length must be positive")

    @classmethod
    def from_focal_mm(cls, focal_mm: float, width: int, height: int,
                      projection: str = "rectilinear",
                      sensor_width_mm: float = FULL_FRAME_WIDTH_MM) -> Lens:
        """From the focal length in mm and the sensor width along the image's long side."""
        return cls(projection, focal_mm / sensor_width_mm * max(width, height),
                   (width - 1) / 2, (height - 1) / 2, width, height)

    def with_(self, **kw) -> Lens:
        return Lens(**{**asdict(self), **kw})

    def pixel_scale_deg(self) -> float:
        """Degrees per pixel at the image centre."""
        return float(np.degrees(1.0 / self.focal_px))

    def to_rays(self, xy: np.ndarray) -> np.ndarray:
        """N x 2 pixel coordinates -> N x 3 unit rays in the camera frame."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        u = (xy[:, 0] - self.cx) / self.focal_px
        v = (xy[:, 1] - self.cy) / self.focal_px
        rd = np.hypot(u, v)
        r = rd.copy()
        if self.k1:
            for _ in range(20):  # Newton on r * (1 + k1 r^2) = rd
                f = r * (1 + self.k1 * r * r) - rd
                r = r - f / (1 + 3 * self.k1 * r * r)
        theta = _theta_of_r(self.projection, r)
        safe = np.where(rd > 1e-12, rd, 1.0)
        dx, dy = np.where(rd > 1e-12, u / safe, 0.0), np.where(rd > 1e-12, v / safe, 0.0)
        s = np.sin(theta)
        return np.stack([s * dx, s * dy, np.cos(theta)], axis=1)

    def to_pixels(self, rays: np.ndarray, clip: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """N x 3 rays in the camera frame -> (N x 2 pixels, N bool: lands inside the image).

        clip=False only flags rays the projection cannot image (not the image bounds)."""
        rays = np.asarray(rays, np.float64).reshape(-1, 3)
        rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        theta = np.arccos(np.clip(rays[:, 2], -1, 1))
        ok = theta < max_theta(self.projection)
        if clip and self.max_angle_deg is not None:
            ok &= theta <= np.radians(self.max_angle_deg)
        r = _r_of_theta(self.projection, np.where(ok, theta, 0.0))
        rd = r * (1 + self.k1 * r * r)
        rho = np.hypot(rays[:, 0], rays[:, 1])
        safe = np.where(rho > 1e-12, rho, 1.0)
        dx = np.where(rho > 1e-12, rays[:, 0] / safe, 0.0)
        dy = np.where(rho > 1e-12, rays[:, 1] / safe, 0.0)
        xy = np.stack([self.cx + self.focal_px * rd * dx,
                       self.cy + self.focal_px * rd * dy], axis=1)
        if clip:
            ok &= (xy[:, 0] >= -0.5) & (xy[:, 0] <= self.width - 0.5) \
                & (xy[:, 1] >= -0.5) & (xy[:, 1] <= self.height - 0.5)
        return xy, ok

    def edge_distance(self, xy: np.ndarray) -> np.ndarray:
        """Distance in pixels from each point to the edge of the image (or image circle)."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        d = np.minimum.reduce([xy[:, 0] + 0.5, self.width - 0.5 - xy[:, 0],
                               xy[:, 1] + 0.5, self.height - 0.5 - xy[:, 1]])
        if self.max_angle_deg is not None:
            theta = np.arccos(np.clip(self.to_rays(xy)[:, 2], -1, 1))
            d = np.minimum(d, (np.radians(self.max_angle_deg) - theta) * self.focal_px)
        return d


# ---- stars --------------------------------------------------------------------------------------

def find_stars(img: np.ndarray, mask: np.ndarray | None = None, max_stars: int = 300,
               k: float = 5.0, half: int = 3) -> np.ndarray:
    """Sub-pixel star centroids, brightest first: N x 3 (x, y, flux)."""
    from lumora.multi.astro_stack import _residual, detect_stars

    y = luminance(img).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    r, _, noise = _residual(y)
    peaks = detect_stars(y, mask, k=k, max_stars=max_stars * 2)
    h, w = y.shape
    out = []
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    for x, yc, _ in peaks:
        x, yc = int(x), int(yc)
        if not (half <= x < w - half and half <= yc < h - half):
            continue
        win = np.clip(r[yc - half:yc + half + 1, x - half:x + half + 1] - noise, 0, None)
        s = float(win.sum())
        if s <= 0:
            continue
        out.append((x + (win * xx).sum() / s, yc + (win * yy).sum() / s, s))
    if not out:
        return np.zeros((0, 3))
    arr = np.array(out)
    return arr[np.argsort(-arr[:, 2])][:max_stars]


# ---- matching -----------------------------------------------------------------------------------

def _spread(xy: np.ndarray, lens: Lens, n: int, cells: int = 6) -> np.ndarray:
    """Indices of n stars (given brightest first) spread over the frame: the brightest in
    each of cells x cells regions in turn. Brightness across a frame is distorted
    (vignetting, flat-fielding, the sky each pixel covers), so a global brightest-n list
    differs between cameras; per-region lists agree much better."""
    if len(xy) <= n:
        return np.arange(len(xy))
    cx = np.clip((xy[:, 0] / lens.width * cells).astype(int), 0, cells - 1)
    cy = np.clip((xy[:, 1] / lens.height * cells).astype(int), 0, cells - 1)
    cell = cy * cells + cx
    rank = np.zeros(len(xy), int)
    seen: dict[int, int] = {}
    for i, c in enumerate(cell):  # rank of each star within its cell
        rank[i] = seen.get(int(c), 0)
        seen[int(c)] = rank[i] + 1
    order = np.lexsort((np.arange(len(xy)), rank))
    return np.sort(order[:n])


def _triangles(rays: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of each star with pairs of its k nearest neighbours.

    Returns (T x 3 vertex indices, ordered by opposite side longest first; T x 3 invariants:
    longest side in radians, middle/longest, shortest/longest)."""
    n = len(rays)
    if n < 3:
        return np.zeros((0, 3), int), np.zeros((0, 3))
    ang = np.arccos(np.clip(rays @ rays.T, -1, 1))
    nn = np.argsort(ang, axis=1)[:, 1:k + 1]
    tris = set()
    for i in range(n):
        nb = nn[i]
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                tris.add(tuple(sorted((i, int(nb[a]), int(nb[b])))))
    idx = np.array(sorted(tris), int)
    i, j, m = idx[:, 0], idx[:, 1], idx[:, 2]
    opp = np.stack([ang[j, m], ang[i, m], ang[i, j]], axis=1)  # side opposite each vertex
    order = np.argsort(-opp, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    sides = np.take_along_axis(opp, order, axis=1)
    ok = sides[:, 2] > 1e-6
    sides = sides[ok]
    inv = np.stack([sides[:, 0], sides[:, 1] / sides[:, 0], sides[:, 2] / sides[:, 0]], 1)
    return idx[ok], inv


def kabsch(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Rotation R minimising sum |R @ src_i - dst_i|^2 (rows are vectors)."""
    w = np.ones(len(src)) if weights is None else weights
    h = (src * w[:, None]).T @ dst
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def _rotvec_to_matrix(v: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(v, np.float64).reshape(3, 1))[0]


def rotation_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """Angle of the rotation r1 @ r2.T (0 when equal)."""
    c = (np.trace(np.asarray(r1) @ np.asarray(r2).T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def _pairs(ref_rays: np.ndarray, rays: np.ndarray, rot: np.ndarray, tol: float
           ) -> np.ndarray:
    """One-to-one nearest pairs (i_ref, i) with angle below tol, after rotating rays."""
    if not len(ref_rays) or not len(rays):
        return np.zeros((0, 2), int)
    cos = (rays @ rot.T) @ ref_rays.T  # N x M
    j = np.argmax(cos, axis=1)
    c = cos[np.arange(len(rays)), j]
    found = np.nonzero(c >= np.cos(tol))[0]
    keep, seen_ref = [], set()
    for b in found[np.argsort(-c[found])]:
        a = int(j[b])
        if a not in seen_ref:
            seen_ref.add(a)
            keep.append((a, int(b)))
    return np.array(keep, int).reshape(-1, 2)


def _least_squares(resid, p0: np.ndarray, iters: int = 40, f_scale: float = 1.0
                   ) -> np.ndarray:
    """Small Levenberg-Marquardt with a soft-L1 (IRLS) loss and a numeric Jacobian."""
    p = np.asarray(p0, np.float64).copy()
    lam = 1e-3

    def cost(r):
        return float(np.sum(2 * f_scale**2 * (np.sqrt(1 + (r / f_scale) ** 2) - 1)))

    r = resid(p)
    c = cost(r)
    for _ in range(iters):
        w = 1 / np.sqrt(np.sqrt(1 + (r / f_scale) ** 2))  # sqrt of IRLS weights
        jac = np.empty((len(r), len(p)))
        for i in range(len(p)):
            h = 1e-6 * max(1.0, abs(p[i]))
            d = p.copy()
            d[i] += h
            jac[:, i] = (resid(d) - r) / h
        jw, rw = jac * w[:, None], r * w
        a, g = jw.T @ jw, jw.T @ rw
        improved = False
        for _ in range(10):
            step = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-12), -g)
            r_new = resid(p + step)
            c_new = cost(r_new)
            if c_new < c:
                p, r, lam, improved = p + step, r_new, max(lam / 3, 1e-9), True
                break
            lam *= 4
        if not improved or abs(c - c_new) < 1e-10 * max(c, 1e-12):
            c = min(c, c_new)
            break
        c = c_new
    return p


@dataclass
class Match:
    rotation: np.ndarray  # ref_frame <- camera frame of the solved frame
    lens: Lens  # refined lens of the solved frame
    pairs: np.ndarray  # (index into ref stars, index into this frame's stars)
    rms_px: float  # residual in this frame's pixels
    hypotheses: int = 0


def _refine(ref_rays: np.ndarray, xy: np.ndarray, lens: Lens, rot: np.ndarray,
            fit_focal: bool, fit_k1: bool) -> tuple[np.ndarray, Lens, float]:
    """Least squares on rotation (+ focal, k1) of the frame being solved, in its pixels."""
    def unpack(p):
        r = _rotvec_to_matrix(p[:3]) @ rot
        i = 3
        f = lens.focal_px
        k1 = lens.k1
        if fit_focal:
            f = lens.focal_px * float(np.exp(p[i]))
            i += 1
        if fit_k1:
            k1 = float(p[i])
        return r, lens.with_(focal_px=f, k1=k1)

    def resid(p):
        r, ln = unpack(p)  # ray_ref = r @ ray_cam, so as rows: ray_cam = ray_ref @ r
        proj, _ = ln.to_pixels(ref_rays @ r)
        return (proj - xy).ravel()

    p0 = np.zeros(3 + int(fit_focal) + int(fit_k1))
    if fit_k1:
        p0[-1] = lens.k1
    x = _least_squares(resid, p0)
    r, ln = unpack(x)
    rms = float(np.sqrt(np.mean(np.sum(resid(x).reshape(-1, 2) ** 2, axis=1))))
    return r, ln, rms


def match_rotation(ref_xy: np.ndarray, ref_lens: Lens, xy: np.ndarray, lens: Lens,
                   n_stars: int = 60, k: int = 6, ratio_tol: float = 0.015,
                   scale_tol: float = 0.12, tol_deg: float | None = None,
                   max_hypotheses: int = 3000, min_matches: int = 12,
                   max_rms_px: float = 1.5, fit_focal: bool = True, fit_k1: bool = True
                   ) -> Match | None:
    """Rotation taking this frame's camera rays into the reference frame's camera rays.

    ref_xy, xy: star pixel positions, brightest first (from `find_stars`). Returns None when
    no hypothesis gathers `min_matches` stars or the fit stays worse than `max_rms_px`
    (chance alignments of unrelated star fields)."""
    ref_xy, xy = np.asarray(ref_xy)[:, :2], np.asarray(xy)[:, :2]
    if len(ref_xy) < 3 or len(xy) < 3:
        return None
    ref_rays_all, rays_all = ref_lens.to_rays(ref_xy), lens.to_rays(xy)
    # the wider frame needs more stars to contain the narrower frame's brightest ones
    area = (ref_lens.focal_px / lens.focal_px) ** 2
    n_ref = int(np.clip(n_stars * max(1.0, 1 / area), n_stars, 4 * n_stars))
    n_mov = int(np.clip(n_stars * max(1.0, area), n_stars, 4 * n_stars))
    ra = ref_rays_all[_spread(ref_xy, ref_lens, n_ref)]
    rb = rays_all[_spread(xy, lens, n_mov)]
    ta, ia = _triangles(ra, k)
    tb, ib = _triangles(rb, k)
    if not len(ta) or not len(tb):
        return None
    order = np.argsort(ia[:, 1])
    sa = ia[order]
    lo = np.searchsorted(sa[:, 1], ib[:, 1] - ratio_tol)
    hi = np.searchsorted(sa[:, 1], ib[:, 1] + ratio_tol)
    hyps = []
    for b in range(len(ib)):
        if hi[b] <= lo[b]:
            continue
        cand = sa[lo[b]:hi[b]]
        ok = (np.abs(cand[:, 2] - ib[b, 2]) <= ratio_tol) \
            & (np.abs(cand[:, 0] / ib[b, 0] - 1) <= scale_tol)
        for a in order[lo[b]:hi[b]][ok]:
            hyps.append((float(np.abs(ia[a, 1:] - ib[b, 1:]).sum()), int(a), b))
    if not hyps:
        return None
    hyps.sort()
    hyps = hyps[:max_hypotheses]
    pix = max(ref_lens.pixel_scale_deg(), lens.pixel_scale_deg())
    loose = np.radians(tol_deg if tol_deg is not None else max(0.6, 8 * pix))
    best, best_n = None, 0
    for _, a, b in hyps:
        rot = kabsch(rb[tb[b]], ra[ta[a]])
        n = len(_pairs(ra, rb, rot, loose))
        if n > best_n:
            best, best_n = rot, n
    if best is None or best_n < min_matches:
        return None
    # refine on all stars with a shrinking tolerance; the lens of this frame is refined too
    rot, ln = best, lens
    rms = float("inf")
    pairs = np.zeros((0, 2), int)
    for tol in np.geomspace(loose, np.radians(3 * pix), 4):
        rays_now = ln.to_rays(xy)
        pairs = _pairs(ref_rays_all, rays_now, rot, float(tol))
        if len(pairs) < min_matches:
            return None
        # refine in this frame's pixels: reference rays (rows) @ rot land in this camera
        rot, ln, rms = _refine(ref_rays_all[pairs[:, 0]], xy[pairs[:, 1]], ln, rot,
                               fit_focal, fit_k1 and len(pairs) >= 20)
    if rms > max_rms_px:
        return None
    return Match(rotation=rot, lens=ln, pairs=pairs, rms_px=rms, hypotheses=len(hyps))


# ---- many frames --------------------------------------------------------------------------------

@dataclass
class FrameAlignment:
    index: int
    lens: Lens
    rotation: list[list[float]] | None = None  # reference frame <- camera frame
    solved_against: int | None = None
    matched_stars: int = 0
    rms_px: float | None = None
    stars: int = 0
    note: str = ""

    @property
    def solved(self) -> bool:
        return self.rotation is not None

    def R(self) -> np.ndarray:
        if self.rotation is None:
            raise ValueError(f"frame {self.index} is not aligned")
        return np.asarray(self.rotation, np.float64)

    def pixels_to_sky(self, xy: np.ndarray) -> np.ndarray:
        """Pixels of this frame -> unit rays in the reference (sky) frame."""
        return self.lens.to_rays(xy) @ self.R().T

    def sky_to_pixels(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit rays in the reference frame -> (pixels in this frame, inside-image flags)."""
        return self.lens.to_pixels(np.asarray(rays) @ self.R())

    def pointing(self) -> dict[str, float] | None:
        """Optical axis in the reference frame, as (azimuth-like, elevation-like) degrees."""
        if self.rotation is None:
            return None
        z = self.R()[:, 2]
        return {"x_deg": round(float(np.degrees(np.arctan2(z[0], z[2]))), 3),
                "y_deg": round(float(np.degrees(np.arcsin(np.clip(-z[1], -1, 1)))), 3)}

    def to_json(self) -> dict[str, Any]:
        return {"index": self.index, "lens": asdict(self.lens), "rotation": self.rotation,
                "solved_against": self.solved_against, "matched_stars": self.matched_stars,
                "rms_px": None if self.rms_px is None else round(self.rms_px, 3),
                "stars": self.stars, "pointing": self.pointing(), "note": self.note}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> FrameAlignment:
        return cls(index=d["index"], lens=Lens(**d["lens"]), rotation=d.get("rotation"),
                   solved_against=d.get("solved_against"),
                   matched_stars=d.get("matched_stars", 0), rms_px=d.get("rms_px"),
                   stars=d.get("stars", 0), note=d.get("note", ""))


@dataclass
class SkyAlignment:
    reference: int
    frames: list[FrameAlignment] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"reference": self.reference, "frame": "reference camera",
                "frames": [f.to_json() for f in self.frames]}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> SkyAlignment:
        return cls(reference=d["reference"],
                   frames=[FrameAlignment.from_json(f) for f in d["frames"]])


def align_sky(stars: Sequence[np.ndarray], lenses: Sequence[Lens], reference: int | None = None,
              fit_focal: bool = True, fit_k1: bool = True, **match_kw) -> SkyAlignment:
    """Align every frame to the reference frame's camera.

    stars: per frame, N x 2+ star pixel positions brightest first (`find_stars`).
    reference: defaults to the widest lens (it overlaps the most). Frames are solved
    greedily: each round, every unsolved frame is matched against every solved one and the
    match with the most stars is kept, so narrow frames can attach through wider ones.
    The reference lens is held fixed; other lenses get their focal length and k1 refined
    (k1 only once at least 20 stars match).
    """
    if len(stars) != len(lenses):
        raise ValueError("one lens per frame")
    n = len(stars)
    if reference is None:
        fov = [ln.focal_px / max(ln.width, ln.height) for ln in lenses]
        fov = [f * (0.5 if ln.projection != "rectilinear" else 1.0)
               for f, ln in zip(fov, lenses, strict=True)]
        reference = int(np.argmin(fov))
    frames = [FrameAlignment(i, lenses[i], stars=len(stars[i])) for i in range(n)]
    ref = frames[reference]
    ref.rotation = np.eye(3).tolist()
    ref.solved_against, ref.matched_stars, ref.rms_px = reference, len(stars[reference]), 0.0
    ref.note = "reference"
    tried: set[tuple[int, int]] = set()
    while True:
        best = None
        for i in range(n):
            if frames[i].solved:
                continue
            for j in range(n):
                if not frames[j].solved or (i, j) in tried:
                    continue
                tried.add((i, j))
                m = match_rotation(stars[j], frames[j].lens, stars[i], lenses[i],
                                   fit_focal=fit_focal, fit_k1=fit_k1, **match_kw)
                if m is not None and (best is None or len(m.pairs) > len(best[2].pairs)):
                    best = (i, j, m)
        if best is None:
            break
        i, j, m = best
        f = frames[i]
        f.lens = m.lens
        f.rotation = (frames[j].R() @ m.rotation).tolist()
        f.solved_against, f.matched_stars, f.rms_px = j, int(len(m.pairs)), m.rms_px
        tried = {t for t in tried if t[0] != i}  # it may help others now
        tried = {t for t in tried if t[1] != i}
    for f in frames:
        if not f.solved:
            f.note = "no star pattern in common with any aligned frame"
    return SkyAlignment(reference=reference, frames=frames)
