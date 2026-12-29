"""Wide-angle sky registration: a star-sphere rotation plus a smooth field of local shifts.

`astro_stack.register_sky` fits one 2-D rotation and shift. On a wide lens the sky does not
move rigidly in the image, so the centre aligns and the corners drift (issue #78). Here a
frame is mapped in two steps:

1. Base warp. With a lens (focal length and projection, `skymap.Lens`) the star patterns of
   the two frames give the 3-D rotation between them (`skymap.match_rotation`), and each
   pixel goes through pixel -> ray -> rotation -> pixel. Without a lens, or when no pattern
   matches, the rigid warp of `register_sky` is the starting guess.
2. Residual field. Refraction near the horizon and lens distortion leave shifts of up to a
   few pixels that change slowly over the frame. The base-warped frame is compared with the
   reference in tiles of star-only images (phase correlation; 64 px, more on large
   frames, so that a tile holds several stars); tiles that disagree with their neighbours
   (clouds, satellites) are dropped, and a smoothing thin-plate spline through the rest
   gives the correction everywhere. It is kept only when the stars fit better with it.

The spline needs SciPy (`lumora[astro]`); without it the base warp is used alone and the
report says so. `measure_registration` compares the rigid warp with this one in the centre,
edges and corners: the number the stack and composite plans decide on.

Pixel coordinates: centres at integers. A warp maps reference pixels to the other frame's
pixels (the direction `cv2.remap` wants).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from lumora.multi.astro_stack import _area, _star_image, register_sky
from lumora.multi.skymap import Lens, find_stars, match_rotation

TILE = 64  # smallest tile; neighbours overlap by half
TILES_ACROSS = 28  # at most this many whole tiles along the long side
MAX_STARS = 4000  # brightest stars looked at per frame
MIN_STARS = 3  # stars a tile needs in both frames: fewer correlate by chance
MIN_RESPONSE = 0.15  # phase-correlation peak below this: no common stars in the tile
MAX_SHIFT = 20.0
MIN_TILES = 12
MIN_AGREE = 0.5  # share of tiles that must agree; fewer means the base warp itself is off
NODE = 16  # spacing of the exact warp samples `SkyWarp.maps` interpolates between
WIDE_CORNER_PX = 1.0  # the rigid warp is good enough below this corner residual (#78)


# ---- residual field ------------------------------------------------------------------------

@dataclass
class ShiftField:
    """Smooth local shifts on a coarse grid covering an image of `height` x `width`."""

    grid: np.ndarray  # gh x gw x 2 (dx, dy), in pixels
    height: int
    width: int

    def at(self, xy: np.ndarray) -> np.ndarray:
        """Shifts (N x 2) at pixel positions, bicubic between grid nodes."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        gh, gw = self.grid.shape[:2]
        u = np.clip((xy[:, 0] + 0.5) * gw / self.width - 0.5, 0, gw - 1)
        v = np.clip((xy[:, 1] + 0.5) * gh / self.height - 0.5, 0, gh - 1)
        return _sample(self.grid, u, v).astype(np.float64)

    def scaled(self, s: float, height: int, width: int) -> ShiftField:
        """The same field for the image resized by `s`."""
        return ShiftField(self.grid * np.float32(s), height, width)

    def max_px(self) -> float:
        return float(np.linalg.norm(self.grid, axis=2).max())


def _sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """cv2.remap at N points (it limits a map's sides to 32767, so N is wrapped)."""
    n = len(u)
    cols = 4096
    rows = -(-n // cols)
    mu, mv = np.zeros((2, rows * cols), np.float32)
    mu[:n], mv[:n] = u, v
    out = cv2.remap(img.astype(np.float32), mu.reshape(rows, cols), mv.reshape(rows, cols),
                    cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(rows * cols, -1)[:n]


def tile_size(height: int, width: int) -> int:
    return max(TILE, round(max(height, width) / TILES_ACROSS / 16) * 16)


def _count_in_tiles(xy: np.ndarray, height: int, width: int) -> np.ndarray:
    """Integral image of the number of points per pixel."""
    n = np.zeros((height, width), np.uint8)
    p = np.round(xy[:, :2]).astype(int)
    p = p[(p >= 0).all(axis=1) & (p[:, 0] < width) & (p[:, 1] < height)]
    n[p[:, 1], p[:, 0]] = 1
    return cv2.integral(n)


def star_shifts(ref: np.ndarray, mov: np.ndarray, valid: np.ndarray, stars: np.ndarray,
                moved_stars: np.ndarray) -> np.ndarray:
    """Local shifts between two star images: T x 4 (tile centre x, y, dx, dy), such that
    mov(p + d) shows what ref(p) shows. Only tiles at least 95 % `valid` that hold MIN_STARS
    of `stars` (in ref) and of `moved_stars` (in mov) are measured."""
    h, w = ref.shape
    size = tile_size(h, w)
    win = cv2.createHanningWindow((size, size), cv2.CV_32F)
    area = cv2.integral(valid.astype(np.uint8))
    counts = _count_in_tiles(stars, h, w), _count_in_tiles(moved_stars, h, w)

    def total(t: np.ndarray, y: int, x: int) -> int:
        return t[y + size, x + size] - t[y, x + size] - t[y + size, x] + t[y, x]

    out = []
    for y in range(0, h - size + 1, size // 2):
        for x in range(0, w - size + 1, size // 2):
            if total(area, y, x) < 0.95 * size * size \
                    or min(total(c, y, x) for c in counts) < MIN_STARS:
                continue
            a, b = ref[y:y + size, x:x + size], mov[y:y + size, x:x + size]
            if a.max() <= 0 or b.max() <= 0:
                continue
            (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
            if resp > MIN_RESPONSE and max(abs(dx), abs(dy)) < MAX_SHIFT:
                out.append((x + (size - 1) / 2, y + (size - 1) / 2, dx, dy))
    return np.array(out, np.float64).reshape(-1, 4)


def reject_outliers(tiles: np.ndarray, k: int = 9, tol: float = 0.75) -> np.ndarray:
    """Which tiles agree (within `tol` px) with the median shift of their k nearest."""
    n = len(tiles)
    if n == 0:
        return np.zeros(0, bool)
    keep = np.empty(n, bool)
    for i in range(0, n, 512):
        d2 = ((tiles[i:i + 512, None, :2] - tiles[None, :, :2]) ** 2).sum(axis=2)
        nb = np.argpartition(d2, min(k, n) - 1, axis=1)[:, :min(k, n)]
        med = np.median(tiles[nb][:, :, 2:], axis=1)
        keep[i:i + 512] = np.hypot(*(tiles[i:i + 512, 2:] - med).T) < tol
    return keep


def fit_field(tiles: np.ndarray, height: int, width: int, smoothing: float = 2.0) -> ShiftField:
    """Smoothing thin-plate spline through tile shifts, sampled about three times per tile.

    smoothing is in units of the tile's area, the scale of the spline's kernel (r^2 log r), so it
    means the same at any frame size and tile count. Raises ImportError without SciPy."""
    from scipy.interpolate import RBFInterpolator

    size = tile_size(height, width)
    node = 0.3 * size
    gh, gw = max(2, int(height / node)), max(2, int(width / node))
    gx = (np.arange(gw) + 0.5) * width / gw - 0.5
    gy = (np.arange(gh) + 0.5) * height / gh - 0.5
    # beyond the outermost tile centres the spline is only extrapolating: hold its edge value
    lo, hi = tiles[:, :2].min(axis=0), tiles[:, :2].max(axis=0)
    pts = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    pts = np.clip(pts, lo - size / 2, hi + size / 2)
    rbf = RBFInterpolator(tiles[:, :2], tiles[:, 2:], kernel="thin_plate_spline",
                          smoothing=smoothing * size ** 2, neighbors=min(60, len(tiles)))
    return ShiftField(rbf(pts).reshape(gh, gw, 2).astype(np.float32), height, width)


# ---- warps -----------------------------------------------------------------------------------

@dataclass
class SkyWarp:
    """Reference pixels -> pixels of another frame of the same size."""

    model: str  # "lens" (rotation through the lens) or "rigid"
    height: int
    width: int
    affine: np.ndarray | None = None  # 2 x 3, model "rigid"
    lens: Lens | None = None
    rotation: np.ndarray | None = None  # reference camera <- this camera, model "lens"
    field: ShiftField | None = None

    @classmethod
    def rigid(cls, affine: np.ndarray, height: int, width: int) -> SkyWarp:
        return cls("rigid", height, width, affine=np.asarray(affine, np.float64))

    def points(self, xy: np.ndarray) -> np.ndarray:
        """N x 2 reference pixels -> N x 2 pixels here; far outside the frame (-1e6) where
        the lens cannot image the ray."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if self.field is not None:
            xy = xy + self.field.at(xy)
        if self.model == "rigid":
            return xy @ self.affine[:, :2].T + self.affine[:, 2]
        out, ok = self.lens.to_pixels(self.lens.to_rays(xy) @ self.rotation, clip=False)
        out[~ok] = -1e6
        return out

    def inverse(self, xy: np.ndarray, steps: int = 6) -> np.ndarray:
        """Reference pixels that show the given pixels here, by fixed-point steps from the
        rigid part (the mapping of a slowly turning sky is close to one)."""
        c = np.array([[self.width / 2, self.height / 2]])
        d = 0.1 * min(self.width, self.height)
        p = self.points(np.concatenate([c, c + [[d, 0]], c + [[0, d]]]))
        jac = np.column_stack([p[1] - p[0], p[2] - p[0]]) / d
        inv = np.linalg.pinv(jac)
        q = (xy - p[0]) @ inv.T + c
        for _ in range(steps):
            q = q + (xy - self.points(q)) @ inv.T
        return q

    def maps(self, y0: int = 0, y1: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Dense (map_x, map_y) for cv2.remap, for output rows y0..y1 (default: all). Exact
        every NODE pixels, bilinear between (the mapping is smooth: the error is far below
        0.02 px); the same values whichever strip a row is in."""
        w = self.width
        y1 = self.height if y1 is None else y1
        top = y0 // NODE
        gx = np.arange(0, w + NODE, NODE, dtype=np.float64)
        gy = np.arange(top, (y1 - 1) // NODE + 2, dtype=np.float64) * NODE
        nodes = self.points(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
                            ).reshape(len(gy), len(gx), 2).astype(np.float32)
        ix, fx = np.divmod(np.arange(w), NODE)
        fx = (fx / NODE).astype(np.float32)[:, None]
        cols = nodes[:, ix] * (1 - fx) + nodes[:, ix + 1] * fx  # gh x w x 2
        iy, fy = np.divmod(np.arange(y0, y1), NODE)
        iy -= top
        fy = (fy / NODE).astype(np.float32)[:, None]
        mx = cols[iy, :, 0] * (1 - fy) + cols[iy + 1, :, 0] * fy
        my = cols[iy, :, 1] * (1 - fy) + cols[iy + 1, :, 1] * fy
        return mx, my

    def covered(self, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Where this frame has data for the reference pixel (bool H x W)."""
        mx, my = maps
        return (mx >= 0) & (mx <= self.width - 1) & (my >= 0) & (my <= self.height - 1)

    @staticmethod
    def area_scale(maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Pixels of this frame per reference pixel: multiply a warped layer by it to keep
        its integrated light."""
        mx, my = maps
        dxdy, dxdx = np.gradient(mx)
        dydy, dydx = np.gradient(my)
        return np.abs(dxdx * dydy - dxdy * dydx).astype(np.float32)


def apply_maps(img: np.ndarray, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


# ---- registration ------------------------------------------------------------------------------

@dataclass
class ZoneResidual:
    """Median residual in pixels near the centre, the edges and the corners of the frame;
    None where nothing could be measured (no sky, no stars)."""

    centre: float | None
    edge: float | None
    corner: float | None

    @classmethod
    def measure(cls, xy: np.ndarray, err: np.ndarray, height: int, width: int
                ) -> ZoneResidual:
        """From errors at pixel positions. Zones by distance from the centre as a share of
        the half diagonal: below 0.35, 0.35-0.75, above 0.75."""
        r = np.hypot(xy[:, 0] - (width - 1) / 2, xy[:, 1] - (height - 1) / 2) \
            / np.hypot(width / 2, height / 2)

        def med(sel, n_min=3):
            return round(float(np.median(err[sel])), 3) if sel.sum() >= n_min else None

        return cls(med(r < 0.35), med((r >= 0.35) & (r < 0.75)), med(r >= 0.75))

    def scaled(self, s: float) -> ZoneResidual:
        return ZoneResidual(*(None if v is None else round(v * s, 3)
                              for v in (self.centre, self.edge, self.corner)))

    def worst(self) -> float:
        return max((v for v in (self.centre, self.edge, self.corner) if v is not None),
                   default=0.0)


@dataclass
class WarpReport:
    """What registering one frame measured, in that frame's pixels."""

    model: str
    matched_stars: int
    rigid: ZoneResidual  # rigid warp against the final one, inside the sky
    final: ZoneResidual  # stars of the two frames after the final warp
    tiles: int = 0  # tiles the residual field was fitted to
    tiles_rejected: int = 0
    field_max_px: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"warp": self.model, "matched_stars": self.matched_stars,
                "rigid_px": asdict(self.rigid), "residual_px": asdict(self.final),
                "field_tiles": self.tiles, "tiles_rejected": self.tiles_rejected,
                "field_max_px": self.field_max_px, "note": self.note}


def _shrunk(img: np.ndarray, size: tuple[int, int],
            downscale: Callable[[np.ndarray, tuple[int, int]], np.ndarray] = _area) -> np.ndarray:
    if (img.shape[1], img.shape[0]) == size:
        return img.astype(np.float32, copy=False)
    return downscale(img, size)


def _scaled_lens(lens: Lens, s: float, height: int, width: int) -> Lens:
    return lens.with_(focal_px=lens.focal_px * s, cx=(lens.cx + 0.5) * s - 0.5,
                      cy=(lens.cy + 0.5) * s - 0.5, height=height, width=width)


def _nearest(a: np.ndarray, b: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbours of two point sets within `tol`: index arrays (i_a, i_b)."""
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    j = d.argmin(axis=1)
    i = np.arange(len(a))
    ok = (d.argmin(axis=0)[j] == i) & (d[i, j] <= tol)
    return i[ok], j[ok]


def _misfit(warp: SkyWarp, stars_a: np.ndarray, stars_b: np.ndarray, tol: float = 3.0) -> float:
    """Mean distance from each mapped star to the nearest star of the other frame, cut at
    `tol` px; stars mapped outside the frame do not count."""
    p = warp.points(stars_a[:, :2])
    p = p[(p >= 0).all(axis=1) & (p <= [warp.width - 1, warp.height - 1]).all(axis=1)]
    if not len(p) or not len(stars_b):
        return tol
    from scipy.spatial import cKDTree

    d, _ = cKDTree(stars_b[:, :2]).query(p, distance_upper_bound=tol)
    return float(np.minimum(d, tol).mean())


@dataclass
class SkyStars:
    """A frame prepared for registration, at most `max_side` large (the reference of a
    sequence is prepared once)."""

    small: np.ndarray
    image: np.ndarray  # star-only image
    stars: np.ndarray  # x, y, flux; brightest first
    height: int  # of the full frame
    width: int

    @classmethod
    def of(cls, img: np.ndarray, sky_mask: np.ndarray | None = None, max_side: int = 4800,
           downscale: Callable[[np.ndarray, tuple[int, int]], np.ndarray] = _area) -> SkyStars:
        h, w = img.shape[:2]
        s = min(1.0, max_side / max(h, w))
        size = max(1, round(w * s)), max(1, round(h * s))
        small = _shrunk(img, size, downscale)
        m = None if sky_mask is None else (_shrunk(sky_mask, size) > 0.5).astype(np.float32)
        return cls(small, _star_image(small, None), find_stars(small, m, max_stars=MAX_STARS),
                   h, w)


def register_sky_wide(ref: np.ndarray | SkyStars, mov: np.ndarray,
                      sky_mask: np.ndarray | None = None, lens: Lens | None = None,
                      field: bool = True, max_side: int = 4800,
                      downscale: Callable[[np.ndarray, tuple[int, int]], np.ndarray] = _area
                      ) -> tuple[SkyWarp, WarpReport]:
    """Map `ref`'s sky pixels into `mov` (same camera and size), with what was measured.

    sky_mask (1 = sky, any size) applies to both frames, as in `register_sky`. `lens` is the
    nominal lens at the frames' size. Measured on copies of at most `max_side`, made with
    `downscale(img, (w, h))`. Frames may be float16. `ref` may be a `SkyStars.of` made with
    the same mask, max_side and downscale."""
    if not isinstance(ref, SkyStars):
        ref = SkyStars.of(ref, sky_mask, max_side, downscale)
    other = SkyStars.of(mov, sky_mask, max_side, downscale)
    h, w = ref.height, ref.width
    s = min(1.0, max_side / max(h, w))
    a, b = ref.small, other.small
    sh, sw = a.shape[:2]
    sky = np.ones((sh, sw), bool) if sky_mask is None else \
        _shrunk(sky_mask, (sw, sh)) > 0.5
    m = None if sky_mask is None else sky.astype(np.float32)
    rigid = SkyWarp.rigid(register_sky(a, b, m), sh, sw)
    stars_a, stars_b = ref.stars, other.stars
    warp, notes, matched = rigid, [], 0
    if lens is None:
        notes.append("no lens given: rigid warp as the starting guess")
    else:
        ln = _scaled_lens(lens, s, sh, sw)
        # the lens is nominal: its distortion may leave a few pixels for the field to take
        match = match_rotation(stars_a, ln, stars_b, ln, fit_focal=False, fit_k1=False,
                               max_rms_px=4.0)
        if match is None:
            notes.append("no common star pattern through this lens: rigid warp used")
        else:
            warp = SkyWarp("lens", sh, sw, lens=ln, rotation=match.rotation)
            matched = len(match.pairs)
    n_kept = n_bad = 0
    if field:
        maps = warp.maps()
        moved = apply_maps(other.image, maps)
        valid = sky & warp.covered(maps)
        if m is not None:
            valid &= apply_maps(m, maps) > 0.5
        tiles = star_shifts(ref.image, moved, valid, stars_a, warp.inverse(stars_b[:, :2]))
        good = reject_outliers(tiles)
        n_kept, n_bad = int(good.sum()), int((~good).sum())
        if n_kept < MIN_TILES:
            notes.append("too few tiles with common stars for a residual field")
            n_kept = 0
        elif n_kept < MIN_AGREE * len(tiles):
            notes.append("the tiles' shifts do not agree, so no residual field was fitted: "
                         "the starting warp is off" + (" (give the lens's focal length)"
                                                       if lens is None else ""))
            n_kept = 0
        else:
            try:
                before = _misfit(warp, stars_a, stars_b)
                warp.field = fit_field(tiles[good], sh, sw)
                if _misfit(warp, stars_a, stars_b) >= before:  # nothing to correct: only noise
                    warp.field, n_kept = None, 0
            except ImportError:
                notes.append("residual field skipped: it needs SciPy "
                             "(pip install 'lumora[astro]')")
                n_kept = 0
    # the rigid warp against the final one, over the sky both frames show
    gx, gy = np.meshgrid(np.linspace(0, sw - 1, 48), np.linspace(0, sh - 1, 32))
    xy = np.stack([gx.ravel(), gy.ravel()], 1)
    p = warp.points(xy)
    q = np.round(np.clip(p, 0, [sw - 1, sh - 1])).astype(int)
    ok = sky[np.round(xy[:, 1]).astype(int), np.round(xy[:, 0]).astype(int)] \
        & (p >= 0).all(axis=1) & (p <= [sw - 1, sh - 1]).all(axis=1) & sky[q[:, 1], q[:, 0]]
    plain = SkyWarp.rigid(rigid.affine, sh, sw)
    drift = ZoneResidual.measure(xy[ok], np.linalg.norm(plain.points(xy[ok]) - p[ok], axis=1),
                                 sh, sw)
    # the stars themselves after the final warp
    mapped = warp.points(stars_a[:, :2])
    mapped = mapped[:1500]  # the brightest: enough for a median, and the pairs are dense
    ia, ib = _nearest(mapped, stars_b[:1500, :2], 3.0)
    left = ZoneResidual.measure(
        stars_a[ia, :2], np.linalg.norm(mapped[ia] - stars_b[ib, :2], axis=1), sh, sw)
    fmax = warp.field.max_px() if warp.field is not None else 0.0
    report = WarpReport(warp.model, matched or len(ia), drift.scaled(1 / s),
                        left.scaled(1 / s), n_kept, n_bad, round(fmax / s, 3),
                        "; ".join(notes))
    return _full_size(warp, s, h, w, lens), report


def _full_size(warp: SkyWarp, s: float, h: int, w: int, lens: Lens | None) -> SkyWarp:
    if s == 1.0:
        return warp
    out = SkyWarp(warp.model, h, w, rotation=warp.rotation)
    if warp.model == "lens":
        out.lens = lens
    else:  # p' = A p + t between small pixels, whose centres sit at (p + 0.5) / s - 0.5
        a, t = warp.affine[:, :2], warp.affine[:, 2]
        c = np.full(2, 0.5)
        out.affine = np.column_stack([a, (t + c - a @ c) / s - c + a @ c])
    if warp.field is not None:
        out.field = warp.field.scaled(1 / s, h, w)
    return out


# ---- which model a sequence needs ----------------------------------------------------------------

@dataclass
class RegistrationMeasure:
    """How far the rigid warp misses on the frames that moved most, in full-size pixels."""

    rigid: ZoneResidual
    final: ZoneResidual
    frames: list[int]  # measured against the reference
    lens: str | None = None
    note: str = ""

    @property
    def needs_wide(self) -> bool:
        """The rule: the rigid warp misses by a pixel or more in the corners (or at the
        edges when the corners show no sky), and the stars say the wide-angle warp is
        closer."""
        if (self.final.centre, self.final.edge, self.final.corner) == (None, None, None):
            return False
        outer = self.rigid.corner if self.rigid.corner is not None else self.rigid.edge
        return outer is not None and outer >= WIDE_CORNER_PX \
            and self.final.worst() < self.rigid.worst()


def describe_lens(lens: Lens | None) -> str | None:
    if lens is None:
        return None
    half = lens.to_rays(np.array([[-0.5, lens.cy]]))[0]
    return f"{lens.projection}, {2 * np.degrees(np.arccos(half[2])):.0f} degrees across"


def measure_registration(frames: Sequence[np.ndarray], reference: int,
                         sky_mask: np.ndarray | None, lens: Lens | None,
                         px_scale: float = 1.0, candidates: Sequence[int] | None = None,
                         max_side: int = 2400) -> RegistrationMeasure:
    """Compare the rigid and the wide-angle warp on the first and last of `candidates`
    (default: all frames), where the sky has turned furthest from the reference.

    px_scale: full-size pixels per pixel of `frames` (2 for half-size RAW decodes)."""
    idx = [i for i in (candidates if candidates is not None else range(len(frames)))
           if i != reference]
    return measure_against(frames[reference], frames, sorted({idx[0], idx[-1]}) if idx else [],
                           sky_mask, lens, px_scale, max_side)


def measure_against(ref: np.ndarray, frames: Sequence[np.ndarray], idx: Sequence[int],
                    sky_mask: np.ndarray | None, lens: Lens | None, px_scale: float = 1.0,
                    max_side: int = 2400) -> RegistrationMeasure:
    """The same against a separate reference image (e.g. the stack meteors go onto)."""
    if any(frames[i].shape != ref.shape for i in idx):
        none = ZoneResidual(None, None, None)
        return RegistrationMeasure(none, none, [], describe_lens(lens),
                                   "not measured: the frames and the base differ in size")
    reports = [register_sky_wide(ref, frames[i], sky_mask, lens, max_side=max_side)[1]
               for i in idx]
    if not reports:
        none = ZoneResidual(None, None, None)
        return RegistrationMeasure(none, none, [], describe_lens(lens))
    worst = max(reports, key=lambda r: r.rigid.worst())
    return RegistrationMeasure(worst.rigid.scaled(px_scale), worst.final.scaled(px_scale),
                               list(idx), describe_lens(lens), worst.note)


def summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The per-frame rows of a wide registration in a few lines: how many frames went through
    the lens, the worst star offset per zone before (`rigid_px`) and after (`residual_px`),
    and notes with their frame numbers."""
    def worst(key: str) -> dict[str, float | None]:
        return {z: max((r[key][z] for r in rows if r[key][z] is not None), default=None)
                for z in ("centre", "edge", "corner")}

    notes: dict[str, list[int]] = {}
    for r in rows:
        if r["note"]:
            notes.setdefault(r["note"], []).append(r["frame"])
    return {"model": "wide", "frames": len(rows),
            "through_lens": sum(r["warp"] == "lens" for r in rows),
            "rigid_px": worst("rigid_px"), "residual_px": worst("residual_px"),
            "notes": [{"note": n, "frames": f} for n, f in notes.items()]}
