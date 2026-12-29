"""What a frame cannot show of the sky once it is laid on the stars.

The sky turns, the land does not: a frame moved onto the reference's stars brings its own ridge
and trees along, and its own edge. With many frames the clipping throws them out; with a handful
they stay as dark shadows of the skyline up in the sky and as strips along the frame's edge.

Both places are known: the land is where it stands in every frame, and the edge is geometry.
There the median of the frames that do show this piece of sky stands in, moved to the level the
frame would have had (the smooth difference between the two, continued from where it does show
sky). So the stack has no step at the border of a gap, only the grain of the frames that are left.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from lumora.multi.skywarp import SkyWarp

SIDE = 400  # long side of the copies on which the levels are compared
MIN_SHOWN = 0.05  # share of the reference's sky a frame must show to compare levels


def land_of(as_shot: np.ndarray, sky_mask: np.ndarray) -> np.ndarray:
    """H x W uint8, 255 = land: below the mask, and everything that stands on it against the sky
    (`skyline.occluders`), with its soft edge."""
    from lumora.multi.skyline import occluders

    h, w = sky_mask.shape
    land = (sky_mask <= 0.5) | occluders(as_shot, as_shot, sky_mask, round(0.15 * h))
    r = max(1, round(max(h, w) / 1000))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(land.astype(np.uint8) * 255, disc)


class SkyReference:
    """The reference frame, small and without stars, to compare the others' levels with.
    land: `land_of`, None when the land does not count (tracked or sky-only frames)."""

    def __init__(self, ref: np.ndarray, land: np.ndarray | None) -> None:
        self.h, self.w = ref.shape[:2]
        s = min(1.0, SIDE / max(self.h, self.w))
        self.size = (max(2, round(self.w * s)), max(2, round(self.h * s)))
        self.level = cv2.medianBlur(self._small(ref.astype(np.float32, copy=False)), 5)
        self.land = land
        # wider by what the median blur takes in
        self.small_land = None if land is None else cv2.dilate(
            (self._small(land) > 0).astype(np.uint8), np.ones((5, 5), np.uint8))

    def _small(self, a: np.ndarray) -> np.ndarray:
        return cv2.resize(a, self.size, interpolation=cv2.INTER_AREA)

    def offset(self, frame: np.ndarray, warp: SkyWarp) -> np.ndarray | None:
        """Small H x W x C: how much brighter this frame's sky is than the reference's, also
        where it shows none. None when it shows too little to tell."""
        from lumora.multi.panorama import _fill_holes

        w, h = self.size
        fx, fy = self.w / w, self.h / h
        mx, my = np.empty((2, h, w), np.float32)
        row = np.column_stack([(np.arange(w) + 0.5) * fx - 0.5, np.empty(w)])
        for y in range(h):  # row by row: `points` works in float64 and needs a lot of room
            row[:, 1] = (y + 0.5) * fy - 0.5
            at = warp.points(row)
            mx[y], my[y] = (at[:, 0] + 0.5) / fx - 0.5, (at[:, 1] + 0.5) / fy - 0.5
        shown = (mx >= 1) & (mx <= w - 2) & (my >= 1) & (my <= h - 2)
        if self.small_land is not None:
            shown &= (self.small_land | cv2.remap(self.small_land, mx, my, cv2.INTER_NEAREST,
                                                  borderMode=cv2.BORDER_REPLICATE)) == 0
        if shown.mean() < MIN_SHOWN:
            return None
        diff = cv2.remap(self._small(frame.astype(np.float32, copy=False)), mx, my,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        diff = cv2.medianBlur(diff, 5) - self.level
        # without stars it is smooth: go on with a copy a quarter of the size
        size = (max(2, w // 4), max(2, h // 4))
        diff[~shown] = 0
        share = cv2.resize(shown.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        diff = cv2.resize(diff, size, interpolation=cv2.INTER_AREA)
        diff /= np.maximum(share, 1e-6)[..., None]
        return cv2.GaussianBlur(_fill_holes(diff, share > 0.25), (0, 0), max(size) / 50)


class SkyGaps:
    """The gaps of one registered frame, strip by strip."""

    def __init__(self, ref: SkyReference, frame: np.ndarray, warp: SkyWarp) -> None:
        self.warp, self.land = warp, ref.land
        self.h, self.w = ref.h, ref.w
        self.level = ref.offset(frame, warp)

    def missing(self, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Where the gaps are (bool) among output pixels that lie at `maps` in the frame."""
        gap = ~self.warp.covered(maps)
        if self.land is not None:
            gap |= cv2.remap(self.land, *maps, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT) > 0
        return gap

    def levels(self, y0: int, y1: int) -> np.ndarray | float:
        """What the frame's sky is brighter than the reference's in output rows y0..y1."""
        if self.level is None:
            return 0.0
        h, w = self.level.shape[:2]
        xs = (np.arange(self.w, dtype=np.float32) + 0.5) * (w / self.w) - 0.5
        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) * (h / self.h) - 0.5
        return cv2.remap(self.level, *np.meshgrid(xs, ys), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)


def fill_gaps(stack: Any, missing: np.ndarray, gaps: Sequence[SkyGaps | None], y0: int) -> Any:
    """Fill the gaps of a strip (N x rows x W x C, output rows from y0) in place: an array, or a
    tensor on its device. missing: N x rows x W; every pixel is shown by at least one frame."""
    at = missing.any(axis=0)
    if not at.any():
        return stack
    gone = missing[:, at]  # N x pixels
    level = np.zeros((len(gaps), gone.shape[1], stack.shape[-1]), np.float32)
    for i, g in enumerate(gaps):
        rows = 0.0 if g is None else g.levels(y0, y0 + at.shape[0])
        if isinstance(rows, np.ndarray):
            level[i] = rows[at]
    k = (~gone).sum(axis=0)
    if isinstance(stack, np.ndarray):
        v = stack[:, at] - level
        v[gone] = np.inf
        v.sort(axis=0)
        n = np.arange(len(k))
        fill = (v[(k - 1) // 2, n] + v[k // 2, n]) / 2 + level
        got = stack[:, at]
        got[gone] = fill[gone]
        stack[:, at] = got
        return stack
    import torch

    dev = stack.device
    at_t, gone_t, k_t = (torch.from_numpy(x).to(dev) for x in (at, gone, k))
    level_t = torch.from_numpy(level).to(dev)
    got = stack[:, at_t]
    v = torch.where(gone_t[..., None], torch.inf, got - level_t).sort(dim=0).values
    n = torch.arange(len(k), device=dev)
    fill = (v[(k_t - 1) // 2, n] + v[k_t // 2, n]) / 2 + level_t
    stack[:, at_t] = torch.where(gone_t[..., None], fill, got)
    return stack
