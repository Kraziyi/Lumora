"""Panorama stitching in the linear working space.

Two steps, so the AI can look and decide in between:

1. `estimate_cameras` (8-bit work copies, about 0.6 MP each): SIFT features, pairwise
   matching, the largest connected set of frames, rotation-only camera model, bundle
   adjustment and wave correction. The result (`PanoModel`) is plain JSON: focal length and
   rotation per kept frame, which frames did not connect, and the pairwise confidences.
2. `render_panorama` (full resolution float32): warp every frame with the chosen projection,
   per-frame gain compensation (linear, solved like OpenCV's GainCompensator), graph-cut
   seams on a small copy, and a float multi-band (Laplacian pyramid) or feather blend. Never
   quantises the image data; only the measurements run on 8-bit copies.

`largest_valid_rect` measures the biggest axis-aligned crop without empty corners. The
decisions (projection, frames to drop, blend, crop) belong to the `panorama_plan` task.
Hugin through lumora.engines remains the route for hard cases (multi-row, parallax).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

import cv2
import numpy as np

from lumora.core.color import luminance

Projection = Literal["spherical", "cylindrical", "plane", "mercator", "stereographic"]
PROJECTIONS: tuple[str, ...] = ("spherical", "cylindrical", "plane", "mercator",
                                "stereographic")


@dataclass
class Camera:
    focal: float
    ppx: float
    ppy: float
    aspect: float
    R: list[list[float]]

    def K(self, ratio: float = 1.0) -> np.ndarray:
        return np.array([[self.focal * ratio, 0, self.ppx * ratio],
                         [0, self.focal * ratio * self.aspect, self.ppy * ratio],
                         [0, 0, 1]], np.float32)

    def rot(self) -> np.ndarray:
        return np.asarray(self.R, np.float32)


@dataclass
class PanoModel:
    """Camera estimate at the work scale (work image = original * work_scale)."""

    work_scale: float
    size: tuple[int, int]  # original (h, w)
    kept: list[int]
    cameras: list[Camera]
    dropped: list[int] = field(default_factory=list)
    pairs: list[dict] = field(default_factory=list)  # {a, b, confidence, inliers}

    @property
    def warped_scale(self) -> float:
        return float(np.median([c.focal for c in self.cameras]))

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> PanoModel:
        d = dict(d)
        d["cameras"] = [Camera(**c) for c in d["cameras"]]
        d["size"] = tuple(d["size"])
        return cls(**d)

    def fov_deg(self) -> tuple[float, float]:
        """Approximate horizontal and vertical field of view of the whole set."""
        h, w = self.size
        f = self.warped_scale / self.work_scale
        yaws, pitches = [], []
        for c in self.cameras:
            z = c.rot() @ np.array([0, 0, 1], np.float32)
            yaws.append(np.degrees(np.arctan2(z[0], z[2])))
            pitches.append(np.degrees(np.arcsin(np.clip(z[1], -1, 1))))
        yaws = np.unwrap(np.radians(yaws))
        span_h = np.degrees(yaws.max() - yaws.min()) + np.degrees(2 * np.arctan(w / 2 / f))
        span_v = (max(pitches) - min(pitches)) + np.degrees(2 * np.arctan(h / 2 / f))
        return float(min(span_h, 360.0)), float(min(span_v, 180.0))


def to_work8(img: np.ndarray, scale: float) -> np.ndarray:
    """8-bit sRGB work copy for feature detection and seams (measurement only)."""
    from lumora.core.io import to_display

    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return (np.clip(to_display(img), 0, 1) * 255 + 0.5).astype(np.uint8)


def _work_scale(h: int, w: int, megapix: float) -> float:
    return min(1.0, float(np.sqrt(megapix * 1e6 / (h * w))))


def estimate_cameras(frames: Sequence[np.ndarray], work_megapix: float = 0.6,
                     conf_thresh: float = 1.0, wave: str = "horiz") -> PanoModel:
    """Estimate a rotating-camera model. Raises RuntimeError when fewer than 2 frames
    connect."""
    if len(frames) < 2:
        raise ValueError("a panorama needs at least 2 frames")
    h, w = frames[0].shape[:2]
    s = _work_scale(h, w, work_megapix)
    work = [to_work8(f, s) for f in frames]
    finder = cv2.SIFT_create(nfeatures=4000)
    feats = [cv2.detail.computeImageFeatures2(finder, im) for im in work]
    matcher = cv2.detail_BestOf2NearestMatcher(False, 0.65)
    p = matcher.apply2(feats)
    matcher.collectGarbage()
    kept = [int(i) for i in np.asarray(
        cv2.detail.leaveBiggestComponent(feats, p, conf_thresh)).ravel()]
    if len(kept) < 2:
        raise RuntimeError("fewer than 2 frames overlap; check the order or the overlap")
    n = len(frames)
    pairs = [{"a": m.src_img_idx, "b": m.dst_img_idx, "confidence": round(m.confidence, 3),
              "inliers": int(m.num_inliers)}
             for m in p if 0 <= m.src_img_idx < m.dst_img_idx and m.confidence > 0]
    if len(kept) < n:  # re-match only the connected frames
        feats = [cv2.detail.computeImageFeatures2(finder, work[i]) for i in kept]
        p = matcher.apply2(feats)
        matcher.collectGarbage()
    ok, cams = cv2.detail_HomographyBasedEstimator().apply(feats, p, None)
    if not ok:
        raise RuntimeError("camera estimation failed")
    for c in cams:
        c.R = c.R.astype(np.float32)
    adj = cv2.detail_BundleAdjusterRay()
    adj.setConfThresh(conf_thresh)
    adj.setRefinementMask(np.ones((3, 3), np.uint8))
    ok, cams = adj.apply(feats, p, cams)
    if not ok:
        raise RuntimeError("bundle adjustment failed")
    if wave != "none" and len(cams) > 1:
        kind = cv2.detail.WAVE_CORRECT_VERT if wave == "vert" else cv2.detail.WAVE_CORRECT_HORIZ
        rs = cv2.detail.waveCorrect([np.copy(c.R) for c in cams], kind)
        for c, r in zip(cams, rs, strict=True):
            c.R = r
    cameras = [Camera(focal=float(c.focal), ppx=float(c.ppx), ppy=float(c.ppy),
                      aspect=float(c.aspect), R=np.asarray(c.R, np.float32).tolist())
               for c in cams]
    return PanoModel(work_scale=s, size=(h, w), kept=kept, cameras=cameras,
                     dropped=[i for i in range(n) if i not in kept], pairs=pairs)


# ---- rendering ------------------------------------------------------------------------------

def _warp_all(frames: Sequence[np.ndarray], model: PanoModel, projection: str, scale: float,
              interp=cv2.INTER_LINEAR, device="cpu"):
    """Warp frames (resized by `scale`) and their masks. Frames may be larger or smaller than
    the ones the model was estimated on (e.g. estimated on half-size RAW decodes); the
    cameras are scaled to match. Returns corners, images, masks."""
    if projection not in PROJECTIONS:
        raise ValueError(f"unknown projection {projection!r}")
    base = frames[0].shape[1] / model.size[1]
    ratio = scale * base / model.work_scale
    warper = cv2.PyRotationWarper(projection, model.warped_scale * ratio)
    corners, imgs, masks = [], [], []
    for f, cam in zip(frames, model.cameras, strict=True):
        img = f if scale == 1.0 else cv2.resize(f, None, fx=scale, fy=scale,
                                                interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(img, np.float32)
        K, R = cam.K(ratio), cam.rot()
        if device == "cpu":
            corner, warped = warper.warp(img, K, R, interp, cv2.BORDER_CONSTANT)
        else:
            from lumora.accel.panorama import project

            rect, mx, my = warper.buildMaps((img.shape[1], img.shape[0]), K, R)
            corner = rect[:2]
            warped = project(img, mx, my, device)
            del mx, my
        m = np.full(img.shape[:2], 255, np.uint8)
        _, wm = warper.warp(m, K, R, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        # drop the interpolated rim, where border pixels blend with the black outside
        wm = cv2.erode(wm, np.ones((3, 3), np.uint8))
        corners.append((int(corner[0]), int(corner[1])))
        imgs.append(warped.astype(np.float32))
        masks.append(wm)
    return corners, imgs, masks


def _overlaps(corners, imgs, masks):
    """Yield (i, j, mean_i, mean_j, count) over the overlap of every pair."""
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            (xi, yi), (xj, yj) = corners[i], corners[j]
            hi, wi = masks[i].shape
            hj, wj = masks[j].shape
            x0, y0 = max(xi, xj), max(yi, yj)
            x1, y1 = min(xi + wi, xj + wj), min(yi + hi, yj + hj)
            if x1 <= x0 or y1 <= y0:
                continue
            si = (slice(y0 - yi, y1 - yi), slice(x0 - xi, x1 - xi))
            sj = (slice(y0 - yj, y1 - yj), slice(x0 - xj, x1 - xj))
            both = (masks[i][si] > 0) & (masks[j][sj] > 0)
            k = int(both.sum())
            if k < 16:
                continue
            yi_ = luminance(imgs[i][si])[both]
            yj_ = luminance(imgs[j][sj])[both]
            yield i, j, float(yi_.mean()), float(yj_.mean()), k


def estimate_gains(corners, imgs, masks, sigma_n: float = 0.1, sigma_g: float = 1.0
                   ) -> np.ndarray:
    """Per-image gains equalising overlaps (OpenCV GainCompensator's least squares, on
    linear means relative to the overall overlap mean): minimise
    sum N_ij ((g_i I_ij - g_j I_ji)^2 / sn^2 + (1 - g_i)^2 / sg^2). The weak prior only fixes
    the scale; gains are then normalised to a geometric mean of 1 (overall brightness kept).
    """
    n = len(imgs)
    ov = list(_overlaps(corners, imgs, masks))
    if not ov:
        return np.ones(n, np.float32)
    ref = float(np.mean([(mi + mj) / 2 for _, _, mi, mj, _ in ov])) or 1.0
    A = np.zeros((n, n))
    b = np.zeros(n)
    for i, j, mi, mj, k in ov:
        mi, mj = mi / ref, mj / ref
        for a, c, ma, mc in ((i, j, mi, mj), (j, i, mj, mi)):
            A[a, a] += k * (2 * ma * ma / sigma_n**2 + 1 / sigma_g**2)
            A[a, c] -= k * 2 * ma * mc / sigma_n**2
            b[a] += k / sigma_g**2
    for a in range(n):
        if A[a, a] == 0:
            A[a, a], b[a] = 1.0, 1.0
    g = np.clip(np.linalg.solve(A, b), 1e-3, None)
    return (g / np.exp(np.mean(np.log(g)))).astype(np.float32)


SPLIT_MIN = 1.03  # sky and ground gains closer than this are one exposure
SPLIT_MAX = 2.0  # more is a wrong sky mask rather than changed light
SKYLINE_COST = 90.0  # of 255: how unlike each other neighbours are made along the skyline


def warp_skies(skies: Sequence[np.ndarray], frames, model: PanoModel, projection: str,
               scale: float) -> list[np.ndarray]:
    """Sky masks (0..1, any size) of the frames, warped like the frames."""
    rgb = []
    for m, f in zip(skies, frames, strict=True):
        h, w = f.shape[:2]
        m = np.asarray(m, np.float32)
        m = m if m.shape == (h, w) else cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb.append(np.repeat(m[..., None], 3, axis=2))
    _, warped, _ = _warp_all(rgb, model, projection, scale)
    return [np.clip(w[..., 0], 0, 1) for w in warped]


def split_gains(corners, imgs, masks, skies: Sequence[np.ndarray]
                ) -> tuple[np.ndarray, np.ndarray] | None:
    """(ground gains, sky gains) equalising ground and sky each on its own, or None when one
    gain per frame does: light on the land and in the sky change apart between the frames."""
    both = []
    for part in (lambda s: s < 0.1, lambda s: s > 0.9):
        ms = [np.where(part(s), m, 0).astype(np.uint8) for m, s in zip(masks, skies, strict=True)]
        seen = {i for a, b, _, _, k in _overlaps(corners, imgs, ms) if k >= 200 for i in (a, b)}
        if len(seen) < len(imgs):  # a frame's sky or ground meets no other frame's
            return None
        both.append(estimate_gains(corners, imgs, ms))
    ground, sky = both
    apart = float(np.max(np.maximum(ground / sky, sky / ground)))
    return (ground, sky) if SPLIT_MIN < apart <= SPLIT_MAX else None


def gain_map(ground: float, sky: float, sky_mask: np.ndarray) -> np.ndarray:
    """H x W x 1 gain of one frame; ground and sky meet along the (soft) skyline."""
    return (ground + (sky - ground) * sky_mask)[..., None].astype(np.float32)


def frame_gains(frames, model, projection, scale, corners, imgs, masks, skies):
    """(gains, ground gains or None, what to multiply each warped frame with)."""
    if skies is not None:
        warped = warp_skies(skies, frames, model, projection, scale)
        split = split_gains(corners, imgs, masks, warped)
        if split is not None:
            ground, sky = split
            return sky, ground, [gain_map(g, s, m) for g, s, m in
                                 zip(ground, sky, warped, strict=True)]
    gains = estimate_gains(corners, imgs, masks)
    return gains, None, list(gains)


def _skyline_band(sky: np.ndarray) -> np.ndarray:
    on = (sky > 0.5).astype(np.uint8)
    k = max(3, round(0.03 * max(sky.shape))) | 1
    kernel = np.ones((k, k), np.uint8)
    return (cv2.dilate(on, kernel) - cv2.erode(on, kernel)).astype(np.float32)


def _seam_masks(frames, model, projection, masks_full, corners_full, seam_megapix=0.1,
                skies: Sequence[np.ndarray] | None = None):
    h, w = frames[0].shape[:2]
    s = _work_scale(h, w, seam_megapix)
    corners, imgs, masks = _warp_all(frames, model, projection, s)
    finder = cv2.detail_GraphCutSeamFinder("COST_COLOR")
    um = [cv2.UMat(m) for m in masks]
    imgs_f = [np.clip(im, 0, 1).astype(np.float32) * 255 for im in imgs]
    if skies is not None:
        # a cut may cross the skyline but not run along it: frames look unlike each other there
        warped = warp_skies(skies, frames, model, projection, s)
        imgs_f = [im + _skyline_band(sk)[..., None] * SKYLINE_COST * (i % 3)
                  for i, (im, sk) in enumerate(zip(imgs_f, warped, strict=True))]
    um = finder.find(imgs_f, corners, um)
    from lumora.ai.checks import observe_seams

    cuts = [m.get() if isinstance(m, cv2.UMat) else m for m in um]
    observe_seams(imgs, corners, masks, cuts)
    out = []
    for m, full in zip(cuts, masks_full, strict=True):
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        m = cv2.resize(m, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_LINEAR_EXACT)
        out.append(cv2.bitwise_and(m, full))
    return out


def _fill_holes(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Push-pull fill of invalid pixels with smooth nearby colour, so the pyramid blend does
    not pull black from outside an image into the panorama."""
    levels = [(img * valid[..., None], valid.astype(np.float32))]
    while min(levels[-1][1].shape) > 2:
        im, wt = levels[-1]
        levels.append((cv2.pyrDown(im), cv2.pyrDown(wt)))
    im, wt = levels[-1]
    filled = im / np.maximum(wt, 1e-6)[..., None]
    for im, wt in reversed(levels[:-1]):
        up = cv2.resize(filled, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
        own = im / np.maximum(wt, 1e-6)[..., None]
        a = np.clip(wt * 4, 0, 1)[..., None]
        filled = own * a + up * (1 - a)
    return np.where(valid[..., None] > 0, img, filled).astype(np.float32)


def _canvas(corners, imgs):
    x0 = min(c[0] for c in corners)
    y0 = min(c[1] for c in corners)
    x1 = max(c[0] + im.shape[1] for c, im in zip(corners, imgs, strict=True))
    y1 = max(c[1] + im.shape[0] for c, im in zip(corners, imgs, strict=True))
    return x0, y0, x1 - x0, y1 - y0


def render_panorama(frames: Sequence[np.ndarray], model: PanoModel,
                    projection: str = "spherical", blend: str = "multiband",
                    exposure: bool = True, seams: bool = True, scale: float = 1.0, *,
                    device: str | None = None, skies: Sequence[np.ndarray] | None = None
                    ) -> dict[str, np.ndarray]:
    """Stitch the kept frames (pass all frames; model.kept selects). Returns {'panorama'
    (float32, zero outside), 'mask' (float 0..1 coverage), 'gains'}.

    skies: a sky mask (0..1) per frame. Then seams do not run along the skyline, and when the
    light on the land and in the sky changed apart, each gets its own gain per frame
    ('ground_gains'; 'gains' are the sky's)."""
    from lumora.accel.photo import photo_device

    backend = photo_device(device)
    if backend != "cpu" and blend == "multiband":
        import torch

        from lumora.accel.panorama import stitch

        try:
            return stitch(frames, model, projection, exposure, seams, scale, backend, skies)
        except torch.OutOfMemoryError:
            pass  # Rebuild on the host without retaining partially blended pyramids.

    fs = [frames[i] for i in model.kept]
    sk = [skies[i] for i in model.kept] if skies is not None else None
    corners, imgs, masks = _warp_all(fs, model, projection, scale)
    gains, ground = np.ones(len(imgs), np.float32), None
    if exposure and len(imgs) > 1:
        gains, ground, maps = frame_gains(fs, model, projection, scale, corners, imgs, masks, sk)
        imgs = [im * g for im, g in zip(imgs, maps, strict=True)]
    blend_masks = _seam_masks(fs, model, projection, masks, corners, skies=sk) if seams and \
        len(imgs) > 1 else masks
    X, Y, W, H = _canvas(corners, imgs)
    cover = np.zeros((H, W), np.float32)
    for (cx, cy), m in zip(corners, masks, strict=True):
        sl = (slice(cy - Y, cy - Y + m.shape[0]), slice(cx - X, cx - X + m.shape[1]))
        cover[sl] = np.maximum(cover[sl], (m > 0).astype(np.float32))

    def place(arr, corner, fill=0.0):
        out = np.full((H, W) + arr.shape[2:], fill, np.float32)
        cx, cy = corner
        out[cy - Y:cy - Y + arr.shape[0], cx - X:cx - X + arr.shape[1]] = arr
        return out

    if blend == "multiband":
        from lumora.multi.focus import _gauss_pyr, _lap_pyr

        bw = max(1.0, np.sqrt(W * H) * 0.05)
        levels = int(np.clip(np.ceil(np.log2(bw)) - 1, 1, 10))
        num = den = None
        for im, bm, m, c in zip(imgs, blend_masks, masks, corners, strict=True):
            # continue each image's colour past its edge, so the coarse pyramid levels do
            # not pull black from outside it into the panorama
            full = _fill_holes(place(im, c), place((m > 0).astype(np.float32), c))
            wt = place((bm > 0).astype(np.float32), c)
            lp = _lap_pyr(full, levels)
            gp = _gauss_pyr(wt, levels)
            terms = [lv * g[..., None] for lv, g in zip(lp, gp, strict=True)]
            num = terms if num is None else [a + t for a, t in zip(num, terms, strict=True)]
            den = gp if den is None else [a + g for a, g in zip(den, gp, strict=True)]
        assert num is not None and den is not None
        acc = [nv / np.maximum(dv, 1e-6)[..., None] for nv, dv in zip(num, den, strict=True)]
        out = acc[-1]
        for lv in reversed(acc[:-1]):
            out = cv2.pyrUp(out, dstsize=(lv.shape[1], lv.shape[0])) + lv
    elif blend == "feather":
        sharp = max(1.0, np.sqrt(W * H) * 0.01)
        num = np.zeros((H, W, 3), np.float32)
        den = np.zeros((H, W), np.float32)
        for im, bm, m, c in zip(imgs, blend_masks, masks, corners, strict=True):
            wt = cv2.GaussianBlur((bm > 0).astype(np.float32), (0, 0), sharp) * (m > 0)
            num += place(im * wt[..., None], c)
            den += place(wt, c)
        out = num / np.maximum(den, 1e-6)[..., None]
    else:
        raise ValueError(f"unknown blend {blend!r}")
    out = np.clip(out, 0, None) * cover[..., None]
    return {"panorama": out.astype(np.float32), "mask": cover, "gains": gains,
            "ground_gains": ground}


def largest_valid_rect(mask: np.ndarray, max_side: int = 400) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the largest axis-aligned rectangle fully inside `mask` (> 0.5),
    measured on a copy at most `max_side` px and scaled back (rounded inwards)."""
    h, w = mask.shape
    s = min(1.0, max_side / max(h, w))
    sm = cv2.resize((mask > 0.5).astype(np.uint8), (max(1, int(w * s)), max(1, int(h * s))),
                    interpolation=cv2.INTER_NEAREST) if s < 1 else (mask > 0.5).astype(np.uint8)
    sm = cv2.erode(sm, np.ones((3, 3), np.uint8)) if s < 1 else sm
    hh, ww = sm.shape
    heights = np.zeros(ww, np.int32)
    best = (0, 0, 0, 0, 0)
    for y in range(hh):
        heights = np.where(sm[y] > 0, heights + 1, 0)
        stack: list[int] = []
        for x in range(ww + 1):
            cur = heights[x] if x < ww else 0
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                height = heights[top]
                left = stack[-1] + 1 if stack else 0
                area = height * (x - left)
                if area > best[0]:
                    best = (area, left, y - height + 1, x, y + 1)
            stack.append(x)
    _, x0, y0, x1, y1 = best
    import math

    return (math.ceil(x0 / s), math.ceil(y0 / s), int(x1 / s), int(y1 / s))


def stitch(frames: list[np.ndarray]) -> np.ndarray:
    """Convenience: estimate, render spherical with defaults, crop to the valid rectangle."""
    model = estimate_cameras(frames)
    res = render_panorama(frames, model)
    x0, y0, x1, y1 = largest_valid_rect(res["mask"])
    return res["panorama"][y0:y1, x0:x1]
