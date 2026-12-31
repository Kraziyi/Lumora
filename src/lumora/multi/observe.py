"""What a merge learned about its frames while it had them: alignment, motion, seams.

A tool that wants these numbers opens `capture_merge`; merging code reports into it and does
nothing outside of one. Measured on small copies, never on the full image."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

ANALYSIS_SIDE = 512


def _small(img: np.ndarray, side: int = ANALYSIS_SIDE) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return np.asarray(img, np.float32)
    return cv2.resize(np.asarray(img, np.float32), (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def _r(v: float, nd: int = 3) -> float:
    return round(float(v), nd)


def alignment_residual(ref: np.ndarray, frames: list[np.ndarray]) -> float:
    """Largest remaining shift (px, at full size) of aligned frames against `ref`, by phase
    correlation on the luminance of small copies."""
    import cv2

    from lumora.core.color import luminance

    h, w = ref.shape[:2]
    scale = max(h, w) / max(_small(ref).shape[:2])
    a = luminance(_small(ref)).astype(np.float64)
    if np.ptp(a) < 1e-7:
        return 0.0
    worst = 0.0
    for f in frames:
        b = luminance(_small(f)).astype(np.float64)
        if np.ptp(b) < 1e-7:
            continue
        (dx, dy), response = cv2.phaseCorrelate(a, b)
        if response <= 0 or not np.isfinite(dx + dy):
            continue
        worst = max(worst, float(np.hypot(dx, dy)) * scale)
    return _r(worst, 2)


# Scope observers to a single executing tool. Camera previews and concurrent
# requests must not be measured or retain references to high-resolution frames.
_merge_report: ContextVar[dict | None] = ContextVar("merge_report", default=None)


@contextmanager
def capture_merge():
    report = {}
    token = _merge_report.set(report)
    try:
        yield report
    finally:
        _merge_report.reset(token)


def observe_stack(frames, ref, *, hdr=False, exposures=None):
    report = _merge_report.get()
    if report is None:
        return
    if ref is None:
        from lumora.multi.hdr import _resolve

        exposures, ref = _resolve(frames, exposures, None)
    small = [_small(f) for f in frames]
    ratio = max(frames[ref].shape[:2]) / max(small[ref].shape[:2])
    others = [f for i, f in enumerate(small) if i != ref]
    if others:
        report["alignment_residual_px"] = _r(alignment_residual(small[ref], others) * ratio, 2)
    if hdr:
        from lumora.multi.hdr import ghost_masks

        masks = ghost_masks(small, exposures, ref)
        report["ghost_area_pct"] = _r(100 * (np.maximum.reduce(masks) > .5).mean(), 1)


def seam_metrics(images, corners, masks, seams):
    """Mean absolute linear luminance disagreement along the selected graph cuts."""
    import cv2

    from lumora.core.color import luminance

    total = count = 0
    kernel = np.ones((3, 3), np.uint8)
    edges = [cv2.dilate(s, kernel) for s in seams]
    for i, (x, y) in enumerate(corners):
        for j, (u, v) in enumerate(corners[:i]):
            x0, y0 = max(x, u), max(y, v)
            x1 = min(x + masks[i].shape[1], u + masks[j].shape[1])
            y1 = min(y + masks[i].shape[0], v + masks[j].shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            a = np.s_[y0-y:y1-y, x0-x:x1-x]
            b = np.s_[y0-v:y1-v, x0-u:x1-u]
            band = (edges[i][a] & edges[j][b] & masks[i][a] & masks[j][b]) > 0
            if band.any():
                diff = luminance(images[i][a][band]) - luminance(images[j][b][band])
                total += float(np.abs(diff).sum(dtype=np.float64))
                count += int(band.sum())
    return {"seam_cost": _r(total / count, 4)} if count else {}


def observe_seams(images, corners, masks, seams):
    report = _merge_report.get()
    if report is not None:
        report.update(seam_metrics(images, corners, masks, seams))
