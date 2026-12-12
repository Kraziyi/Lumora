"""Technical quality scores. Cheap, deterministic, no ML.

Aesthetic / learned scores are added in phase 1 (see docs/roadmap.md); avoid pyiqa models
in shipped builds (PolyForm Noncommercial).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from lumora.core.image import Frame


@dataclass
class TechScore:
    sharpness: float  # variance of Laplacian on luminance, higher = sharper
    clipped_highlights: float  # fraction of pixels >= 0.99
    crushed_shadows: float  # fraction of pixels <= 0.002
    mean_luminance: float

    def overall(self) -> float:
        """0..1 heuristic used for ranking within a group."""
        sharp = 1.0 - np.exp(-self.sharpness / 50.0)
        penalty = 2.0 * self.clipped_highlights + self.crushed_shadows
        return float(np.clip(sharp - penalty, 0.0, 1.0))


def tech_score(frame: Frame, max_side: int = 1024) -> TechScore:
    y = frame.luminance()
    h, w = y.shape
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        y = cv2.resize(y, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    y8 = (np.clip(y, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    lap = cv2.Laplacian(y8, cv2.CV_64F)
    return TechScore(
        sharpness=float(lap.var()),
        clipped_highlights=float((y >= 0.99).mean()),
        crushed_shadows=float((y <= 0.002).mean()),
        mean_luminance=float(y.mean()),
    )


@dataclass
class StarScore:
    n_stars: int
    median_fwhm_px: float
    median_elongation: float  # 1.0 = round; > 1.3 means trailing or wind shake


def star_score(frame: Frame) -> StarScore:
    """Astro frame quality: star count, FWHM, roundness. Requires `lumora[astro]` (sep)."""
    import sep

    y = np.ascontiguousarray(frame.luminance().astype(np.float32))
    bkg = sep.Background(y)
    objs = sep.extract(y - bkg, 5.0, err=bkg.globalrms)
    if len(objs) == 0:
        return StarScore(0, float("nan"), float("nan"))
    a, b = objs["a"], np.maximum(objs["b"], 1e-3)
    fwhm = 2.0 * np.sqrt(np.log(2) * (a * a + b * b))
    return StarScore(len(objs), float(np.median(fwhm)), float(np.median(a / b)))
