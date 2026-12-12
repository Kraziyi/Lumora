"""Base look: scene-linear RAW -> pleasing starting point (like a camera profile's curve).

Without it an as-shot RAW render looks flat and 1-2 stops darker than what Lightroom or
the camera JPEG show. The `standard` look:

1. applies the file's baseline exposure (DNG BaselineExposure, default 0) plus a fixed
   lift so middle grey lands where photographers expect it;
2. adds a gentle toe (slight contrast around middle grey);
3. rolls highlights off with an exponential shoulder per channel, so values up to and
   beyond sensor clipping stay below 1.0 and keep gradation (per channel, like film, so
   very bright saturated colours desaturate instead of clipping).

The constants are a first guess, to be tuned against the owner's Lightroom exports with
`benchmarks/quality`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lumora.core.params import BaseParams

STANDARD_LIFT_EV = 1.0
TOE_CONTRAST = 0.08  # extra log-contrast around middle grey
SHOULDER_KNEE = 0.55  # linear value where highlight compression starts
_MID = 0.18


def resolve_profile(p: BaseParams, meta: dict[str, Any] | None) -> str:
    if p.profile != "auto":
        return p.profile
    return "standard" if meta and meta.get("raw") else "linear"


def _shoulder(x: np.ndarray, knee: float) -> np.ndarray:
    """Identity below `knee`, then an exponential approach to 1 with continuous slope."""
    span = 1.0 - knee
    over = np.maximum(x - knee, 0)
    return np.where(x <= knee, x, knee + span * (1.0 - np.exp(-over / span)))


def apply_base(img: np.ndarray, p: BaseParams, meta: dict[str, Any] | None = None) -> np.ndarray:
    if resolve_profile(p, meta) == "linear":
        return img
    baseline = p.baseline_exposure_ev
    if baseline is None:
        baseline = float((meta or {}).get("baseline_exposure_ev", 0.0))
    out = np.maximum(img, 0) * np.float32(2.0 ** (baseline + STANDARD_LIFT_EV))
    if TOE_CONTRAST:
        # contrast in log space around middle grey, applied as a luminance ratio
        from lumora.core.color import luminance

        y = np.maximum(luminance(out), 1e-6)
        gain = np.power(y / _MID, TOE_CONTRAST).astype(np.float32)
        out = out * gain[..., None]
    return _shoulder(out, SHOULDER_KNEE).astype(np.float32, copy=False)
