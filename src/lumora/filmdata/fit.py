"""From the grain readings of a version to the numbers the renderer draws grain from.

The renderer (`lumora.single.film`) makes noise in the density of three layers, each with the
power spectrum P exp(-(2 pi f r)^2), and turns it into light with the contrast scans have at
that brightness (`display_change`). This is the way back: a reading in a finished picture is
divided by that contrast, then P and r are fitted over the bands. In real scans the three
colours vary about equally at one overall brightness, also in a blue sky, so the brightness is
the mean of the three.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lumora.filmdata.schema import BAND_EDGES, Grain
from lumora.single.film import display_change

CENTRES = np.sqrt(np.array(BAND_EDGES[:-1]) * np.array(BAND_EDGES[1:]))
AREA = np.diff(np.square(BAND_EDGES))  # share of each band in the variance
CLOUD = (2.0, 25.0)  # um: smaller than any dye cloud, larger than any scan's blur


def grain_numbers(grain: Grain, route: str, um_per_px: float) -> dict[str, Any]:
    """{power (density^2 um^2), cloud (um), layers} for R, G, B, and `tone`: how much stronger
    or weaker than usual this version's grain is at each brightness it was read at."""
    power = np.full((len(grain.levels), len(CENTRES), 3), np.nan)
    corr = power.copy()
    at = [float(np.mean(lv.mean)) for lv in grain.levels]
    for i, lv in enumerate(grain.levels):
        k = 1 / display_change(at[i]) ** 2 if route == "positive" else 1.0
        for j, b in enumerate(lv.bands):
            if b is not None:
                power[i, j], corr[i, j] = np.array(b.power) * k * 1e6, b.corr
    seen = ~np.isnan(power[..., 0]).any(0)
    if not seen.any():
        raise ValueError("no band was read at every level")
    logs, corr = np.log(power[:, seen]), corr[:, seen]
    f2 = (2 * np.pi * CENTRES[seen] / 1000) ** 2
    share = (AREA[seen, None] * np.exp(np.median(logs, 0))).mean(1)  # of what is seen
    share /= share.sum()
    # one strength per level, the same for all bands and colours
    strength = np.einsum("lbc,b->l", logs, share) / 3
    logs = np.median(logs - (strength - np.median(strength))[:, None, None], axis=0)
    lo2, hi2 = CLOUD[0] ** 2, CLOUD[1] ** 2
    pixel2 = um_per_px**2 / 12  # the scan's own pixel blurs too, the renderer adds its own
    out_power, cloud = [], []
    for c in range(3):
        r2 = -np.polyfit(f2, logs[:, c], 1, w=np.sqrt(share))[0] if seen.sum() > 1 else 36.0
        r2 = float(np.clip(r2, lo2 + pixel2, hi2))
        total = (AREA[seen] * np.exp(logs[:, c])).sum()
        out_power.append(float(total / (AREA[seen] * np.exp(-f2 * r2)).sum()))
        cloud.append(float(np.sqrt(r2 - pixel2)))
    rg, gb, rb = np.einsum("lbc,b->c", corr, share) / len(corr)
    m = np.array([[1, rg, rb], [rg, 1, gb], [rb, gb, 1]])
    w, v = np.linalg.eigh(m)  # averages need not fit together; take the nearest that do
    m = v @ np.diag(np.maximum(w, 0.02)) @ v.T
    m /= np.sqrt(np.outer(np.diag(m), np.diag(m)))
    tone = []
    if route == "positive":
        amount = np.clip(np.exp((strength - np.median(strength)) / 2), 0.5, 2)
        tone = [(round(a, 3), round(float(s), 3)) for a, s in sorted(zip(at, amount, strict=True))]
    return {"power": tuple(float(f"{p:.3g}") for p in out_power),
            "cloud": tuple(round(c, 2) for c in cloud),
            "layers": tuple(round(float(x), 3) for x in (m[0, 1], m[1, 2], m[0, 2])),
            "tone": tuple(tone)}
