"""Saturation guard for submitted plans (issue #63).

After a plan is applied, the new state is rendered small and its colour clipping measured
(`lumora.single.gamut.color_metrics`). When the plan raised saturation and that pushes more
pixels to clipped colours or the gamut edge than the limits allow, on top of what the photo
had without it (a blue lake or a sun may sit there from the start),
the saturation fields the plan raised are scaled back towards their previous values until
the result is within the limits. The answer then reports `clamped` with the fields and the
reason, so the model can revise. Fields the photographer locked are never touched.

Clipping that the saturation change does not cause is not saturation's fault (issue #182):
exposure, whites or a curve can push a channel of skin to full scale. The guard compares
with the plan applied *without* its saturation change, scales saturation back only for the
clipping saturation adds on top, and `luminance_clipping` reports highlight clipping on its
own, naming the tone fields the plan changed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from lumora.ai.plan import flatten, is_locked
from lumora.core.params import EditParams
from lumora.single.gamut import color_metrics

CLIP_LIMIT_PCT = 0.1  # coloured pixels clipped, per channel
OVERSAT_LIMIT_PCT = 1.0  # pixels on the gamut edge
SHARE = 0.1  # of what is already there may be added
GUARD_SIDE = 256  # render size for the measurement
_STEPS = 6  # bisection steps on the scale-back factor


def _get(d: dict[str, Any], path: str) -> Any:
    for part in path.split("."):
        d = d[int(part)] if isinstance(d, list) else d[part]
    return d


def _set(d: dict[str, Any], path: str, value: Any) -> None:
    *head, last = path.split(".")
    for part in head:
        d = d[int(part)] if isinstance(d, list) else d[part]
    d[last] = value


def _local_paths(params: EditParams) -> dict[str, Any]:
    """flatten() keeps lists as leaves; spell local adjustments out as local.<i>.…"""
    d = params.model_dump(mode="json")
    out = {k: v for k, v in flatten(d).items() if not k.startswith("local")}
    for i, la in enumerate(d["local"]):
        out.update({f"local.{i}.{k}": v for k, v in flatten(la).items()})
    return out


def raised_saturation(before: EditParams, after: EditParams,
                      locks: list[str] | set[str] = ()) -> list[str]:
    """Saturation fields that `after` raises over `before` (new local adjustments count
    from 0), minus locked ones."""
    a, b = _local_paths(before), _local_paths(after)
    out = []
    for k, v in b.items():
        leaf = k.rsplit(".", 1)[-1]
        if leaf not in ("saturation", "vibrance") or k.startswith("stars."):
            continue
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        prev = a.get(k, 0.0)
        if v > prev + 1e-9 and not is_locked(k, locks):
            out.append(k)
    return sorted(out)


def over_limit(m: dict[str, Any], ref: dict[str, Any] | None = None) -> bool:
    """Past the limits, counted from what `ref` already has. A photo that is mostly at the
    edge may add a little more: a tenth of its own share."""
    clip, edge = (max(ref["clip_pct"]), ref["oversat_pct"]) if ref else (0.0, 0.0)
    return (max(m["clip_pct"]) > clip + max(CLIP_LIMIT_PCT, SHARE * clip)
            or m["oversat_pct"] > edge + max(OVERSAT_LIMIT_PCT, SHARE * edge))


def guard_saturation(before: EditParams, after: EditParams,
                     display: Callable[[EditParams], np.ndarray],
                     locks: list[str] | set[str] = ()
                     ) -> tuple[EditParams, dict[str, Any] | None]:
    """(params, report). report is None when nothing was clamped, else
    {"fields": {path: [proposed, kept]}, "reason": str, "metrics": {...}}.

    display(params) renders a small sRGB display image (values 0..1)."""
    fields = raised_saturation(before, after, locks)
    if not fields:
        return after, None
    m_after = color_metrics(display(after))
    if not over_limit(m_after):
        return after, None
    m_before = color_metrics(display(before))
    if not over_limit(m_after, m_before):
        return after, None
    a = _local_paths(before)
    base = after.model_dump(mode="json")

    def at(f: float) -> EditParams:
        d = after.model_dump(mode="json")
        for k in fields:
            prev = a.get(k, 0.0)
            _set(d, k, prev + (_get(base, k) - prev) * f)
        return EditParams.model_validate(d)

    # what the plan clips without its saturation change is not saturation's to fix
    m_zero = color_metrics(display(at(0.0)))
    m_before = {"clip_pct": [max(x, y) for x, y in zip(m_before["clip_pct"],
                                                       m_zero["clip_pct"], strict=True)],
                "oversat_pct": max(m_before["oversat_pct"], m_zero["oversat_pct"])}
    if not over_limit(m_after, m_before):
        return after, None

    lo, hi = 0.0, 1.0
    for _ in range(_STEPS):
        mid = (lo + hi) / 2
        m = color_metrics(display(at(mid)))
        if over_limit(m, m_before):
            hi = mid
        else:
            lo = mid
    out = at(lo)
    m_out = color_metrics(display(out))
    kept = out.model_dump(mode="json")
    report = {
        "kind": "chroma",
        "fields": {k: [round(_get(base, k), 3), round(_get(kept, k), 3)] for k in fields},
        "reason": (f"colour clipping {max(m_after['clip_pct']):.2f} % (was "
                   f"{max(m_before['clip_pct']):.2f} %), gamut edge "
                   f"{m_after['oversat_pct']:.2f} % (was {m_before['oversat_pct']:.2f} %; "
                   f"limit +{CLIP_LIMIT_PCT:g} and +{OVERSAT_LIMIT_PCT:g}): raised saturation "
                   f"scaled back to {lo:.0%} of the change"),
        "metrics": {"proposed": m_after, "kept": m_out, "before": m_before}}
    return out, report


# ---- luminance clipping (#182) ----------------------------------------------------------

LUM_CLIP_LIMIT_PCT = 0.5  # pixels with a channel at full scale
TONE_FIELDS = ("tone.exposure_ev", "tone.whites", "tone.highlights", "tone.contrast",
               "presence.clarity")


def _lum_clip_pct(display: np.ndarray) -> float:
    d = np.asarray(display, np.float32)
    return round(100.0 * float(np.mean(d.max(axis=-1) >= 0.999)), 3)


def tone_changes(before: EditParams, after: EditParams) -> list[str]:
    """Tone fields (and curves, local exposure) that `after` raises or changes."""
    a, b = _local_paths(before), _local_paths(after)
    out = [k for k in TONE_FIELDS if b.get(k, 0) != a.get(k, 0)]
    if before.curve != after.curve:
        out.append("curve")
    out += sorted(k for k in b if k.startswith("local.") and (
        k.endswith(".tone.exposure_ev") or k.endswith(".tone.whites"))
        and b[k] != a.get(k, 0))
    return out


def luminance_clipping(before: EditParams, after: EditParams,
                       display: Callable[[EditParams], np.ndarray]) -> dict[str, Any] | None:
    """A report when the plan clips highlights (any channel at full scale) on more than the
    limit beyond what `before` already clipped, naming the tone fields it changed; None
    otherwise. Nothing is changed: which field to pull back is the model's call."""
    fields = tone_changes(before, after)
    if not fields:
        return None
    pct = _lum_clip_pct(display(after))
    if pct <= LUM_CLIP_LIMIT_PCT:
        return None
    was = _lum_clip_pct(display(before))
    if pct - was <= LUM_CLIP_LIMIT_PCT:  # clipping the photo already had is its own
        return None
    vals = _local_paths(after)
    return {"kind": "luminance",
            "fields": {k: [vals.get(k), vals.get(k)] if k != "curve" else ["changed"] * 2
                       for k in fields},
            "clipped_pct": pct, "before_pct": was,
            "reason": (f"highlights clip on {pct:.2f} % of the image, {pct - was:.2f} % more "
                       f"than the {was:.2f} % it had (limit {LUM_CLIP_LIMIT_PCT:g} % more), "
                       "from " + ", ".join(fields) + "; lower "
                       "exposure or whites, or pull highlights, rather than saturation")}
