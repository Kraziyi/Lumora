"""Saturation guard for submitted plans (issue #63).

After a plan is applied, the new state is rendered small and its colour clipping measured
(`lumora.single.gamut.color_metrics`). When the plan raised saturation and the result
clips colours or sits on the gamut edge beyond the limits (and worse than before the plan),
the saturation fields the plan raised are scaled back towards their previous values until
the result is within the limits. The answer then reports `clamped` with the fields and the
reason, so the model can revise. Fields the photographer locked are never touched.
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


def over_limit(m: dict[str, Any]) -> bool:
    return max(m["clip_pct"]) > CLIP_LIMIT_PCT or m["oversat_pct"] > OVERSAT_LIMIT_PCT


def _worse(m: dict[str, Any], ref: dict[str, Any]) -> bool:
    return (max(m["clip_pct"]) > max(ref["clip_pct"]) + 1e-6
            or m["oversat_pct"] > ref["oversat_pct"] + 1e-6)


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
    if not _worse(m_after, m_before):
        return after, None
    a = _local_paths(before)
    base = after.model_dump(mode="json")

    def at(f: float) -> EditParams:
        d = after.model_dump(mode="json")
        for k in fields:
            prev = a.get(k, 0.0)
            _set(d, k, prev + (_get(base, k) - prev) * f)
        return EditParams.model_validate(d)

    lo, hi = 0.0, 1.0
    for _ in range(_STEPS):
        mid = (lo + hi) / 2
        m = color_metrics(display(at(mid)))
        if over_limit(m) and _worse(m, m_before):
            hi = mid
        else:
            lo = mid
    out = at(lo)
    m_out = color_metrics(display(out))
    kept = out.model_dump(mode="json")
    report = {
        "fields": {k: [round(_get(base, k), 3), round(_get(kept, k), 3)] for k in fields},
        "reason": (f"colour clipping {max(m_after['clip_pct']):.2f} % (limit "
                   f"{CLIP_LIMIT_PCT:g} %), gamut edge {m_after['oversat_pct']:.2f} % "
                   f"(limit {OVERSAT_LIMIT_PCT:g} %): raised saturation scaled back to "
                   f"{lo:.0%} of the change"),
        "metrics": {"proposed": m_after, "kept": m_out, "before": m_before}}
    return out, report
