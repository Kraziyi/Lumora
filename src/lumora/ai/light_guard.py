"""Light guard for submitted plans (issue #154): portrait dodge & burn must follow the light
the photo already has.

A dodge (ev > 0) limited to the shadow side of the face would flatten the lighting or
invent a light that is not there; when the face has a clear key side (lighting ratio of at
least `MIN_RATIO_EV`), such items are dropped and reported, unless the photographer locked
them. Burns, both-sided items and evenly lit faces pass.
"""

from __future__ import annotations

from typing import Any

from lumora.ai.plan import is_locked
from lumora.core.params import EditParams

MIN_RATIO_EV = 0.5


def guard_dodge_burn(params: EditParams, metrics: dict[str, Any] | None,
                     locks: list[str]) -> tuple[EditParams, dict[str, Any] | None]:
    if not metrics or not params.retouch.dodge_burn:
        return params, None
    key = metrics.get("key_side")
    if key not in ("left", "right") or metrics.get("lighting_ratio_ev", 0) < MIN_RATIO_EV:
        return params, None
    shadow = "right" if key == "left" else "left"
    if is_locked("retouch.dodge_burn", locks):
        return params, None
    kept, dropped = [], []
    for d in params.retouch.dodge_burn:
        (dropped if d.side == shadow and d.ev > 0 else kept).append(d)
    if not dropped:
        return params, None
    out = params.model_copy(deep=True)
    out.retouch.dodge_burn = kept
    return out, {"fields": ["retouch.dodge_burn"],
                 "reason": f"dodging the shadow side ({shadow}) of a face lit from the "
                           f"{key} would invent light; {len(dropped)} item(s) dropped"}
