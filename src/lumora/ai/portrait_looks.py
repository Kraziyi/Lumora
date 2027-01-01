"""Editorial portrait tonal recipes (issue #155): the library `portrait_look`.

Each recipe is a partial set of adjustments (as an EditPlan's "adjustments") plus target
ranges for the portrait measurements (`lumora.single.portrait_tone`). The AI picks or
blends one from the photographer's request and checks the result against the targets; the
recipes are starting points, never renderer defaults.
"""

from __future__ import annotations

from typing import Any

from pydantic import field_validator

from lumora.core.library import Entry, Library
from lumora.core.params import EditParams


class Recipe(Entry):
    adjustments: dict[str, dict[str, Any]]
    targets: dict[str, tuple[float, float]] = {}

    @field_validator("adjustments")
    @classmethod
    def _known(cls, v: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        for section, values in v.items():
            field = EditParams.model_fields.get(section)
            known = getattr(field.annotation, "model_fields", {}) if field else {}
            for key in values:
                if key not in known:
                    raise ValueError(f"no edit parameter {section}.{key}")
        EditParams.model_validate(v)
        return v

    def params(self, base: EditParams | None = None) -> EditParams:
        d = (base or EditParams()).model_dump()
        for section, values in self.adjustments.items():
            d[section] = {**d[section], **values}
        return EditParams.model_validate(d)


RECIPES = Library("portrait_look", Recipe, "portrait look")


def _value(metrics: dict[str, Any], key: str) -> float | None:
    v: Any = metrics
    for part in key.split("."):
        if not isinstance(v, dict) or part not in v:
            return None
        v = v[part]
    return float(v)


def check_recipe(metrics: dict[str, Any] | None, name: str) -> list[str]:
    """Targets of recipe `name` that the measured portrait misses (empty = on target)."""
    if metrics is None:
        return ["no face measured"]
    out = []
    for key, (lo, hi) in RECIPES.find(name).targets.items():
        v = _value(metrics, key)
        if v is None:
            out.append(f"{key}: not measured")
        elif not lo <= v <= hi:
            out.append(f"{key} = {v:g}, target {lo:g}..{hi:g}")
    return out


def cleanup_levels() -> str:
    """The levels of face cleanup with their strengths, for the instructions of an AI that
    cannot call `portrait_looks`. The library files are the only place these numbers stand."""
    import json

    return "\n".join(f"- {k} ({r.about}): retouch "
                     f"{json.dumps(r.adjustments['retouch'], separators=(', ', ': '))}"
                     for k, r in RECIPES.items() if k.startswith("cleanup_"))


def describe() -> list[dict[str, Any]]:
    return [{"name": k, "description": r.about, "adjustments": r.adjustments,
             "targets": {t: list(v) for t, v in r.targets.items()}}
            for k, r in RECIPES.items()]
