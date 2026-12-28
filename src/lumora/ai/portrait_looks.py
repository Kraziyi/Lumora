"""Editorial portrait tonal recipes (issue #155): data, not code.

Each recipe is a partial set of adjustments (as an EditPlan's "adjustments") plus target
ranges for the portrait measurements (`lumora.single.portrait_tone`). The AI picks or
blends one from the photographer's request and checks the result against the targets; the
recipes are starting points, never renderer defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lumora.core.params import EditParams


@dataclass(frozen=True)
class Recipe:
    description: str
    adjustments: dict[str, Any]
    targets: dict[str, tuple[float, float]] = field(default_factory=dict)

    def params(self, base: EditParams | None = None) -> EditParams:
        d = (base or EditParams()).model_dump()
        for section, values in self.adjustments.items():
            d[section] = {**d[section], **values} if isinstance(values, dict) else values
        return EditParams.model_validate(d)


RECIPES: dict[str, Recipe] = {
    "high_key_beauty": Recipe(
        "bright, airy, low contrast; soft fill, smooth highlight shoulder on skin",
        {"tone": {"exposure_ev": 0.4, "contrast": -0.2, "shadows": 0.4, "blacks": 0.15},
         "retouch": {"skin_highlight_rolloff": 0.5, "shine_reduction": 0.6,
                     "micro_dodge_burn": 0.4}},
        {"skin_zone.p50": (6.0, 7.6), "skin_clipped_pct": (0.0, 0.5)}),
    "low_key_dramatic": Recipe(
        "dark, sculpted; keep the lighting ratio, darker surroundings",
        {"tone": {"exposure_ev": -0.3, "contrast": 0.3, "shadows": -0.3, "blacks": -0.2},
         "effects": {"vignette": -0.4}},
        {"skin_zone.p50": (4.5, 6.6), "lighting_ratio_ev": (0.6, 3.0),
         "separation_ev": (0.3, 6.0)}),
    "matte_editorial": Recipe(
        "magazine matte: lifted blacks, rolled highlights, muted colour",
        {"curve": {"master": [(0.0, 0.07), (0.25, 0.26), (0.75, 0.74), (1.0, 0.95)]},
         "color": {"saturation": -0.15},
         "grading": {"shadows": {"hue_deg": 200.0, "saturation": 0.1}},
         "retouch": {"skin_highlight_rolloff": 0.4}},
        {"skin_zone.p50": (5.0, 7.3), "skin_clipped_pct": (0.0, 0.5)}),
    "clean_commercial": Recipe(
        "clean and true: even skin, no shine, natural colour",
        {"color": {"vibrance": 0.1},
         "retouch": {"shine_reduction": 0.7, "micro_dodge_burn": 0.4,
                     "skin_color_evening": 0.4, "skin_highlight_rolloff": 0.3}},
        {"skin_zone.p50": (5.5, 7.3), "skin_clipped_pct": (0.0, 0.3)}),
    "bw_editorial": Recipe(
        "black-and-white with luminous skin (red/orange lifted) and firm contrast",
        {"mono": {"enabled": True, "red": 0.2, "orange": 0.3, "blue": -0.2},
         "tone": {"contrast": 0.2},
         "retouch": {"skin_highlight_rolloff": 0.3}},
        {"skin_zone.p50": (5.0, 7.3)}),
    # Cleanup levels: retouching only, laid over any look above, so two versions of one
    # edit differ only in how far the face is cleaned (yi 2026-12-22: compare both).
    # Round 4: folds at 0.4 did not show; evening and micro D&B at 0.6 left soft-lit cheeks
    # flat and grey. Round 6: under_eye 0.7 left a pale area beside the nose; 0.5 did not.
    "cleanup_natural": Recipe(
        "natural cleanup: acne and marks healed, freckles and folds only faded, pores kept",
        {"retouch": {"blemish_removal": 0.5, "freckles": 0.3, "smile_lines": 0.6,
                     "micro_dodge_burn": 0.3, "skin_color_evening": 0.3,
                     "under_eye": 0.4, "skin_refine": 0.0}}),
    "cleanup_commercial": Recipe(
        "commercial beauty cleanup: fainter marks too, freckles and folds clearly lighter, "
        "evener skin; texture still kept, nothing reshaped",
        {"retouch": {"blemish_removal": 0.8, "freckles": 0.85, "smile_lines": 0.9,
                     "micro_dodge_burn": 0.45, "skin_color_evening": 0.45,
                     "under_eye": 0.5, "skin_refine": 0.35}}),
    "cleanup_refined": Recipe(
        "high-end beauty retouch: commercial spot cleanup plus refined skin where it is "
        "rough (bumps, a rough lit cheek or temple), even skin left as it is; the nose, the "
        "lower lids and round the mouth only lightly, so features stay distinct and the "
        "face keeps its modelling; nothing reshaped",
        # Round 4 (Mac): micro D&B pulls the shaded and the lit side together and colour
        # evening warmed the lifted shade (9390, 9362), so both stay low here; the brow's
        # fine tail hairs need a lighter touch than the temple beside them. Round 5: 9362
        # was finished only at micro 0.1 / colour 0.15; the face now reaches over the lit
        # temples, where full strength smooths sunlit skin flat ("rest" lower).
        {"retouch": {"blemish_removal": 0.9, "freckles": 0.85, "smile_lines": 0.5,
                     "micro_dodge_burn": 0.15, "skin_color_evening": 0.2,
                     "under_eye": 0.4, "skin_refine": 0.85,
                     "skin_refine_regions": {"nose": 0.3, "under_eyes": 0.25,
                                             "smile_lines": 0.35, "jaw": 0.6,
                                             "brow_tail": 0.6, "rest": 0.7}}}),
}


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
    for key, (lo, hi) in RECIPES[name].targets.items():
        v = _value(metrics, key)
        if v is None:
            out.append(f"{key}: not measured")
        elif not lo <= v <= hi:
            out.append(f"{key} = {v:g}, target {lo:g}..{hi:g}")
    return out


def describe() -> list[dict[str, Any]]:
    return [{"name": k, "description": r.description, "adjustments": r.adjustments,
             "targets": {t: list(v) for t, v in r.targets.items()}}
            for k, r in RECIPES.items()]
