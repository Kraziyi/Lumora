"""Rule-based default grading: used when no model is configured or every model failed.

Deterministic and offline. It does not understand the scene; it only applies per-image
statistics (auto exposure / highlights / shadows) and a mild white-balance nudge, and
handles simple prompt keywords so prompt mode still does something sensible.
"""

from __future__ import annotations

import numpy as np

from lumora.ai.plan import EditPlan, SceneAnalysis
from lumora.ai.providers.base import GradingProvider
from lumora.ai.request import GradingRequest

# keyword -> (section, field, delta) applied relative to the current value
KEYWORDS: dict[str, list[tuple[str, str, float]]] = {
    "warmer": [("color", "temperature_shift", 0.15)],
    "cooler": [("color", "temperature_shift", -0.15)],
    "brighter": [("tone", "exposure_ev", 0.3)],
    "darker": [("tone", "exposure_ev", -0.3)],
    "more contrast": [("tone", "contrast", 0.15)],
    "less contrast": [("tone", "contrast", -0.15)],
    "more saturated": [("color", "vibrance", 0.15)],
    "less saturated": [("color", "vibrance", -0.15)],
    "clearer": [("presence", "dehaze", 0.15), ("presence", "clarity", 0.1)],
    "softer": [("presence", "clarity", -0.15)],
    "暖": [("color", "temperature_shift", 0.15)],
    "冷": [("color", "temperature_shift", -0.15)],
    "亮": [("tone", "exposure_ev", 0.3)],
    "暗": [("tone", "exposure_ev", -0.3)],
    "对比": [("tone", "contrast", 0.15)],
    "饱和": [("color", "vibrance", 0.15)],
    "通透": [("presence", "dehaze", 0.15), ("presence", "clarity", 0.1)],
}


class RuleBasedProvider(GradingProvider):
    name = "rule"
    remote = False

    def propose(self, request: GradingRequest) -> EditPlan:
        if request.mode == "prompt":
            return self._prompt(request)
        if request.mode == "refine":
            return EditPlan(intent="keep", rationale="rule provider does not refine",
                            confidence=0.2)
        return self._auto(request)

    def _auto(self, request: GradingRequest) -> EditPlan:
        y_med = request.stats["luma_percentiles"]["p50"]
        _, a, b = request.stats["mean_lab"]
        genre = "night" if y_med < 0.12 else "other"
        adjustments: dict = {}
        # Gentle cast correction on the preview mean; never on night scenes, where a
        # colour mean says more about light pollution than about the illuminant.
        if genre != "night":
            temp = float(np.clip(-b / 60.0, -0.25, 0.25))
            tint = float(np.clip(-a / 60.0, -0.25, 0.25))
            cur = request.current.color
            adjustments["color"] = {"temperature_shift": round(cur.temperature_shift + temp, 3),
                                    "tint_shift": round(cur.tint_shift + tint, 3)}
        # The start keeps the photographer's exposure; lift it only when the brightest parts
        # say that the photo is underexposed rather than dark on purpose.
        top = request.stats["luma_percentiles"]["p99"]
        if genre != "night" and y_med < 0.3 and top < 0.7 \
                and not request.current.tone.exposure_ev:
            adjustments["tone"] = {"exposure_ev": round(min(0.7, 2.2 * np.log2(0.8 / top)), 2)}
        # How dark or bright this photographer usually finishes, measured on their photos.
        light = next((h for h in request.habits if h["name"] == "light"), None)
        if light and "tone" not in adjustments and not request.current.tone.exposure_ev:
            adjustments["tone"] = {"exposure_ev": round(float(np.clip(light["value"], -0.7,
                                                                      0.7)), 2)}
        # A touch of vibrance and clarity, the usual landscape starting point.
        adjustments.setdefault("color", {})["vibrance"] = 0.1
        adjustments["presence"] = {"clarity": 0.1}
        # Portraits (#155): only heal obvious shine; no smoothing or sculpting by rule.
        portrait = request.stats.get("portrait") or {}
        if portrait.get("skin_clipped_pct", 0) > 0.5:
            adjustments["retouch"] = {"shine_reduction": 0.5}
        # Birds (#121): a slight lift of the eye, nothing to the background by rule.
        local = [{"target": "bird_eye", "adjustments": {"tone": {"exposure_ev": 0.25}}}] \
            if "bird_eye" in request.available_masks else []
        return EditPlan(
            scene=SceneAnalysis(genre=genre, description="rule-based: no scene understanding"),
            intent="neutral base grade from image statistics",
            adjustments=adjustments, local=local,
            rationale="exposure from the histogram when too dark, mild cast correction",
            confidence=0.3)

    def _prompt(self, request: GradingRequest) -> EditPlan:
        text = (request.prompt or "").lower()
        cur = request.current.model_dump()
        adjustments: dict = {}
        hits = []
        for key, changes in KEYWORDS.items():
            if key in text:
                hits.append(key)
                for section, field, delta in changes:
                    base = adjustments.get(section, {}).get(field, cur[section][field])
                    adjustments.setdefault(section, {})[field] = round(base + delta, 3)
        return EditPlan(
            intent=("rule-based: " + ", ".join(hits)) if hits else "no rule matched the request",
            adjustments=adjustments,
            rationale="keyword rules; configure a model provider for real understanding",
            confidence=0.2 if hits else 0.0)
