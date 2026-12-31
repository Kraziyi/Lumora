"""The emission-nebula decision: whether to bring out H-alpha, and how strongly (issue #84).

Optional and off unless asked for. The model sees the photo stretched and the denoised red
excess over the continuum (where the guide allows it), plus the red-excess SNR inside the
guide and which guide is in use. It chooses a strength (0 = off .. 8); past 6.5 the
smoothing needed turns nebulae into airbrushed blobs, and the result warns about that.
Rule fallback: off without a guide or with weak signal (SNR < 3), else a conservative 4.
The model never gets file paths or survey data, only the strength.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, register_task

RULE_STRENGTH = 4.0
RULE_MIN_SNR = 3.0


class EmissionRequest(BaseModel):
    width: int
    height: int
    guide: str = Field("none", description="none, file or survey")
    guide_pct: float = Field(0.0, description="Share of the frame the guide allows, %")
    snr: float = Field(..., description="Red-excess SNR inside the guide, at strength 4")
    continuum: list[float] = Field(..., description="Fitted R = a G + b B + c")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class EmissionPlan(BaseModel):
    strength: float = Field(0.0, ge=0.0, le=8.0,
                            description="Gain on the red excess; 0 = off, 4-5.5 typical")
    reason: str = ""


SYSTEM = """You decide whether and how strongly to bring out faint H-alpha emission nebulae in
a night-sky photo. Only the photo's own red signal is boosted, where the guide allows it.
Image 0 is the photo, auto-stretched. Image 1 is the denoised red excess over the
continuum (red = more H-alpha than the star colours explain), inside the guide.
Measurements: snr (red-excess signal to noise inside the guide), guide (none: everywhere in
the sky; file or survey: where a map says H-alpha exists), guide_pct.
Choose strength: 0 to leave it off (no visible nebula structure in image 1, the red follows
light pollution, a lit cloud or the horizon, or the photographer did not ask for it);
4-5.5 for clear structure; up to 6.5 only for strong signal. Above 6.5 the nebulae lose
inner structure (airbrushed). Keep strength below snr.
Answer with one JSON object only: {"strength": float, "reason": str}"""


class EmissionTask(AITask[EmissionRequest, EmissionPlan]):
    name = "emission_nebulae"
    output = EmissionPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: EmissionRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def fallback(self, req: EmissionRequest) -> EmissionPlan:
        if req.guide == "none":
            return EmissionPlan(strength=0.0, reason="rule: off without a guide")
        if req.snr < RULE_MIN_SNR:
            return EmissionPlan(strength=0.0, reason=f"rule: red-excess SNR {req.snr:.1f} "
                                                     f"< {RULE_MIN_SNR:g}, off")
        return EmissionPlan(strength=RULE_STRENGTH,
                            reason=f"rule: SNR {req.snr:.1f}, conservative {RULE_STRENGTH:g}")

    def dump(self, req: EmissionRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> EmissionRequest:
        return EmissionRequest.model_validate({**data, "thumbnails": images})


EMISSION_TASK = register_task(EmissionTask())


def build_emission_request(img: np.ndarray, guide: np.ndarray | None = None,
                           guide_source: str = "none", sky: np.ndarray | None = None,
                           exclude_low: float = 0.0, prompt: str | None = None,
                           max_side: int = 1024) -> EmissionRequest:
    import cv2

    from lumora.core.frames import downscale, stretch, thumbnail_jpeg
    from lumora.single.emission import measure

    h, w = img.shape[:2]
    small = downscale(img, max_side)
    sh, sw = small.shape[:2]

    def fit(a):
        return None if a is None else cv2.resize(a.astype(np.float32), (sw, sh),
                                                 interpolation=cv2.INTER_AREA)

    m = measure(small, fit(guide), fit(sky), RULE_STRENGTH, exclude_low)
    ex = np.clip(m["excess"] * m["weight"], 0, None)
    hi = float(np.percentile(ex, 99.5)) or 1.0
    ex_view = np.clip(ex / hi, 0, 1)[..., None] * np.array([1.0, 0.15, 0.15], np.float32)
    return EmissionRequest(
        width=w, height=h, guide=guide_source if guide is not None else "none",
        guide_pct=m["guide_pct"] if guide is not None else 0.0, snr=m["snr"],
        continuum=[round(v, 4) for v in m["fit"]], prompt=prompt,
        thumbnails=[thumbnail_jpeg(stretch(small), 768), thumbnail_jpeg(ex_view ** 0.5, 768)])
