"""The meteor composite decision: which reviewed meteors go into the final image, and how.

After `meteor_review` has labelled each streak, the model sees an overview (the base image,
auto-stretched, with every candidate outlined and numbered: green = reviewed as meteor,
red = other) and the verdicts. It picks the meteors to include (dropping, e.g., faint ones
that clutter the frame or ones crossing the foreground), the blend mode and one global
meteor brightness. Each meteor keeps the brightness it was captured with relative to the
others; per-meteor gains are the photographer's alone (`composite_meteors(overrides=)`) and a
plan cannot set them. The rule fallback includes every meteor reviewed with confidence >= 0.5,
lighten blend, brightness 1.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.multi.skymap import Lens
from lumora.multi.skywarp import RegistrationMeasure

MIN_CONFIDENCE = 0.5


class CompositeCandidate(BaseModel):
    id: str
    number: int = Field(..., description="Number drawn on the overview")
    frame: int
    label: str
    confidence: float
    length_px: float
    center: tuple[float, float] = Field(..., description="(x, y) in 0..1 of the image")


class CompositeRequest(BaseModel):
    candidates: list[CompositeCandidate]
    registration: RegistrationMeasure | None = Field(
        None, description="Star offsets in pixels between the base and meteor frames: "
                          "`rigid` for the rigid warp, `final` for the wide-angle one")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class CompositePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")  # no per-meteor gains from a model

    include: list[str] = Field([], description="Candidate ids to composite")
    blend: Literal["lighten", "screen", "add"] = Field(
        "lighten", description="lighten: classic, natural; screen: softer highlights; "
                               "add: strongest, may clip")
    brightness: float = Field(1.0, ge=0.3, le=2.0,
                              description="One scale for every meteor; their captured "
                                          "brightness ratios are kept")
    registration: Literal["rigid", "wide"] = Field(
        "rigid", description="How meteor frames are registered to the base: one rotation and "
                             "shift, or through the lens with a local correction field")
    reason: str = ""


SYSTEM = """You decide which meteors go into a meteor-shower composite.
The image is an overview of the base image (auto-stretched) with every detected streak
outlined and numbered: green = reviewed as a meteor, red = reviewed as something else.
For each candidate you get its id, number, frame, review label and confidence, length and
position. Decide:
- include: ids of meteors to composite. Usually every real meteor; drop doubtful ones,
  ones that cross the foreground, or very faint ones if they only add clutter. Include a
  non-meteor only if the photographer asks for it.
- blend: "lighten" (classic, natural), "screen" (softer), "add" (strongest).
- brightness: 0.3..2.0, 1 = as captured. One scale applied equally to every meteor, so
  faint meteors stay fainter than bright ones; you cannot set per-meteor brightness.
- registration: "wide" when the measured rigid offsets reach 1 px in the corners and the
  final ones are smaller (wide and fisheye lenses: meteors near the edges would land in the
  wrong place); otherwise "rigid".
Answer with one JSON object only:
{"include": [id], "blend": "lighten"|"screen"|"add", "brightness": float,
 "registration": "rigid"|"wide", "reason": str}"""


class MeteorCompositeTask(AITask[CompositeRequest, CompositePlan]):
    name = "meteor_composite_plan"
    output = CompositePlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: CompositeRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.candidates)} candidates."]
        if req.registration:
            lines.append("Sky registration: " + json.dumps(asdict(req.registration)))
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        lines += [json.dumps(c.model_dump()) for c in req.candidates]
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: CompositeRequest, out: CompositePlan) -> None:
        ids = {c.id for c in req.candidates}
        unknown = [i for i in out.include if i not in ids]
        if unknown:
            raise TaskError(f"unknown candidate ids {unknown}; use ids from the list")

    def fallback(self, req: CompositeRequest) -> CompositePlan:
        keep = [c.id for c in req.candidates
                if c.label == "meteor" and c.confidence >= MIN_CONFIDENCE]
        wide = req.registration is not None and req.registration.needs_wide
        why = "; wide-angle registration (the rigid warp misses the corners)" if wide else ""
        return CompositePlan(include=keep, registration="wide" if wide else "rigid",
                             reason=f"rule: {len(keep)} meteor(s) reviewed with confidence "
                                    f">= {MIN_CONFIDENCE}{why}")

    def dump(self, req: CompositeRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> CompositeRequest:
        return CompositeRequest.model_validate({**data, "thumbnails": images})


COMPOSITE_TASK = register_task(MeteorCompositeTask())


def overview_jpeg(base: np.ndarray, streaks: Sequence, labels: dict[str, str],
                  max_side: int = 1024) -> bytes:
    import cv2

    from lumora.ai.frames import downscale, stretch
    from lumora.ai.request import encode_jpeg
    from lumora.core.io import to_display

    h, w = base.shape[:2]
    small = downscale(stretch(base), max_side)
    s = small.shape[1] / w
    img = np.ascontiguousarray((np.clip(to_display(small), 0, 1) * 255).astype(np.uint8))
    for n, st in enumerate(streaks, 1):
        color = (60, 230, 60) if labels.get(st.id) == "meteor" else (240, 60, 60)
        p0 = (int(st.x0 * s), int(st.y0 * s))
        p1 = (int(st.x1 * s), int(st.y1 * s))
        cv2.line(img, p0, p1, color, 1, cv2.LINE_AA)
        cv2.putText(img, str(n), (p1[0] + 3, p1[1] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    color, 1, cv2.LINE_AA)
    return encode_jpeg(img.astype(np.float32) / 255.0)


def build_composite_request(base: np.ndarray, streaks: Sequence, review,
                            prompt: str | None = None,
                            frames: Sequence[np.ndarray] | None = None,
                            sky_mask: np.ndarray | None = None, lens: Lens | None = None
                            ) -> CompositeRequest:
    """Package reviewed streaks (`review`: lumora.ai.meteor.MeteorReview) for a model.

    With `frames` (the sequence, at the base's size) the first and last frame holding a
    meteor are registered to the base, to measure which registration they need."""
    verdicts = {v.id: v for v in review.verdicts}
    h, w = base.shape[:2]
    cands = []
    for n, s in enumerate(streaks, 1):
        v = verdicts.get(s.id)
        cx, cy = s.center
        cands.append(CompositeCandidate(
            id=s.id, number=n, frame=s.frame, label=v.label if v else "unsure",
            confidence=v.confidence if v else 0.0, length_px=s.length_px,
            center=(round(cx / w, 3), round(cy / h, 3))))
    labels = {c.id: c.label for c in cands}
    measured = None
    if frames is not None:
        from lumora.multi.skywarp import measure_against

        used = sorted({c.frame for c in cands if c.label == "meteor"})
        measured = measure_against(base, frames, sorted({used[0], used[-1]}) if used else [],
                                   sky_mask, lens)
    return CompositeRequest(candidates=cands, prompt=prompt, registration=measured,
                            thumbnails=[overview_jpeg(base, streaks, labels)])
