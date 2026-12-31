"""The meteor composite decision: which reviewed meteors go into the final image, and how.

After `meteor_review` has labelled each streak, the model sees an overview (the base image,
auto-stretched, with every candidate outlined and numbered: green = reviewed as meteor,
red = other) and the verdicts. It picks the meteors to include (dropping, e.g., faint ones
that clutter the frame or ones crossing the foreground), the blend mode and one global
meteor brightness. Each meteor keeps the brightness it was captured with relative to the
others; per-meteor gains are the photographer's alone (`composite_meteors(overrides=)`) and a
plan cannot set them. The rule fallback includes every meteor reviewed with confidence >= 0.5,
lighten blend, brightness 1.

Filters (#62) narrow the included meteors: shower members only (radiant offset), minimum
length and signal-to-noise, labels to leave out, at most N brightest. Each filter value
the photographer sets is locked: a plan's value for it is ignored. Every dropped meteor
gets a reason. Defaults drop nothing.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.multi.meteor_filters import CompositeFilters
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
    snr: float = 0.0
    flux: float = 0.0
    radiant_offset_deg: float | None = None
    direction_ok: bool | None = None


class CompositeRequest(BaseModel):
    candidates: list[CompositeCandidate]
    locked_filters: dict[str, Any] = Field({}, description="Filter values the photographer "
                                           "set; they override the plan")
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
    filters: CompositeFilters = Field(default_factory=CompositeFilters)
    registration: Literal["rigid", "wide"] = Field(
        "rigid", description="How meteor frames are registered to the base: one rotation and "
                             "shift, or through the lens with a local correction field")
    reason: str = ""


SYSTEM = """You decide which meteors go into a meteor-shower composite.
The image is an overview of the base image (auto-stretched) with every detected streak
outlined and numbered: green = reviewed as a meteor, red = reviewed as something else.
For each candidate you get its id, number, frame, review label and confidence, length,
position, snr (peak over noise), flux (brightness summed along the streak) and, when the
radiant is known, radiant_offset_deg and direction_ok. Decide:
- include: ids of meteors to composite. Usually every real meteor; drop doubtful ones,
  ones that cross the foreground, or very faint ones if they only add clutter. Include a
  non-meteor only if the photographer asks for it.
- blend: "lighten" (classic, natural), "screen" (softer), "add" (strongest).
- brightness: 0.3..2.0, 1 = as captured. One scale applied equally to every meteor, so
  faint meteors stay fainter than bright ones; you cannot set per-meteor brightness.
- registration: "wide" when the measured rigid offsets reach 1 px in the corners and the
  final ones are smaller (wide and fisheye lenses: meteors near the edges would land in the
  wrong place); otherwise "rigid".
- filters (optional, null = not set): shower_only (keep only members: radiant offset within
  radiant_tolerance_deg, default 10, and not crossing the radiant), min_length_px, min_snr,
  max_count (brightest N), exclude_labels. Use them for a clean shower image when the
  photographer asks for it. Values the photographer locked override yours.
Answer with one JSON object only:
{"include": [id], "blend": "lighten"|"screen"|"add", "brightness": float,
 "registration": "rigid"|"wide",
 "filters": {"shower_only": bool|null, "radiant_tolerance_deg": float|null,
  "min_length_px": float|null, "min_snr": float|null, "max_count": int|null,
  "exclude_labels": [str]|null}, "reason": str}"""


class MeteorCompositeTask(AITask[CompositeRequest, CompositePlan]):
    name = "meteor_composite"
    old_names = ("meteor_composite_plan",)
    output = CompositePlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: CompositeRequest) -> tuple[str, list[bytes]]:
        lines = [f"{len(req.candidates)} candidates."]
        if req.locked_filters:
            lines.append(f"Filters locked by the photographer: {json.dumps(req.locked_filters)}")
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
                            prompt: str | None = None, measured: Sequence | None = None,
                            locked_filters: dict[str, Any] | None = None,
                            frames: Sequence[np.ndarray] | None = None,
                            sky_mask: np.ndarray | None = None, lens: Lens | None = None
                            ) -> CompositeRequest:
    """Package reviewed streaks (`review`: lumora.ai.meteor.MeteorReview) for a model.

    `measured`: the review request's MeteorCandidates (radiant offset, snr). With `frames`
    (the sequence, at the base's size) the first and last frame holding a meteor are
    registered to the base, to measure which registration they need."""
    verdicts = {v.id: v for v in review.verdicts}
    meas = {c.id: c for c in measured or []}
    h, w = base.shape[:2]
    cands = []
    for n, s in enumerate(streaks, 1):
        v = verdicts.get(s.id)
        cx, cy = s.center
        m = meas.get(s.id)
        cands.append(CompositeCandidate(
            id=s.id, number=n, frame=s.frame, label=v.label if v else "unsure",
            confidence=v.confidence if v else 0.0, length_px=s.length_px,
            center=(round(cx / w, 3), round(cy / h, 3)), snr=s.snr, flux=s.flux,
            radiant_offset_deg=m.radiant_offset_deg if m else None,
            direction_ok=m.direction_ok if m else None))
    labels = {c.id: c.label for c in cands}
    offsets = None
    if frames is not None:
        from lumora.multi.skywarp import measure_against

        used = sorted({c.frame for c in cands if c.label == "meteor"})
        offsets = measure_against(base, frames, sorted({used[0], used[-1]}) if used else [],
                                  sky_mask, lens)
    return CompositeRequest(candidates=cands, prompt=prompt, registration=offsets,
                            locked_filters=dict(locked_filters or {}),
                            thumbnails=[overview_jpeg(base, streaks, labels)])


def select_meteors(include: Sequence[str], candidates: Sequence[CompositeCandidate],
                   filters: dict[str, Any], include_ids: Sequence[str] = (),
                   exclude_ids: Sequence[str] = ()
                   ) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """Apply effective `filters` to the plan's `include`. The photographer's `include_ids`
    are always kept and `exclude_ids` always dropped. Returns (kept ids in candidate order,
    dropped [{id, reason}], warnings)."""
    by_id = {c.id: c for c in candidates}
    unknown = sorted((set(include_ids) | set(exclude_ids)) - set(by_id))
    if unknown:
        raise ValueError(f"unknown candidate ids {unknown}")
    both = sorted(set(include_ids) & set(exclude_ids))
    if both:
        raise ValueError(f"ids both included and excluded: {both}")
    forced, banned = set(include_ids), set(exclude_ids)
    wanted = set(include) | forced
    kept: list[CompositeCandidate] = []
    dropped: list[dict[str, str]] = []
    warnings: list[str] = []
    no_radiant = False
    tol = filters["radiant_tolerance_deg"]
    for c in candidates:
        if c.id not in wanted:
            continue
        if c.id in banned:
            dropped.append({"id": c.id, "reason": "user_excluded"})
            continue
        if c.id in forced:
            kept.append(c)
            continue
        reason = None
        if c.label in filters["exclude_labels"]:
            reason = "label"
        elif c.length_px < filters["min_length_px"]:
            reason = "too_short"
        elif c.snr < filters["min_snr"]:
            reason = "too_faint"
        elif filters["shower_only"]:
            if c.radiant_offset_deg is None:
                no_radiant = True
            elif c.radiant_offset_deg > tol:
                reason = "off_radiant"
            elif c.direction_ok is False:
                reason = "wrong_direction"
        if reason:
            dropped.append({"id": c.id, "reason": reason})
        else:
            kept.append(c)
    if no_radiant:
        warnings.append("shower_only: the radiant is unknown for some meteors (no plate "
                        "solution and too few streak lines); they were kept")
    cap = filters["max_count"]
    free = [c for c in kept if c.id not in forced]
    room = None if cap is None else max(0, cap - (len(kept) - len(free)))
    if room is not None and len(free) > room:
        top = {c.id for c in sorted(free, key=lambda c: -c.flux)[:room]}
        dropped += [{"id": c.id, "reason": "max_count"} for c in free if c.id not in top]
        kept = [c for c in kept if c.id in forced or c.id in top]
    return [c.id for c in kept], dropped, warnings
