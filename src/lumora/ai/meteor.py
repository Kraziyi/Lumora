"""Meteor candidate review: is each detected streak a meteor, a plane, a satellite or noise?

Detection (line finding across frames) is deterministic and over-reports. The judgement of
what a streak is goes through the AI task interface, so a vision model can look at each
crop, with a rule-based fallback on the measured features.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.multi.meteor_filters import Label

MAX_PER_REQUEST = 72
SHEET_SIZE = 36  # crops on one sheet
SHEET_PX, TILE_PX = 1200, 256
RADIANT_TOLERANCE_DEG = 15.0
UNIFORM_TAPER = 0.15  # below this a streak's ends are as bright as its middle


class MeteorCandidate(BaseModel):
    id: str
    crop_jpeg: bytes = Field(b"", exclude=True, repr=False,
                             description="sRGB JPEG crop around the streak")
    length_px: float = Field(..., ge=0)
    frames_present: int = Field(1, ge=1, description="Consecutive frames showing the streak")
    straightness: float = Field(1.0, ge=0, le=1, description="1 = perfectly straight")
    width_px: float = Field(2.0, ge=0)
    peak_brightness: float = Field(0.5, ge=0, description="Peak display value, 0..1+")
    brightness_profile: list[float] = Field(
        [], description="Brightness sampled along the streak; flares suggest meteors, "
                        "periodic blinks suggest aircraft strobes")
    snr: float = Field(0.0, ge=0, description="Peak over the frame's noise (faint below ~5)")
    taper: float = Field(0.0, ge=0, le=1, description="Ends fainter than the middle: ~0 for "
                         "a uniform line (satellite), 0.3+ for a meteor")
    radiant_offset_deg: float | None = Field(
        None, ge=0, le=180, description="Angle between the streak and the direction away "
                                        "from the shower radiant; small = shower member")
    direction_ok: bool | None = Field(
        None, description="The streak lies beyond its start as seen from the radiant (a "
                          "shower meteor never crosses its radiant); null = unknown")
    color_note: str = ""


class MeteorReviewRequest(BaseModel):
    candidates: list[MeteorCandidate]
    shower: str | None = Field(None, description="e.g. geminids, perseids")
    exposure_s: float | None = None
    interval_s: float | None = None


class MeteorVerdict(BaseModel):
    id: str
    label: Label
    confidence: float = Field(0.5, ge=0, le=1)
    shower_member: bool | None = None
    reason: str = ""


class MeteorReview(BaseModel):
    verdicts: list[MeteorVerdict]

    def keep(self, min_confidence: float = 0.5) -> list[str]:
        return [v.id for v in self.verdicts
                if v.label == "meteor" and v.confidence >= min_confidence]


SYSTEM = """You review streaks detected in night-sky photos for a meteor-shower composite.
For each candidate decide what it is:
- meteor: a single-frame streak, usually tapering or flaring, may show colour (green/blue at
  the head), often pointing away from the shower radiant.
- plane: appears in several consecutive frames, or shows evenly spaced blinking dots or
  coloured navigation lights, often two parallel lines.
- satellite: steady, uniform brightness (taper near 0), usually spans more than one frame.
  Iridium-style flares brighten smoothly in the middle and are still satellites.
- noise: hot pixels, cosmic-ray hits, star trail fragments, edges of clouds or terrain.
- unsure: you cannot tell.
radiant_offset_deg (when measured) is the angle between the streak and the direction away
from the shower radiant; above about 15 degrees, or with direction_ok false, a meteor is a
sporadic or another shower: set shower_member false.
Use both the crops and the measured features. Answer with one JSON object only:
{"verdicts": [{"id": str, "label": "meteor"|"plane"|"satellite"|"noise"|"unsure",
  "confidence": 0..1, "shower_member": bool|null, "reason": str}]}
with exactly one verdict per candidate id."""


MAX_BETWEEN_BLINKS = 0.4  # of the weaker neighbour: a line brighter than this is continuous


def _blinks(profile: list[float]) -> bool:
    """Evenly spaced bright peaks along the streak with darkness between them: aircraft
    strobes. A meteor's light wavers too, but the line does not go out in between."""
    if len(profile) < 9:
        return False
    mean = sum(profile) / len(profile)
    peaks = [i for i in range(1, len(profile) - 1)
             if profile[i] > 1.6 * mean and profile[i] >= profile[i - 1]
             and profile[i] >= profile[i + 1]]
    peaks = [p for k, p in enumerate(peaks) if k == 0 or p - peaks[k - 1] > 1]  # plateaus
    if len(peaks) < 3:
        return False
    pairs = list(zip(peaks, peaks[1:], strict=False))
    if any(min(profile[a:b]) > MAX_BETWEEN_BLINKS * min(profile[a], profile[b])
           for a, b in pairs):
        return False
    gaps = [b - a for a, b in pairs]
    return max(gaps) - min(gaps) <= 2


class MeteorReviewTask(AITask[MeteorReviewRequest, MeteorReview]):
    name = "meteor_review"
    output = MeteorReview

    def system(self) -> str:
        return SYSTEM

    def message(self, req: MeteorReviewRequest) -> tuple[str, list[bytes]]:
        if len(req.candidates) > MAX_PER_REQUEST:
            raise TaskError(f"at most {MAX_PER_REQUEST} candidates per request; "
                            "use review_meteors() to batch")
        context = {"shower": req.shower, "exposure_s": req.exposure_s,
                   "interval_s": req.interval_s}
        lines = ["Context: " + json.dumps(context), "Decide every id, including numeric hints."]
        images = []
        tiles, labels = [], []
        for i, c in enumerate(req.candidates):
            feats = c.model_dump(exclude={"crop_jpeg"}, exclude_defaults=True)
            feats.update(frames_present=c.frames_present, straightness=c.straightness)
            hint = _rule_verdict(c)
            # a streak in a single frame can be a meteor: it is always shown
            obvious = (hint.label == "plane" and c.frames_present >= 2
                       and _blinks(c.brightness_profile))
            obvious |= hint.label == "satellite" and c.frames_present >= 3
            location = "no crop"
            if obvious:
                location = f"numeric hint {hint.label}: {hint.reason}"
                feats = {"id": c.id, "frames_present": c.frames_present}
            elif c.crop_jpeg and len(req.candidates) <= 2:
                location = f"image {len(images)}"
                images.append(c.crop_jpeg)
            elif c.crop_jpeg:
                import cv2
                import numpy as np

                bgr = cv2.imdecode(np.frombuffer(c.crop_jpeg, np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None:
                    location = f"sheet {len(tiles) // SHEET_SIZE}, tile {i}"
                    tiles.append(bgr[..., ::-1])
                    labels.append(str(i))
            lines.append(f"{location}: " + json.dumps(feats, separators=(",", ":")))
        if tiles:
            from lumora.ai.cull import sheet

            for start in range(0, len(tiles), SHEET_SIZE):
                part = slice(start, start + SHEET_SIZE)
                images.append(sheet(tiles[part], labels[part], SHEET_PX, TILE_PX))
        return "\n".join(lines), images

    def dump(self, req: MeteorReviewRequest) -> tuple[dict, list[bytes]]:
        return req.model_dump(mode="json"), [c.crop_jpeg for c in req.candidates]

    def load(self, data: dict, images: list[bytes]) -> MeteorReviewRequest:
        req = MeteorReviewRequest.model_validate(data)
        for c, img in zip(req.candidates, images, strict=True):
            c.crop_jpeg = img
        return req

    def check(self, req: MeteorReviewRequest, out: MeteorReview) -> None:
        want = [c.id for c in req.candidates]
        got = [v.id for v in out.verdicts]
        if sorted(got) != sorted(want):
            missing = sorted(set(want) - set(got))
            extra = sorted(set(got) - set(want))
            raise TaskError(f"need exactly one verdict per id; missing {missing}, "
                            f"unknown or duplicate {extra or 'duplicates'}")

    def fallback(self, req: MeteorReviewRequest) -> MeteorReview:
        return MeteorReview(verdicts=[_rule_verdict(c) for c in req.candidates])


def _rule_verdict(c: MeteorCandidate) -> MeteorVerdict:
    member = None if c.radiant_offset_deg is None else \
        c.radiant_offset_deg <= RADIANT_TOLERANCE_DEG and c.direction_ok is not False
    if c.length_px < 15 or c.straightness < 0.85:
        return MeteorVerdict(id=c.id, label="noise", confidence=0.6,
                             reason="too short or not straight")
    if _blinks(c.brightness_profile):
        return MeteorVerdict(id=c.id, label="plane", confidence=0.8,
                             reason="evenly spaced blinks along the streak")
    if c.frames_present >= 3 and len(c.brightness_profile) >= 8 and c.taper < UNIFORM_TAPER:
        return MeteorVerdict(id=c.id, label="satellite", confidence=0.55,
                             reason="uniform line across 3+ frames, no blinks")
    if c.frames_present >= 3:
        return MeteorVerdict(id=c.id, label="plane", confidence=0.6,
                             reason="visible in 3+ consecutive frames")
    if c.frames_present == 2:
        return MeteorVerdict(id=c.id, label="satellite", confidence=0.5,
                             reason="spans two frames")
    conf = 0.55 + (0.2 if member else 0.0)
    return MeteorVerdict(id=c.id, label="meteor", confidence=round(conf, 2),
                         shower_member=member, reason="single-frame straight streak")


METEOR_REVIEW = register_task(MeteorReviewTask())


def review_meteors(req: MeteorReviewRequest, providers=None):
    """Review any number of candidates in batches. Returns (MeteorReview, [TaskResult])."""
    from lumora.ai.task import run_task

    verdicts, results = [], []
    for i in range(0, len(req.candidates), MAX_PER_REQUEST):
        part = req.model_copy(update={"candidates": req.candidates[i:i + MAX_PER_REQUEST]})
        r = run_task(METEOR_REVIEW, part, providers)
        results.append(r)
        verdicts += r.output.verdicts
    return MeteorReview(verdicts=verdicts), results
