"""The final check of a finished edit (issue #32).

Is the result better than the photo it started from, and did the edit damage anything?
Lumora measures (lumora.ai.checks, lumora.ai.artifacts); the model sees the result beside the
camera's own picture, enlarged looks at the places most likely damaged, and answers with a
verdict, a list of issues and, when something needs fixing, an edit plan. The plan becomes a
new state through the same guards and locks as any other plan.

Rule fallback: every check that fires is an issue. Only damage is repaired by rule (rims,
grain, banding, clipping); "flatter or greyer than the camera" may be the look that was
asked for, so the rule reports it and leaves it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.plan import EditPlan
from lumora.ai.prompts import habits_text
from lumora.ai.task import AITask, TaskError, register_task

KINDS = ("halo", "banding", "noise", "clipping", "over_processed", "colour_cast", "skin",
         "transition", "flat", "grey", "dark", "tilt", "composition", "other")
SIDE = 1024
PAIR = 500  # each half of the comparison
CLOSE_PX = 220
CLOSE_SHOWN = 480
FACE_SIDE = 640
MAX_FACES = 2


class ReviewRequest(BaseModel):
    measured: dict[str, Any] = Field(..., description="Metrics of the result")
    checks: list[str] = Field([], description="Metrics past their limit")
    intent: list[str] = Field([], description="What the edits were meant to do, oldest first")
    presence: dict[str, float] = Field({}, description="Current values the rule may lower")
    locked: list[str] = []
    close_looks: list[tuple[float, float]] = Field([], description="Centres of images 2..")
    face_looks: int = Field(0, description="Last images: close-ups of this many faces")
    healed: int = Field(0, description="Healed spots, circled in the face close-ups")
    finish: str = "natural"
    light_design: dict[str, Any] | None = None
    habits: str = Field("", description="What the photographer's finished photos share")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class Issue(BaseModel):
    kind: Literal[KINDS]  # type: ignore[valid-type]
    detail: str = Field("", description="What is wrong, one sentence")
    at: tuple[float, float] | None = Field(None, description="x, y in 0..1 of the result")
    severity: Literal["minor", "major"] = "minor"


class ReviewResult(BaseModel):
    verdict: Literal["good", "fix", "worse_than_start"]
    issues: list[Issue] = []
    plan: EditPlan | None = Field(None, description="The repair, as an edit plan; null = none")
    message: str = Field("", description="One or two sentences for the photographer")


SYSTEM = """You check a finished photo edit before it is exported. Be a strict picture editor.
Image 0: left the photo as the camera rendered it, right the edited result. Images 2 and up,
if any (image 1 is the result alone): enlarged looks at the light source, when it is in the
frame, and at the places most likely damaged. The last face_looks images are faces of the
result; circles mark what was healed. A circle around a smear, a disc of another colour, a
copied eyelash or a missing mole is damage: lower retouch.blemish_removal or set it to 0.
measured: numbers of the result; checks: those past their limit. halo is the brightness of
rims along edges (0..255), noise_gain how many times grainier smooth areas became, cast how
far neutral tones moved in CIELAB a, b. intent: what the edits were meant to do.
Judge twice: as an ordinary viewer (would I pick the right one over the left? is it natural
and pleasant?) and as a photographer (light, depth, colour harmony, attention on the subject).
Look for: bright or dark rims at the skyline and around the subject, bands in the sky, crunchy
or plastic texture, grey sky or skin, green or orange skin, a visible seam between sky and
land, a sun or moon gone grey or ringed, lost highlights,
colour pushed past what is natural (a sunset as one flat orange), a flat or dull result.
A look that was asked for is not a fault, nor is going the way of `habits` (what this
photographer's own finished photos have in common).
finish "crafted" means an elaborate look on purpose: judge it against light_design and as a
picture of its own, not by its distance from the left one; be strict about rims, haze, dirty or
coloured blacks, bands, beams that ignore the light and masks that show.
An edit that is no better than the left one is "worse_than_start": then the plan goes back
towards the start.
verdict: "good" = export it; "fix" = better than the start but something needs repair;
"worse_than_start" = an ordinary viewer would prefer the left one.
issues: kind is one of """ + ", ".join(KINDS) + """; at = where, 0..1 of the result.
plan: required unless the verdict is "good". An edit plan of small corrections to the current
state: use deltas (relative numbers) on tone, presence, color, detail, hsl, or local edits
with a target; undo the cause instead of covering it up. Do not change locked fields.
Answer with one JSON object only:
{"verdict": "good" | "fix" | "worse_than_start", "issues": [{"kind": str, "detail": str,
 "at": [x, y] | null, "severity": "minor" | "major"}], "plan": {"intent": str, "deltas": {...},
 "adjustments": {...}, "local": [...]} | null, "message": str}"""


# metric -> (kind of issue, repaired by rule)
_KIND = {"halo": "halo", "banding_pct": "banding", "noise_gain": "noise",
         "highlights_clipped_pct": "clipping", "shadows_clipped_pct": "clipping",
         "added_clipped_pct": "clipping", "greyed_white_pct": "grey",
         "contrast_loss_pct": "flat", "colour_loss_pct": "grey", "darker_by": "dark",
         "colour_gain_pct": "over_processed", "went_black_pct": "dark",
         "tilt_deg": "tilt", "frame_lost_pct": "composition"}


class ReviewTask(AITask[ReviewRequest, ReviewResult]):
    name = "qa_review"
    output = ReviewResult

    def system(self) -> str:
        return SYSTEM

    def message(self, req: ReviewRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(mode="json", exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: ReviewRequest, out: ReviewResult) -> None:
        if out.verdict != "good" and out.plan is None:
            raise TaskError(f'verdict "{out.verdict}" needs a `plan` that repairs the edit')
        if out.verdict != "good" and not out.issues:
            raise TaskError("name what is wrong in `issues`")
        for i in out.issues:
            if i.at is not None and not all(0 <= v <= 1 for v in i.at):
                raise TaskError("issues[].at is x, y in 0..1 of the result")

    def fallback(self, req: ReviewRequest) -> ReviewResult:
        from lumora.ai.checks import LOOK_CHECKS, run_check
        from lumora.ai.plan import is_locked

        found = {k: v for k, v in _numbers(req.measured).items() if k in _KIND}
        if "added_clipped_pct" in found:  # clipping the camera had is the photo's own
            found.pop("highlights_clipped_pct", None)
        issues, deltas = [], {}
        for name, value in found.items():
            if req.finish == "crafted" and name in LOOK_CHECKS:
                continue
            text = run_check(name, value)
            if text is None:
                continue
            issues.append(Issue(kind=_KIND[name], detail=text))
            for path, change in _repair(name, req.presence).items():
                if not is_locked(path, req.locked):
                    deltas[path] = change
        plan = None
        if deltas:
            nested: dict[str, Any] = {}
            for path, change in deltas.items():
                group, field = path.split(".")
                nested.setdefault(group, {})[field] = change
            plan = EditPlan(intent="repair damage the edit did", deltas=nested,
                            rationale="rule: " + "; ".join(i.detail for i in issues))
        # without a repair the rule has nothing to do: what is left is a matter of taste
        return ReviewResult(verdict="fix" if plan else "good", issues=issues, plan=plan,
                            message="rule: " + (f"{len(issues)} checks fired" if issues
                                                else "no damage measured"))

    def dump(self, req: ReviewRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> ReviewRequest:
        return ReviewRequest.model_validate({**data, "thumbnails": images})


REVIEW_TASK = register_task(ReviewTask())


def _numbers(metrics: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, dict) and k != "delta":
            out.update(_numbers(v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(v)
    return out


def _repair(metric: str, now: dict[str, float]) -> dict[str, float]:
    """Relative changes that undo the usual cause of one kind of damage."""
    def lower(*paths: str) -> dict[str, float]:
        return {p: round(-0.5 * now[p], 3) for p in paths if now.get(p, 0) > 0.05}

    if metric == "halo":
        return lower("presence.clarity", "presence.dehaze", "presence.texture",
                     "detail.sharpen_amount")
    if metric == "noise_gain":
        return {**lower("detail.sharpen_amount", "presence.clarity", "presence.dehaze"),
                "detail.noise_luminance": 0.15}
    if metric == "banding_pct":
        return {**lower("presence.dehaze", "presence.clarity"), "effects.grain": 0.08}
    if metric in ("highlights_clipped_pct", "added_clipped_pct"):
        return {"tone.highlights": -0.2}
    if metric == "greyed_white_pct":  # a JPEG's burnt white has no detail: keep it white
        return {"tone.whites": 0.15}
    if metric == "shadows_clipped_pct":
        return {"tone.shadows": 0.15}
    return {}


_RULE_FIELDS = ("presence.clarity", "presence.dehaze", "presence.texture",
                "detail.sharpen_amount")


# ---- edit session ---------------------------------------------------------------------------

def _light_source(start: np.ndarray) -> tuple[float, float] | None:
    """The middle of the largest burnt-out patch (the sun, the moon, a lamp), which an edit
    easily turns grey or ringed. Scattered glints do not count."""
    import cv2

    h, w = start.shape[:2]
    white = (start.min(axis=2) > 0.97).astype(np.float32)
    r = max(3, round(0.02 * max(h, w)) | 1)
    amount = cv2.blur(white, (r, r), borderType=cv2.BORDER_CONSTANT)
    if amount.max() < 0.5 or white.mean() > 0.2:
        return None
    y, x = np.unravel_index(int(np.argmax(amount)), amount.shape)
    return round(float(x + 0.5) / w, 3), round(float(y + 0.5) / h, 3)


def _worst_places(before: np.ndarray, after: np.ndarray, n: int = 3) -> list[tuple[float, float]]:
    """Centres of the areas with the strongest rims, apart from each other."""
    import cv2

    from lumora.ai.artifacts import halo_map

    rim, _ = halo_map(before, after)
    h, w = rim.shape
    amount = cv2.blur(rim.astype(np.float32), (31, 31))
    out: list[tuple[float, float]] = []
    for _ in range(n):
        y, x = np.unravel_index(int(np.argmax(amount)), amount.shape)
        if amount[y, x] * 255 < 0.5:
            break
        out.append((round(float(x + 0.5) / w, 3), round(float(y + 0.5) / h, 3)))
        r = CLOSE_PX // 2
        amount[max(0, y - r):y + r, max(0, x - r):x + r] = 0
    return out


def _close_look(img: np.ndarray, at: tuple[float, float]) -> bytes:
    import cv2

    from lumora.ai.request import encode_jpeg

    h, w = img.shape[:2]
    side = min(CLOSE_PX, h, w)
    x0 = int(np.clip(at[0] * w - side / 2, 0, w - side))
    y0 = int(np.clip(at[1] * h - side / 2, 0, h - side))
    part = np.ascontiguousarray(img[y0:y0 + side, x0:x0 + side], np.float32)
    return encode_jpeg(cv2.resize(part, (CLOSE_SHOWN, CLOSE_SHOWN),
                                  interpolation=cv2.INTER_CUBIC))


def build_review_request(session, node_id: str | None = None, prompt: str | None = None
                         ) -> ReviewRequest:
    from lumora.ai.frames import downscale
    from lumora.ai.plan import flatten
    from lumora.ai.request import encode_jpeg
    from lumora.ai.session import _side_by_side

    n = session.node(node_id)
    after = session.display(n.params, SIDE)
    start = session.start_view(n.params, SIDE)
    cam = session.camera_view(PAIR)
    left = cam if cam is not None else downscale(start, PAIR)
    got = session.measure(n.id)
    light = _light_source(start)
    spots = ([light] if light else []) + _worst_places(start, after, 2 if light else 3)
    faces = [p.read_bytes() for p in
             session.closeups(n.id, FACE_SIDE, mark=bool(n.params.heal))[:MAX_FACES]]
    now = flatten(n.params.model_dump(mode="json"))
    return ReviewRequest(
        measured=got["metrics"], checks=got["checks"],
        intent=[t for p in session.path(n.id) if (t := (p.plan.intent if p.plan else "")
                                                 or p.prompt)],
        presence={p: float(now[p]) for p in _RULE_FIELDS}, locked=list(session.state.locks),
        close_looks=spots, face_looks=len(faces),
        healed=len(n.params.heal) if faces else 0, prompt=prompt,
        habits=habits_text(session.habits(n.id)),
        finish=session.finish(n.id), light_design=session.light_design(n.id),
        thumbnails=[encode_jpeg(_side_by_side([left, downscale(after, PAIR)])),
                    encode_jpeg(after)] + [_close_look(after, s) for s in spots]
        + faces)


def _record(session, node_id: str, res: ReviewResult, by: str, prompt: str | None,
            before: list[str]) -> dict[str, Any]:
    """Keep the verdict with the reviewed state; add the repair as a new state."""
    from lumora.ai.answer import Answer

    report = res.model_dump(mode="json", exclude={"plan"})
    out: dict[str, Any] = {"image": str(session.image), "reviewed": node_id, "decided_by": by,
                           **report, "checks_before": before}
    if res.plan is not None:
        done = session.apply_plan_answer(Answer(plan=res.plan, message=res.message), node_id, by,
                                         prompt, extra={"task": "qa_review", "review": report})
        out.update({k: done[k] for k in ("nodes", "head", "warnings", "images", "compare",
                                         "metrics", "checks", "clamped") if k in done})
    session.note_review(node_id, {**report, "by": by})
    out["head"] = session.state.head
    return out


def prepare_review(image, prompt: str | None = None, node: str | None = None) -> Path:
    from lumora.ai import external
    from lumora.ai.session import EditSession

    s = EditSession.open(image)
    s._ensure_root()
    n = s.node(node)
    return external.prepare(REVIEW_TASK, build_review_request(s, n.id, prompt),
                            s.dir_for(s.image) / "requests",
                            context={"image": str(s.image), "node": n.id})


def submit_review(request_dir, answer, decided_by: str = "external") -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.session import EditSession

    task, req, res, ctx = external.submit(Path(request_dir), answer)
    if task.name != REVIEW_TASK.name:
        raise TaskError(f"{request_dir} is a '{task.name}' request, not a review")
    return _record(EditSession.open(ctx["image"]), ctx["node"], res, decided_by, req.prompt,
                   req.checks)


def auto_review(image, prompt: str | None = None, provider: str | None = None,
                node: str | None = None) -> dict[str, Any]:
    """Check with a built-in provider chain, or by rule."""
    from lumora.ai.session import EditSession
    from lumora.ai.task import run_task

    s = EditSession.open(image)
    s._ensure_root()
    n = s.node(node)
    req = build_review_request(s, n.id, prompt)
    if provider is None:
        res, by = REVIEW_TASK.fallback(req), "rule"
    else:
        from lumora.ai.providers import build_chain

        got = run_task(REVIEW_TASK, req, build_chain(provider, folder=s.image.parent,
                                                     task=REVIEW_TASK.name))
        res, by = got.output, got.provider
    return _record(s, n.id, res, by, prompt, req.checks)
