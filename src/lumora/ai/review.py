"""The final check of a finished edit (issue #32).

Is the result better than the photo it started from, and did the edit damage anything?
Lumora measures (lumora.ai.checks, lumora.ai.artifacts); the model sees the result beside the
camera's own picture, enlarged looks at the places most likely damaged, and answers with a
verdict, a list of issues and, when something needs fixing, an edit plan. The plan becomes a
new state through the same guards and locks as any other plan.

Rule fallback: every check that fires is an issue. Only damage is repaired by rule (rims,
grain, banding, clipping, a face smoothed too far); "flatter or greyer than the camera" may be
the look that was asked for, so the rule reports it and leaves it.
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
CLOSE_PX = 220  # at SIDE
CLOSE_FROM = 2048  # close looks are cut from a render of this size
CLOSE_SHOWN = 440
DARK = 0.35  # a dark place is brightened (both halves alike) until its lights reach this
GRAIN_MORE = 1.6  # times grainier than the start: worth a look
COLOUR_MOVED = 5.0  # CIELAB a, b away from what a plain change of brightness gives
SHADE_TINT = 0.25  # colour (CIELAB chroma) for its lightness in the darkest parts
FACE_SIDE = 640
MAX_FACES = 2
GONE_LOOKS = 3  # places where ground cleaning took something away


class ReviewRequest(BaseModel):
    measured: dict[str, Any] = Field(..., description="Metrics of the result")
    checks: list[str] = Field([], description="Metrics past their limit")
    intent: list[str] = Field([], description="What the edits were meant to do, oldest first")
    presence: dict[str, float] = Field({}, description="Current values the rule may lower")
    locked: list[str] = []
    close_looks: list[tuple[float, float]] = Field([], description="Centres of images 2..")
    close_why: list[str] = Field([], description="Why each was picked")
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
Image 0: left the photo as the camera rendered it, right the edited result. Image 1 is the
result alone. Images 2 and up, if any: enlarged pairs, left the start, right the result, dark
places brightened alike in both; close_why says why each was picked (light: the light source;
rim: brightest rims; noise: grainier or blotchier than the start; colour: colour moved
most; shade: the most coloured deep shade; removed: ground cleaning took something away here:
a stain may go, a thing such as a board, a pole or a branch must come back).
Go through every pair before the verdict and name each fault the right half has and the left
has not: mask edges, ridge lines, borders of beams, blotches, smeared texture, shade that
turned grey, green, purple or muddy, lost detail in the dark. The last face_looks images are
faces of the result; circles mark what was healed. A circle around a smear, a disc of another
colour, a copied eyelash or a missing mole is damage: lower retouch.blemish_removal or set it to 0.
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
verdict: "good" = export it, nothing left worth repairing; "fix" = better than the start but
something needs repair;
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
         "speckle": "noise",
         "highlights_clipped_pct": "clipping", "shadows_clipped_pct": "clipping",
         "added_clipped_pct": "clipping", "greyed_white_pct": "grey",
         "blown_patch_pct": "clipping",
         "contrast_loss_pct": "flat", "colour_loss_pct": "grey", "darker_by": "dark",
         "colour_gain_pct": "over_processed",
         "colour_push_pct": "over_processed", "white_cast": "over_processed",
         "white_scene_cast": "over_processed",
         "went_black_pct": "dark",
         "tilt_deg": "tilt", "frame_lost_pct": "composition",
         "detail_lost_pct": "skin", "edges_lost_pct": "skin", "modelling_lost_pct": "skin",
         "added_marks": "skin"}
# damage to a face, never a matter of taste: not "good" even when the rule has no repair
_FACE_DAMAGE = {"detail_lost_pct", "edges_lost_pct", "modelling_lost_pct", "added_marks"}


class ReviewTask(AITask[ReviewRequest, ReviewResult]):
    name = "review"
    old_names = ("qa_review",)
    output = ReviewResult

    def system(self) -> str:
        return SYSTEM

    def message(self, req: ReviewRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(mode="json", exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: ReviewRequest, out: ReviewResult) -> None:
        # only the rule may find damage without repairing it (a face it cannot mend)
        if out.verdict != "good" and out.plan is None and out != self.fallback(req):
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
        issues, deltas, look = [], {}, False
        for name, value in found.items():
            if req.finish == "crafted" and name in LOOK_CHECKS:
                continue
            text = run_check(name, value)
            if text is None:
                continue
            repair = {path: change for path, change in _repair(name, req.presence).items()
                      if not is_locked(path, req.locked)}
            deltas.update(repair)
            look |= name in _FACE_DAMAGE and not repair
            issues.append(Issue(kind=_KIND[name], detail=text))
        plan = None
        if deltas:
            nested: dict[str, Any] = {}
            for path, change in deltas.items():
                group, field = path.split(".")
                nested.setdefault(group, {})[field] = change
            plan = EditPlan(intent="repair damage the edit did", deltas=nested,
                            rationale="rule: " + "; ".join(i.detail for i in issues))
        # without a repair what is left is a matter of taste, unless a face is damaged
        said = f"{len(issues)} checks fired" if issues else "no damage measured"
        if look:
            said += "; the face is damaged in a way the rules cannot repair: look at it"
        return ReviewResult(verdict="fix" if plan or look else "good", issues=issues, plan=plan,
                            message="rule: " + said)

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
    if metric in ("detail_lost_pct", "edges_lost_pct", "modelling_lost_pct"):
        return lower("retouch.skin_refine", "retouch.pore_refine", "retouch.micro_dodge_burn")
    if metric == "noise_gain":
        return {**lower("detail.sharpen_amount", "presence.clarity", "presence.dehaze"),
                "detail.noise_luminance": 0.15}
    if metric == "banding_pct":
        return {**lower("presence.dehaze", "presence.clarity"), "effects.grain": 0.08}
    if metric in ("highlights_clipped_pct", "added_clipped_pct", "blown_patch_pct"):
        return {"tone.highlights": -0.2}
    if metric == "greyed_white_pct":  # a JPEG's burnt white has no detail: keep it white
        return {"tone.whites": 0.15}
    if metric == "shadows_clipped_pct":
        return {"tone.shadows": 0.15}
    return {}


_RULE_FIELDS = ("presence.clarity", "presence.dehaze", "presence.texture",
                "detail.sharpen_amount", "retouch.skin_refine", "retouch.pore_refine",
                "retouch.micro_dodge_burn")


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


def _peaks(amount: np.ndarray, n: int, least: float) -> list[tuple[float, float]]:
    """Centres of the strongest areas of a map, apart from each other."""
    h, w = amount.shape
    amount = amount.copy()
    out: list[tuple[float, float]] = []
    for _ in range(n):
        y, x = np.unravel_index(int(np.argmax(amount)), amount.shape)
        if amount[y, x] < least:
            break
        out.append((round(float(x + 0.5) / w, 3), round(float(y + 0.5) / h, 3)))
        r = CLOSE_PX // 2
        amount[max(0, y - r):y + r, max(0, x - r):x + r] = 0
    return out


def _grain_gain(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """How many times grainier or blotchier each area became, beyond its change of contrast."""
    import cv2

    def rough(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        d = cv2.GaussianBlur(y, (0, 0), 1.0) - cv2.GaussianBlur(y, (0, 0), 4.0)
        return cv2.blur(np.abs(d), (61, 61)), cv2.blur(y, (61, 61))

    (a, ya), (b, yb) = rough(before), rough(after)
    smooth = a < 0.012  # texture that was there is no noise
    lifted = np.clip(yb / np.maximum(ya, 0.02), 1, 3)
    return np.where(smooth, (b + 0.001) / (a * lifted + 0.001), 0)


def _colour_places(before: np.ndarray, after: np.ndarray) -> list[tuple[Any, str]]:
    """Where colour moved most, and the most coloured deep shade.

    Moved: distance in CIELAB a, b from the start's colour at the new brightness (darkening
    alone takes colour down in step with lightness), less what the whole picture did."""
    import cv2

    from lumora.core.color import rgb_to_lab, srgb_to_work
    from lumora.core.image import srgb_to_linear

    def lab(img: np.ndarray) -> np.ndarray:
        return rgb_to_lab(srgb_to_work(srgb_to_linear(
            cv2.blur(np.clip(img, 0, 1).astype(np.float32), (41, 41)))))

    a, b = lab(before), lab(after)
    scale = np.clip(b[..., :1] / np.maximum(a[..., :1], 1), 0, 1.5)
    # what burnt out has no colour to lose, what is black shows none
    seen = (a[..., 0] > 8) & (b[..., 0] > 8) & (a[..., 0] < 92)
    out: list[tuple[Any, str]] = []
    if seen.any():
        d = (b - a * scale)[..., 1:]
        d = d - np.median(d[seen], axis=0)
        moved = np.where(seen, np.hypot(d[..., 0], d[..., 1]), 0)
        out += [(p, "colour") for p in _peaks(moved, 1, COLOUR_MOVED)]
    deep = (b[..., 0] > 0.5) & (b[..., 0] < 14)
    if deep.mean() > 0.03:  # nobody sees a purple black until the picture is printed
        tinted = np.hypot(b[..., 1], b[..., 2]) / (b[..., 0] + 2)
        out += [(p, "shade") for p in _peaks(np.where(deep, tinted, 0), 1, SHADE_TINT)]
    return out


def _places(before: np.ndarray, after: np.ndarray) -> list[tuple[tuple[float, float], str]]:
    """Where to look closely, and why."""
    import cv2

    from lumora.ai.artifacts import halo_map

    light = _light_source(before)
    out = [(light, "light")] if light else []
    rim = cv2.blur(halo_map(before, after)[0].astype(np.float32), (31, 31)) * 255
    out += [(p, "rim") for p in _peaks(rim, 2, 0.5)]
    out += [(p, "noise") for p in _peaks(_grain_gain(before, after), 1, GRAIN_MORE)]
    return out + _colour_places(before, after)


def _close_look(before: np.ndarray, after: np.ndarray, at: tuple[float, float]) -> bytes:
    """The same place of both pictures side by side, enlarged."""
    import cv2

    from lumora.ai.request import encode_jpeg

    h, w = after.shape[:2]
    side = min(round(CLOSE_PX * max(h, w) / SIDE), h, w)
    x0 = int(np.clip(at[0] * w - side / 2, 0, w - side))
    y0 = int(np.clip(at[1] * h - side / 2, 0, h - side))
    pair = [np.ascontiguousarray(img[y0:y0 + side, x0:x0 + side], np.float32)
            for img in (before, after)]
    gain = float(np.clip(DARK / max(float(np.percentile(pair[1], 90)), 1e-3), 1, 4))
    how = cv2.INTER_CUBIC if side < CLOSE_SHOWN else cv2.INTER_AREA
    pair = [cv2.resize(np.clip(p * gain, 0, 1), (CLOSE_SHOWN, CLOSE_SHOWN), interpolation=how)
            for p in pair]
    line = np.ones((CLOSE_SHOWN, 8, 3), np.float32)
    return encode_jpeg(np.hstack([pair[0], line, pair[1]]).clip(0, 1))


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
    # first what is gone for good: no number of the edit shows it
    places = [(at, "removed") for at in session.ground_removed(n.params)[:GONE_LOOKS]]
    places += _places(start, after)
    big = [session.start_view(n.params, CLOSE_FROM), session.display(n.params, CLOSE_FROM)
           ] if places else []
    faces = [p.read_bytes() for p in
             session.closeups(n.id, FACE_SIDE, mark=bool(n.params.heal))[:MAX_FACES]]
    now = flatten(n.params.model_dump(mode="json"))
    return ReviewRequest(
        measured=got["metrics"], checks=got["checks"],
        intent=[t for p in session.path(n.id) if (t := (p.plan.intent if p.plan else "")
                                                 or p.prompt)],
        presence={p: float(now[p]) for p in _RULE_FIELDS}, locked=list(session.state.locks),
        close_looks=[at for at, _ in places],
        close_why=[why for _, why in places], face_looks=len(faces),
        healed=len(n.params.heal) if faces else 0, prompt=prompt,
        habits=habits_text(session.habits(n.id)),
        finish=session.finish(n.id), light_design=session.light_design(n.id),
        thumbnails=[encode_jpeg(_side_by_side([left, downscale(after, PAIR)])),
                    encode_jpeg(after)] + [_close_look(*big, at) for at, _ in places]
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
                                         prompt, extra={"task": "review", "review": report})
        out.update({k: done[k] for k in ("nodes", "head", "warnings", "images", "compare",
                                         "metrics", "checks", "clamped") if k in done})
    session.note_review(node_id, {**report, "by": by})
    out["head"] = session.state.head
    if out.get("nodes"):
        out["next"] = ["prepare_review again: did the repair work, and what shows now? Repeat "
                       "until the verdict is good, then show the photographer; after three "
                       "rounds say what is left."]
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
