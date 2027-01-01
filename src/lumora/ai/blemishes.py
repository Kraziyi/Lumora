"""Which spots on a face to heal: a look at every one before any is healed.

Lumora finds the spots (lumora.single.blemish) and shows each enlarged and numbered, as the
photo has them. The model names those to heal. The choice is a state of the edit session: the
picked spots become heal entries, the others are remembered as left alone, so finding them
again (another strength, another freckle setting) does not heal them after all.

A plan that turns `retouch.blemish_removal` up heals nothing new by itself; the session then
says how many spots wait for this task (lumora.ai.session.repair_checks). Rule fallback: heal
what the detector is sure of, keep moles and doubtful spots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.core.params import HealSpot

TILE = 160
COLUMNS = 6
PER_SHEET = 36
MAX_SHEETS = 6  # more spots than fit are picked in rounds
SENSITIVITY = 0.5  # how faint a spot is looked for when nobody said


class Candidate(BaseModel):
    n: int = Field(description="Number on its picture")
    x: float
    y: float
    kind: str
    face: int = 0
    contrast: float | None = None
    sure: bool = Field(True, description="The rule would heal it")
    why: str | None = Field(None, description="Why the rule would leave it alone")
    healed: bool = Field(False, description="Healed in the current state")
    spot: HealSpot


class BlemishesRequest(BaseModel):
    candidates: list[Candidate]
    waiting: int = Field(0, description="Sure spots that did not fit, for another round")
    sensitivity: float = SENSITIVITY
    body: bool = False
    prompt: str | None = None
    sheets: list[bytes] = Field([], exclude=True, repr=False)


class BlemishesPick(BaseModel):
    heal: list[int] = Field(description="Numbers of the spots to heal; the others stay")
    reason: str = ""


SYSTEM = """You choose which spots on a face are healed in a photo retouch.
The images are sheets of numbered pictures, each the surroundings of one spot with the spot in
the middle of the ring, enlarged and not retouched yet. The text lists the spots: n (its number),
x, y in 0..1 of the photo, kind (spot, red, bump, freckle, mole), contrast (how far it stands out
of the skin's own texture), sure (false: the rule would leave it alone, `why` says for what
reason), healed (true: healed in the current state).
Look at every picture, then decide.
Heal what draws the eye and is not the person: acne, acne marks, scabs, red or dark spots, lint.
Leave alone: a mole or beauty mark, unless the photographer's note asks for it to go; freckles
that belong to the face; glints, pores, hairs, lashes, the corner of an eye, nose or mouth, an
edge of light, jewellery, fabric; anything you cannot tell. A bad heal is worse than a spot, and
a dense field of bumps healed one by one turns patchy: leave it for retouch.skin_rebuild.
Answer with one JSON object only: {"heal": [numbers], "reason": str}. An empty list heals
nothing."""


class BlemishesTask(AITask[BlemishesRequest, BlemishesPick]):
    name = "blemishes"
    output = BlemishesPick

    def system(self) -> str:
        return SYSTEM

    def message(self, req: BlemishesRequest) -> tuple[str, list[bytes]]:
        rows = [c.model_dump(mode="json", exclude={"spot"}, exclude_none=True,
                             exclude_defaults=True) | {"sure": c.sure}
                for c in req.candidates]
        lines = ["spots:", *(json.dumps(r) for r in rows)]
        if req.waiting:
            lines.append(f"{req.waiting} more come in the next round.")
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.sheets)

    def check(self, req: BlemishesRequest, out: BlemishesPick) -> None:
        unknown = sorted(set(out.heal) - {c.n for c in req.candidates})
        if unknown:
            raise TaskError(f"heal names {unknown}, which are no numbers of the spots shown "
                            f"(1..{len(req.candidates)})")

    def fallback(self, req: BlemishesRequest) -> BlemishesPick:
        return BlemishesPick(heal=[c.n for c in req.candidates if c.sure],
                             reason="rule: the spots the detector is sure of")

    def dump(self, req: BlemishesRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.sheets)

    def load(self, data: dict[str, Any], images: list[bytes]) -> BlemishesRequest:
        return BlemishesRequest.model_validate({**data, "sheets": images})


BLEMISHES_TASK = register_task(BlemishesTask())


# ---- the spots of a photo ---------------------------------------------------------------

def _find(session, params, sensitivity: float, body: bool) -> list[dict[str, Any]]:
    """Every spot of the photo with the heal that would take it out, as the rules see it:
    the sure ones, the doubtful ones, the moles."""
    r = params.retouch
    res = session.blemishes(sensitivity, r.keep_moles, body, r.freckles)
    out = [{"b": b, "spot": spot, "sure": True, "why": None}
           for b, spot in zip(res.found, res.spots, strict=True)]
    out += [{"b": b, "spot": HealSpot(points=[(b.x, b.y)], radius=b.heal_radius, by="ai"),
             "sure": False, "why": why} for b, why in res.doubtful if b.heal_radius]
    if res.kept:
        points = [(b.x, b.y) for b in res.kept]
        healed = session.blemishes(sensitivity, True, body, r.freckles, points).spots
        for b in res.kept:
            spot = min(healed, key=lambda s, b=b: np.hypot(s.points[0][0] - b.x,
                                                           s.points[0][1] - b.y))
            out.append({"b": b, "spot": spot, "sure": False, "why": "a mole: part of the person"})
    return out


def build_blemishes_request(session, node_id: str | None = None,
                            sensitivity: float | None = None, body: bool | None = None,
                            prompt: str | None = None) -> BlemishesRequest:
    from lumora.ai.session.repair_checks import at_points, left_alone

    session.ensure_root()
    node = session.node(node_id)
    p = node.params
    if sensitivity is None:
        sensitivity = p.retouch.blemish_removal or SENSITIVITY
    body = p.retouch.blemish_body if body is None else body
    if not session.faces():
        raise TaskError("no face found (compute_masks with models: true downloads the face "
                        "detector): point at single spots with a plan's `heal` instead")
    found = _find(session, p, sensitivity, body)
    if not found:
        raise TaskError(f"no spots found on the faces at sensitivity {sensitivity:g}")
    now = [hs.points[0] for hs in p.heal if hs.by in ("blemish", "ai")]
    left = left_alone(session, node.id)
    for f in found:
        f["healed"] = at_points(f["spot"], now)
        f["judged"] = f["healed"] or at_points(f["spot"], left or [])
    fresh = [f for f in found if not f["judged"]]
    if left is not None and fresh:  # a later round: only what nobody has judged yet
        found = fresh
    found.sort(key=lambda f: (not f["sure"], -(f["b"].contrast or f["b"].score)))
    shown = found[:PER_SHEET * MAX_SHEETS]
    cands = [Candidate(n=i + 1, x=round(f["spot"].points[0][0], 4),
                       y=round(f["spot"].points[0][1], 4), kind=f["b"].kind, face=f["b"].face,
                       contrast=None if f["b"].contrast is None else round(f["b"].contrast, 1),
                       sure=f["sure"], why=f["why"], healed=f["healed"], spot=f["spot"])
             for i, f in enumerate(shown)]
    return BlemishesRequest(
        candidates=cands, waiting=sum(f["sure"] for f in found[len(shown):]),
        sensitivity=sensitivity, body=body, prompt=prompt,
        sheets=session.spot_sheets(node.id, [c.spot for c in cands], TILE, COLUMNS, PER_SHEET))


# ---- the choice as a state of the edit --------------------------------------------------

def _changed(session, node, req: BlemishesRequest, pick: BlemishesPick):
    """(params, points left alone) of `node` with the picked spots healed."""
    from lumora.ai.session.repair_checks import at_points, left_alone

    chosen = set(pick.heal)
    shown = [c.spot.points[0] for c in req.candidates]
    heal = [hs for hs in node.params.heal
            if hs.by not in ("blemish", "ai") or not at_points(hs, shown)]
    heal += [c.spot for c in req.candidates if c.n in chosen]
    moles = [c for c in req.candidates if c.kind == "mole"]
    r = node.params.retouch
    mole_heal = [q for q in r.mole_heal
                 if not any(at_points(c.spot, [q]) for c in moles)]
    mole_heal += [c.spot.points[0] for c in moles if c.n in chosen and not c.sure]
    params = node.params.model_copy(update={
        "heal": heal, "retouch": r.model_copy(update={
            "blemish_removal": req.sensitivity, "blemish_body": req.body,
            "mole_heal": mole_heal})})
    healed = [c.spot for c in req.candidates if c.n in chosen]
    left = [q for q in left_alone(session, node.id) or []
            if not any(at_points(hs, [q]) for hs in healed)]
    left += [c.spot.points[0] for c in req.candidates if c.n not in chosen]
    return type(node.params).model_validate(params.model_dump()), left


def _check_locks(session, before, after) -> None:
    from lumora.ai.plan import lock_violations

    bad = lock_violations(before, after, session.state.locks)
    if bad:
        raise TaskError("the photographer locked " + ", ".join(bad)
                        + "; spots cannot be picked until it is unlocked")


def record(session, node_id: str, req: BlemishesRequest, pick: BlemishesPick, by: str,
           extra: dict[str, Any] | None = None):
    """Add the choice as a state after `node_id`. HEAD follows only when it was there."""
    with session.transaction():
        base = session.node(node_id)
        params, left = _changed(session, base, req, pick)
        _check_locks(session, base.params, params)
        head = session.state.head
        node = session.add_node(
            "ai", params=params, by=by, parent=base.id, label="blemishes", prompt=req.prompt,
            extra={"task": "blemishes", "left": left, "blemishes_waiting": req.waiting,
                   "reason": pick.reason, **(extra or {})})
        if head != base.id:
            session.state.head = head
    return node


def prepare_blemishes(image, prompt: str | None = None, sensitivity: float | None = None,
                      body: bool | None = None) -> Path:
    """Write a request folder that shows the spots of the current state to an external AI."""
    from lumora.ai import external
    from lumora.ai.session import EditSession

    s = EditSession.open(image)
    req = build_blemishes_request(s, None, sensitivity, body, prompt)
    node = s.node()
    _check_locks(s, node.params, _changed(s, node, req, BlemishesPick(heal=[]))[0])
    return external.prepare(BLEMISHES_TASK, req, s.dir_for(s.image) / "requests",
                            context={"image": str(s.image), "node": node.id})


def submit_blemishes(request_dir, answer, decided_by: str = "external") -> dict[str, Any]:
    """Heal the picked spots as a state after the one the request showed (a branch when the
    edit moved on meanwhile)."""
    from lumora.ai import external
    from lumora.ai.session import EditSession

    task, req, pick, ctx = external.submit(Path(request_dir), answer)
    if task.name != BLEMISHES_TASK.name:
        raise TaskError(f"{request_dir} is a '{task.name}' request, not a blemishes request")
    s = EditSession.open(ctx["image"])
    name = Path(request_dir).name
    if any(n.extra.get("request") == name for n in s.state.nodes.values()):
        raise TaskError(f"request {name} was already answered; prepare a new one")
    branched = s.state.head != ctx["node"]
    node = record(s, ctx["node"], req, pick, decided_by, {"request": name})
    todo = []
    if req.waiting:
        todo.append(f"prepare_blemishes again: {req.waiting} more spots wait to be looked at")
    if pick.heal:
        todo.append("edit_face_closeups with view 'heals': look at every heal; a bad one goes "
                    "in retouch.heal_skip")
    return {"image": str(s.image), "node": node.id, "head": s.state.head, "branched": branched,
            "decided_by": decided_by, "healed": len(set(pick.heal)),
            "left": len(req.candidates) - len(set(pick.heal)), "waiting": req.waiting,
            "warnings": node.warnings, "next": todo}


def pick_with(session, node_id: str, chain):
    """Let built-in providers pick on a state, the rule when none can. Returns (state,
    attempts)."""
    from lumora.ai.task import run_task

    req = build_blemishes_request(session, node_id)
    res = run_task(BLEMISHES_TASK, req, chain)
    return record(session, node_id, req, res.output, res.provider), res.attempts
