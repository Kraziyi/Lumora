"""How much purple and green edge fringing to take out (issue #127).

Lumora measures the fringes along high-contrast edges (lumora.single.defringe); the model
looks at the worst places at full detail and decides the amounts, or limits the correction to
a mask when purple flowers or thin green stems are in the way. Rule fallback: amounts from the
measurement, nothing below what one can see. The answer reaches only the defringe fields of
`LensParams`; fields the user set by hand stay locked.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.core.params import EditParams

LOCKABLE = ("defringe_purple", "defringe_green")
# share of edges and chroma from which the rule acts; sunlit leaves have thin green edges of
# their own (up to 6 % in ordinary photos), so green needs far more evidence
RULE_MIN = {"purple": (1.0, 14.0), "green": (10.0, 20.0)}
CROP_PX = 200  # source pixels per side of a close look
CROP_SHOWN = 480


class FringingRequest(BaseModel):
    measured: dict[str, Any] = Field(..., description="lumora.single.defringe.measure_fringing")
    current: dict[str, float] = {"purple": 0.0, "green": 0.0}
    masks: list[str] = Field([], description="Named masks the correction can be limited to")
    locked: list[str] = Field([], description="Amounts the user set by hand")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class FringingPlan(BaseModel):
    purple: float | None = Field(None, ge=0, le=1, description="0 = off, null = keep")
    green: float | None = Field(None, ge=0, le=1, description="0 = off, null = keep")
    mask: str | None = Field(None, description="One of `masks`; null = whole photo")
    reason: str = ""


SYSTEM = """You decide whether colour fringes along the edges of a photo need removing.
Image 0 is the photo. The following images are close looks (enlarged) at the places with the
most fringe colour, purple first, then green.
measured.purple / measured.green: edge_pct (share of strong edges with a visible fringe),
chroma (how strong the colour is; 10 is faint, 40 is glaring), worst (centres, 0..1).
current: the amounts now. locked: amounts the user set by hand; answer null for them.
A fringe is a thin purple, magenta or green line beside a bright edge: branches against the
sky, white feathers, roofs, lamps. It is not: a purple flower, a green stem or leaf edge,
coloured light at night, violet dusk light on ridges.
Decide purple and green, 0..1 of the fringe colour to remove: 0 when the close looks show no
fringe, 0.5-0.8 for most, up to 1 when it glares. The correction keeps lightness and spares
areas wider than a fringe. mask: limit it to one of `masks` when real purple or green detail
elsewhere would lose colour, else null.
Answer with one JSON object only:
{"purple": float | null, "green": float | null, "mask": str | null, "reason": str}"""


class FringingTask(AITask[FringingRequest, FringingPlan]):
    name = "defringe"
    output = FringingPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: FringingRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(mode="json", exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: FringingRequest, out: FringingPlan) -> None:
        for name in ("purple", "green"):
            v = getattr(out, name)
            if f"defringe_{name}" in req.locked and v is not None and \
                    abs(v - req.current.get(name, 0.0)) > 1e-6:
                raise TaskError(f"{name} is locked by the user; answer null")
        if out.mask is not None and out.mask not in req.masks:
            raise TaskError(f"no mask {out.mask!r}; use one of {req.masks} or null")

    def fallback(self, req: FringingRequest) -> FringingPlan:
        found: dict[str, float] = {}
        for name in ("purple", "green"):
            m = req.measured.get(name, {})
            if (f"defringe_{name}" not in req.locked and m.get("edge_pct", 0) >= RULE_MIN[name][0]
                    and m.get("chroma", 0) >= RULE_MIN[name][1]):
                found[name] = round(min(0.9, 0.4 + m["chroma"] / 60), 2)
        if not found:
            return FringingPlan(reason="rule: no visible fringes measured; keep as is")
        return FringingPlan(**found, reason="rule: " + ", ".join(
            f"{n} fringes on {req.measured[n]['edge_pct']:.1f} % of strong edges "
            f"(chroma {req.measured[n]['chroma']:.0f})" for n in found))

    def dump(self, req: FringingRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> FringingRequest:
        return FringingRequest.model_validate({**data, "thumbnails": images})


FRINGING_TASK = register_task(FringingTask())


def _close_look(img: np.ndarray, centre: tuple[float, float]) -> bytes:
    import cv2

    from lumora.core.frames import encode_jpeg
    from lumora.core.io import to_display

    h, w = img.shape[:2]
    side = min(CROP_PX, h, w)
    x0 = int(np.clip(centre[0] * w - side / 2, 0, w - side))
    y0 = int(np.clip(centre[1] * h - side / 2, 0, h - side))
    part = np.ascontiguousarray(img[y0:y0 + side, x0:x0 + side])
    disp = np.asarray(to_display(part), np.float32)
    return encode_jpeg(cv2.resize(disp, (CROP_SHOWN, CROP_SHOWN), interpolation=cv2.INTER_CUBIC))


def build_fringing_request(img: np.ndarray, params: EditParams | None = None,
                           locked: list[str] | None = None, masks: list[str] | None = None,
                           prompt: str | None = None) -> FringingRequest:
    """img: the photo after lens correction, at the best resolution at hand."""
    from lumora.core.frames import thumbnail_jpeg
    from lumora.single.defringe import measure_fringing

    lens = (params or EditParams()).lens
    m = measure_fringing(img, lens)
    looks = [c for name, n in (("purple", 2), ("green", 1)) for c in m[name]["worst"][:n]]
    return FringingRequest(
        measured=m, current={"purple": lens.defringe_purple, "green": lens.defringe_green},
        masks=sorted(masks or []), locked=sorted(set(locked or [])), prompt=prompt,
        thumbnails=[thumbnail_jpeg(img)] + [_close_look(img, c) for c in looks])


def apply_fringing(params: EditParams, plan: FringingPlan, locked: list[str]) -> EditParams:
    upd: dict[str, Any] = {
        f"defringe_{n}": float(v) for n in ("purple", "green")
        if (v := getattr(plan, n)) is not None and f"defringe_{n}" not in locked}
    if upd:
        upd["defringe_mask"] = plan.mask
    return params.model_copy(update={"lens": params.lens.model_copy(update=upd)})


# ---- edit session ---------------------------------------------------------------------------

def _locked(session) -> list[str]:
    from lumora.ai.plan import is_locked

    return [f for f in LOCKABLE if is_locked(f"lens.{f}", session.state.locks)]


def _build(session, head, prompt: str | None) -> FringingRequest:
    from lumora.single.lens import apply_lens

    return build_fringing_request(apply_lens(session.frame().data, head.params.lens),
                                  head.params, _locked(session), list(session.masks()), prompt)


def _record(session, base_id: str, plan: FringingPlan, by: str, prompt: str | None,
            locked: list[str], out) -> dict[str, Any]:
    params = apply_fringing(session.node(base_id).params, plan, locked)
    node = session.add_node("ai", params=params, by=by, parent=base_id, label="defringe",
                            prompt=prompt, extra={"task": "defringe", "locked": locked,
                                                  "plan": plan.model_dump(mode="json")})
    res = {"image": str(session.image), "node": node.id, "decided_by": by,
           "purple": params.lens.defringe_purple, "green": params.lens.defringe_green,
           "mask": params.lens.defringe_mask, "reason": plan.reason}
    if out:
        res["output"] = str(session.render(out, node.id))
    return res


def prepare_defringe(image, prompt: str | None = None) -> Path:
    from lumora.ai import external
    from lumora.ai.session import EditSession

    s = EditSession.open(image)
    head = s._ensure_root() and s.node()
    return external.prepare(FRINGING_TASK, _build(s, head, prompt),
                            s.dir_for(s.image) / "requests",
                            context={"image": str(s.image), "node": head.id})


def submit_defringe(request_dir, answer, decided_by: str = "external", out=None
                    ) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.ai.session import EditSession

    task, req, plan, ctx = external.submit(Path(request_dir), answer)
    if task.name != FRINGING_TASK.name:
        raise TaskError(f"{request_dir} is a '{task.name}' request, not a defringe request")
    s = EditSession.open(ctx["image"])
    branched = s.state.head != ctx["node"]
    res = _record(s, ctx["node"], plan, decided_by, req.prompt,
                  sorted(set(req.locked) | set(_locked(s))), out)
    return {**res, "branched": branched}


def auto_defringe(image, prompt: str | None = None, provider: str | None = None,
                  plan: dict | None = None, decided_by: str = "external", out=None
                  ) -> dict[str, Any]:
    """Decide with a direct plan, a built-in provider chain, or the rule; record the state."""
    from lumora.ai.session import EditSession
    from lumora.ai.task import run_task

    s = EditSession.open(image)
    head = s._ensure_root() and s.node()
    req = _build(s, head, prompt)
    if plan is not None:
        p, by = FRINGING_TASK.parse(req, json.dumps(plan)), decided_by
    elif provider is not None:
        from lumora.ai.providers import build_chain

        got = run_task(FRINGING_TASK, req, build_chain(provider, folder=s.image.parent,
                                                          task=FRINGING_TASK.name))
        p, by = got.output, got.provider
    else:
        p, by = FRINGING_TASK.fallback(req), "rule"
    return {**_record(s, head.id, p, by, prompt, req.locked, out), "measured": req.measured}
