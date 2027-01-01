"""One turn of an AI: what it is shown, how its answer becomes states, and how good they are.

`Turns` is the part of `EditSession` that prepares a request, checks the answer against the
locks and guards, and measures the result.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from lumora.ai import external
from lumora.ai.answer import EDIT, Answer
from lumora.ai.plan import (
    Finish,
    apply_stages,
    changed_paths,
    drop_light,
    flatten,
    lock_violations,
)
from lumora.ai.request import Turn, build_request
from lumora.ai.session.history import Node, NodeKind, _mutation
from lumora.ai.session.taste import read_taste
from lumora.ai.session.views import CHECK_SIDE, PREVIEW_SIDE
from lumora.ai.task import TaskError, run_task
from lumora.core.frames import downscale
from lumora.core.params import (
    EditParams,
    EffectsParams,
    GeometryParams,
)

IMPROVE_PROMPT = ("Look at the current state critically and improve it (or keep it if it is "
                  "already good).")


def _seen_masks(masks: dict[str, np.ndarray], g) -> dict[str, np.ndarray]:
    """`masks` of the photo's own frame without what the framing `g` leaves out."""
    import cv2

    from lumora.single.lens import source_points

    seen: dict[tuple[int, int], np.ndarray] = {}
    out = {}
    for name, m in masks.items():
        h, w = m.shape[:2]
        if (h, w) not in seen:
            corners = source_points([(0, 0), (1, 0), (1, 1), (0, 1)], g, w, h) * (w, h)
            area = np.zeros((h, w), np.float32)
            cv2.fillConvexPoly(area, np.round(corners).astype(np.int32), 1.0)
            seen[h, w] = area
        out[name] = np.asarray(m, np.float32) * seen[h, w]
    return out


def _without_grain(p: EditParams) -> EditParams:
    """`p` without the grain it asks for: a wanted look, not damage to warn about."""
    return p.model_copy(update={"film": p.film.model_copy(update={"grain": 0.0}),
                                "effects": p.effects.model_copy(update={"grain": 0.0})})


class Turns:
    """AI turns for `EditSession`, on its photo, states and pictures."""

    def _describe_step(self, n: Node) -> str:
        who = "photographer (by hand)" if n.kind == "user" else n.by
        head = f"{n.id} [{who}]"
        if n.kind == "user":
            parent = self.node(n.parent).params if n.parent else EditParams()
            a, b = flatten(parent.model_dump(mode="json")), flatten(n.params.model_dump(
                mode="json"))
            diffs = [f"{k} {a.get(k)!r} -> {b.get(k)!r}" for k in n.changed[:8]]
            return f"{head} changed " + "; ".join(diffs)
        what = n.label or (n.plan.intent if n.plan else "")
        prompt = f' asked "{n.prompt}"' if n.prompt else ""
        return f"{head}{prompt}: {n.kind} {what}".rstrip(": ")

    def _request(self, node: Node, prompt: str | None, kind: str, n_variants: int,
                 genre_hint: str | None, max_side: int, finish: str | None = None):
        path = [self._describe_step(n) for n in self.path(node.id)[1:]]
        feedback = list(self.state.feedback)
        pc = self.state.pending_clarify
        if pc and prompt:
            feedback.append(f'You asked "{pc["question"]}" (options {pc["options"]}); the '
                            f'photographer answered: "{prompt}"')
        mode = "prompt" if prompt else ("auto" if node.parent is None else "refine")
        if mode == "refine":  # no prompt on an edited state: ask for a critical look
            mode, prompt = "prompt", IMPROVE_PROMPT
        fr = self.frame()
        root = self.ensure_root()
        return build_request(
            fr.data, node.params, mode, prompt, masks=self.masks(), meta=fr.exif,
            taste=self._taste(),
            habits=self.habits(node.id, finish, genre_hint),
            scene_habits=self.scene_habits(node.id, finish, genre_hint),
            history=[Turn(n.prompt, n.plan.intent if n.plan else "")
                     for n in self.path(node.id) if n.kind in ("ai", "variant")],
            genre_hint=genre_hint, guidance=self._guidance(genre_hint), max_side=max_side,
            base=root.params if node.id != root.id else None,
            request_kind=kind, n_variants=n_variants, locks=list(self.state.locks),
            path=path, feedback=feedback, finish=finish or self.finish(node.id),
            light_design=self.light_design(node.id))

    def finish(self, node_id: str | None = None) -> str:
        """How this state is finished: "natural" keeps the photo's own look, "crafted"
        rebuilds its light. Chosen per turn, inherited by later states of the branch."""
        if not (node_id or self.state.head):
            return "natural"
        return next((n.extra["finish"] for n in reversed(self.path(node_id))
                     if "finish" in n.extra), "natural")

    def light_design(self, node_id: str | None = None) -> dict[str, Any] | None:
        """The newest light design on the way to this state."""
        return next((n.plan.light_design.model_dump() for n in reversed(self.path(node_id))
                     if n.plan and n.plan.light_design), None)

    def _scene(self, node_id: str | None, hint: str | None) -> str | None:
        """The learned kind of scene this photo was said to be: by the person's hint, else by
        the newest plan."""
        from lumora.ai import habits

        kind = "portrait" if self.faces() else "landscape"
        path = self.path(node_id) if (node_id or self.state.head) else []
        said = hint or next((n.plan.scene.genre for n in reversed(path) if n.plan), None)
        return said if said and habits.load(kind, said) else None

    def scene_habits(self, node_id: str | None = None, finish: str | None = None,
                     genre_hint: str | None = None) -> str:
        """How the photographer finished each named kind of scene, for the AI to pick the one
        this photo is; "" once it is known, and for a crafted finish."""
        from lumora.ai import habits

        if (not habits.profile_path().exists() or self._scene(node_id, genre_hint)
                or (finish or self.finish(node_id)) == "crafted"):
            return ""
        return habits.describe_scenes("portrait" if self.faces() else "landscape")

    def habits(self, node_id: str | None = None, finish: str | None = None,
               genre_hint: str | None = None) -> list[dict[str, Any]]:
        """What the photographer's finished photos have in common (lumora.ai.habits): those
        of this kind of scene, or all when the scene is not a learned one. Each has `now`, the
        same measure of this state. Empty for a crafted finish, which is meant to leave the
        usual behind."""
        from lumora.ai import habits

        if not habits.profile_path().exists() or (finish or self.finish(node_id)) == "crafted":
            return []
        found = habits.load("portrait" if self.faces() else "landscape",
                            self._scene(node_id, genre_hint))
        if not found:
            return []
        params = self.node(node_id).params if (node_id or self.state.head) \
            else self.ensure_root().params
        now = habits.difference(self.start_view(params, 384), self.display(params, 384))
        return [{**asdict(h), "now": now[h.name]} for h in found]

    def _taste(self) -> str:
        return read_taste(self.image.parent)

    def set_guide(self, ids: list[str]) -> list[str]:
        """Remember the guide fragments chosen for this photo; later turns reuse them."""
        from lumora import playbooks

        frags, _ = playbooks.load(self.image.parent)
        playbooks.compose(frags, ids)  # unknown ids raise here, before anything is saved
        with self.transaction():
            self.state.guide = list(ids)
        return self.state.guide

    def _guidance(self, genre_hint: str | None) -> list[str]:
        """Grading hints and pitfalls of the chosen fragments (or of the fragments a genre
        hint names), capped so they stay a few hundred tokens."""
        from lumora import playbooks

        frags, _ = playbooks.load(self.image.parent)
        ids = self.state.guide or (playbooks.lookup(frags, genre_hint)["ids"]
                                   if genre_hint else [])
        if not ids:
            return []
        return playbooks.grading_hints(playbooks.compose(frags, ids))

    def prepare(self, prompt: str | None = None, kind: Literal["edit", "variants"] = "edit",
                from_node: str | None = None, n_variants: int = 3,
                genre_hint: str | None = None, max_side: int | None = None,
                finish: Finish | None = None) -> Path:
        """Write a request folder for an external AI, bound to `from_node` (default: head).

        finish: "natural" or "crafted"; default: as the state it continues from.
        max_side: preview size; default PREVIEW_SIDE for the first look at a photo and
        CHECK_SIDE after that. The request's images are the state's cached previews, byte
        for byte, so a client that already showed one (e.g. after submit_edit) can skip it
        (issue #72)."""
        root = self.ensure_root()
        node = self.node(from_node)
        side = max_side or (PREVIEW_SIDE if node.id == root.id else CHECK_SIDE)
        req = self._request(node, prompt, kind, n_variants, genre_hint, side, finish)
        d = external.prepare(EDIT, req, self.dir_for(self.image) / "requests", context={
            "image": str(self.image), "node": node.id, "head": self.state.head})
        # the starting point at full preview size: the same file as the first look
        for name, nid, sz in (("image_0.jpg", node.id, side),
                              ("image_1.jpg", root.id, PREVIEW_SIDE)):
            if (d / name).is_file():
                (d / name).write_bytes(self.preview(nid, sz).read_bytes())
        return d

    def submit(self, request_dir: Path | str, answer: str | dict, by: str = "external",
               strength: float = 1.0, previews: bool = True) -> dict[str, Any]:
        """Validate an AI's answer for a request and add its states to the tree.

        The new states are children of the node the request was prepared from. If the
        photographer changed the edit after the request was prepared (HEAD moved), the
        answer still lands there as a branch (`branched` true, with a warning), the locks as
        they are now apply, and HEAD stays on the photographer's state. A request is answered
        once: a second answer to the same request is refused (prepare a new one).
        """
        name = Path(request_dir).name
        done = [n.id for n in self.state.nodes.values() if n.extra.get("request") == name]
        if done:
            raise TaskError(f"request {name} was already answered (state {done[0]}); "
                            "prepare a new request for another turn")
        task, req, ans, ctx = external.submit(Path(request_dir), answer)
        if task.name == "grading":  # a v1 request folder: bare plan
            ans = Answer(plan=ans)
        elif task.name != "edit":
            raise TaskError(f"{request_dir} is a '{task.name}' request, not an edit request")
        if Path(ctx["image"]).resolve() != self.image:
            raise TaskError(f"{request_dir} belongs to {ctx['image']}, not {self.image}")
        base = ctx.get("node") or self.ensure_root().id
        prompt = req.prompt if req.mode == "prompt" and req.prompt != IMPROVE_PROMPT else None
        stale = ctx.get("head") is not None and ctx["head"] != self.state.head
        res = self._apply_answer(ans, base, by, prompt, strength, extra={"request": name},
                                 keep_head=stale, finish=getattr(req, "finish", None))
        if stale and res["nodes"]:
            res["warnings"].insert(0, (
                f"the edit changed after this request was prepared (HEAD is now "
                f"{self.state.head}); the answer was added as a branch from {base} and HEAD "
                f"stays where it is. `checkout {res['nodes'][-1]['id']}` to switch to it."))
        return self._with_previews(res, previews)

    def run(self, prompt: str | None = None, kind: Literal["edit", "variants"] = "edit",
            providers=None, allow_remote: bool | None = None, from_node: str | None = None,
            strength: float = 1.0, previews: bool = True,
            finish: Finish | None = None) -> dict[str, Any]:
        """Headless turn: ask the built-in provider chain (rules as fallback).

        providers=None uses the configured chain for this photo's folder (lumora.ai.config);
        allow_remote=None follows the configuration.
        """
        from lumora.ai.providers import build_chain

        self.ensure_root()
        node = self.node(from_node)
        req = self._request(node, prompt, kind, 3, None, 1024, finish)

        def chain(task: str):
            return build_chain(providers, allow_remote, folder=self.image.parent, task=task)

        r = run_task(EDIT, req, chain(EDIT.name))
        attempts = [a.__dict__ for a in r.attempts]
        res = self._apply_answer(r.output, node.id, r.provider, prompt, strength,
                                 extra={"attempts": attempts}, skip_noop=r.provider == "rule",
                                 finish=req.finish)
        res["attempts"] = attempts
        res["warnings"] = [f"{a['provider']} failed ({a['error']}); used {r.provider}"
                           for a in attempts if not a["ok"]] + res.get("warnings", [])
        if kind == "edit":
            self._pick_blemishes(res, chain)
        return self._with_previews(res, previews)

    def _pick_blemishes(self, res: dict[str, Any], chain) -> None:
        """Ask the built-in providers which blemishes of their new state to heal, when it
        left some waiting. The choice is a state of its own, and HEAD."""
        if not res["nodes"] or not self.node(res["head"]).extra.get("blemishes_waiting"):
            return
        from lumora.ai.blemishes import pick_with
        from lumora.ai.session.repair_checks import PICK_FIRST

        node, attempts = pick_with(self, res["head"], chain("blemishes"))
        res["warnings"] = [w for w in res["warnings"] if PICK_FIRST not in w] + [
            f"blemishes: {a.provider} failed ({a.error})" for a in attempts if not a.ok
        ] + node.warnings
        res["nodes"].append(node.summary())
        res["head"] = node.id
        kind, new, _, base = res["_previews"]
        res["_previews"] = (kind, [*new, node.id], [node.id], base)

    @_mutation
    def _apply_answer(self, ans: Answer, base_id: str, by: str, prompt: str | None,
                      strength: float, extra: dict[str, Any] | None = None,
                      keep_head: bool = False, skip_noop: bool = False,
                      finish: str | None = None) -> dict[str, Any]:
        """Add an answer's states under `base_id`. Refuses changes to fields locked now
        (a request may predate a lock). keep_head leaves HEAD where it is (a stale request);
        skip_noop adds no state for an answer that changes nothing (the rule fallback)."""
        base = self.node(base_id)
        res: dict[str, Any] = {"kind": ans.kind, "message": ans.message,
                               "suggestions": ans.suggestions,
                               "branched": self.state.head != base_id, "nodes": [],
                               "images": [], "warnings": []}
        extra = dict(extra or {})
        if strength != 1.0:
            extra["strength"] = strength
        if ans.kind == "clarify":
            self.state.pending_clarify = {**ans.clarify.model_dump(), "node": base_id}
            res["clarify"] = ans.clarify.model_dump()
            res["head"] = self.state.head
            return res
        finish = finish or self.finish(base.id)
        mark = {"finish": finish} if finish != self.finish(base.id) else {}
        planned = []
        for label, plan in ans.plans():
            plan, notes = drop_light(plan) if finish != "crafted" else (plan, [])
            stages = apply_stages(base.params, plan, set(self.masks()), strength)
            stages[-1][2].extend(notes)
            planned.append((label, plan, stages))
        for _, _, stages in planned:
            bad = lock_violations(base.params, stages[-1][1], self.state.locks)
            if bad:
                raise TaskError("the plan changes locked fields " + ", ".join(bad) + "; the "
                                "photographer locked " + ", ".join(self.state.locks) + ". "
                                "Leave them as they are.")
        planned, clamped = self._guard_colour(base.params, planned)
        planned, light = self._guard_light(base.params, planned)
        clamped = clamped + light + self._luminance_reports(base.params, planned)
        if clamped:
            res["clamped"] = clamped
        self.state.pending_clarify = None
        if skip_noop and not mark and all(not changed_paths(base.params, st[-1][1])
                             for _, _, st in planned):
            res["head"] = self.state.head
            res["warnings"] = ["the answer changes nothing; no new state was added"] + [
                w for _, _, st in planned for _, _, ws in st for w in ws]
            return res
        self.state.pending_clarify = None
        turn = self._next_turn()
        new: list[Node] = []
        for label, plan, stages in planned:
            parent = base
            staged = len(stages) > 1
            for i, (name, params, warnings) in enumerate(stages):
                last = i == len(stages) - 1
                kind: NodeKind = "variant" if label else ("ai" if last else "stage")
                node = self._add(Node(
                    id="", parent=parent.id, kind=kind, by=by, at=datetime.now(),
                    params=params, turn=turn, prompt=prompt, plan=plan, base=base.id,
                    stage=i + 1 if staged else None,
                    label=label if (label and last) else (name or label),
                    message=ans.message if last else "",
                    suggestions=ans.suggestions if last else [], warnings=warnings,
                    extra={**(extra if last else {}), **mark}))
                new.append(node)
                parent = node
        finals = [n for n in new if n.kind in ("ai", "variant")]
        if not keep_head:
            self.state.head = finals[0].id
        res["nodes"] = [n.summary() for n in new]
        res["head"] = self.state.head
        res["warnings"] = [w for n in new for w in n.warnings]
        res["_previews"] = (ans.kind, [n.id for n in new], [n.id for n in finals], base.id)
        return res

    def _guard_light(self, before: EditParams, planned: list) -> tuple[list, list]:
        """Drop dodges on the shadow side of a face (lumora.ai.light_guard, #154)."""
        from lumora.ai.color_guard import GUARD_SIDE
        from lumora.ai.light_guard import guard_dodge_burn

        if not any(d.side != "both" and d.ev > 0 for _, _, st in planned
                   for d in st[-1][1].retouch.dodge_burn):
            return planned, []
        from lumora.core.color import srgb_to_work
        from lumora.core.image import srgb_to_linear
        from lumora.single.portrait_tone import measure_portrait_tone

        lin = srgb_to_work(srgb_to_linear(self.display(before, GUARD_SIDE)))
        metrics = measure_portrait_tone(lin, self.masks())
        out, reports = [], []
        for label, plan, stages in planned:
            name, params, warnings = stages[-1]
            kept, rep = guard_dodge_burn(params, metrics, self.state.locks)
            if rep is not None:
                warnings = [*warnings, "clamped " + ", ".join(rep["fields"]) + ": "
                            + rep["reason"]]
                stages = [*stages[:-1], (name, kept, warnings)]
                reports.append({"variant": label or None, **rep})
            out.append((label, plan, stages))
        return out, reports

    def _luminance_reports(self, before: EditParams, planned: list) -> list:
        """Highlight clipping caused by tone changes, reported apart from colour (#182)."""
        from lumora.ai.color_guard import GUARD_SIDE, luminance_clipping, tone_changes

        reports = []
        for label, _plan, stages in planned:
            name, params, warnings = stages[-1]
            if not tone_changes(before, params):
                continue
            rep = luminance_clipping(before, params, lambda p: self.display(p, GUARD_SIDE))
            if rep is not None:
                warnings.append(rep["reason"])
                reports.append({"variant": label or None, **rep})
        return reports

    def _guard_colour(self, before: EditParams, planned: list) -> tuple[list, list]:
        """Scale back raised saturation that clips colours (lumora.ai.color_guard)."""
        from lumora.ai.color_guard import GUARD_SIDE, guard_saturation, raised_saturation

        if not any(raised_saturation(before, st[-1][1], self.state.locks)
                   for _, _, st in planned):
            return planned, []
        out, reports = [], []
        for label, plan, stages in planned:
            name, params, warnings = stages[-1]
            kept, rep = guard_saturation(before, params,
                                         lambda p: self.display(p, GUARD_SIDE),
                                         self.state.locks)
            if rep is not None:
                warnings = [*warnings, "clamped " + ", ".join(rep["fields"]) + ": "
                            + rep["reason"]]
                stages = [*stages[:-1], (name, kept, warnings)]
                reports.append({"variant": label or None, **rep})
            out.append((label, plan, stages))
        return out, reports

    def _with_previews(self, res: dict[str, Any], previews: bool) -> dict[str, Any]:
        """Render previews after the state is saved (outside the lock)."""
        info = res.pop("_previews", None)
        if previews and info:
            kind, new, finals, base = info
            if kind == "variants":
                res["images"] = [str(self.contact_sheet(finals))]
            else:
                # a small look at each new state (#72); full-size previews stay paths
                res["preview_paths"] = [str(self.preview(n)) for n in new]
                res["images"] = [str(self.preview(n, CHECK_SIDE)) for n in new]
                res["compare"] = str(self.compare(finals[0], base))
            res.update(self.measure(finals[0], base))
        return res

    def measure(self, node_id: str | None = None, against: str | None = None
                ) -> dict[str, Any]:
        """{"metrics", "checks"} of a state (lumora.ai.checks): tone (with the change from
        `against`, default its parent), remaining horizon tilt and frame lost to geometry.
        Measured on a small render; what it misses shows in the close looks of the review."""
        from lumora.ai.artifacts import SIDE, artifact_metrics
        from lumora.ai.checks import (
            ANALYSIS_SIDE,
            LOOK_CHECKS,
            bird_checks,
            blown_patch_metrics,
            camera_metrics,
            geometry_metrics,
            measure,
            tone_metrics,
        )
        from lumora.ai.speckle import speckle_metrics
        from lumora.core.raw import is_raw

        n = self.node(node_id)
        ref = against or n.parent
        disp = self.display(n.params, ANALYSIS_SIDE)
        parent = self.display(self.node(ref).params, ANALYSIS_SIDE) if ref else None
        g = n.params.geometry
        fr = self.frame().data
        cam = self.camera_view(ANALYSIS_SIDE)
        bird = bird_checks(disp, self.masks(), g) if self.birds() else {}
        colour: dict[str, Any] = {}
        damage = {} if n.parent is None else artifact_metrics(
            self.start_view(n.params, SIDE), self.display(_without_grain(n.params), SIDE))
        if n.parent is not None:
            start = self.start_view(n.params, ANALYSIS_SIDE)
            damage = {**damage, **blown_patch_metrics(disp, start)}
            colour = self.colour_check(n.params, disp, start)
        portrait: dict[str, Any] = {}
        masks = self.masks()
        if n.parent is not None and masks and "face" in masks:
            from lumora.single.portrait_tone import portrait_kept

            # what the edit keeps of the features and the face's modelling against the
            # photo (yi 2026-12-28): the pair of every "smoother" number
            # masks and places are in the photo's own frame, so a cropped or turned state
            # is measured there too, on the part of the face its frame shows
            own = n.params
            if g != GeometryParams():
                masks = _seen_masks(masks, g)
                own = own.model_copy(update={"geometry": GeometryParams(),
                                             "effects": EffectsParams()})
            portrait = portrait_kept(self.start_view(own, SIDE),
                                     self.display(own, SIDE), masks,
                                     [(a.x, a.y, a.radius)
                                      for a in n.params.retouch.skin_rebuild])
        if n.params.local:
            damage = {**damage, **speckle_metrics(fr, n.params, self.masks_for(n.params),
                                                  self.frame().exif)}
        skip = LOOK_CHECKS if self.finish(n.id) == "crafted" else frozenset()
        light = next((h for h in self.habits(n.id) if h["name"] == "light"), None)
        if light and light["value"] < 0 and light["now"] > light["low"] - 0.3:
            skip = skip | {"darker_by"}  # as dark as this photographer's photos usually are
        return measure(skip, tone=tone_metrics(disp, parent),
                       geometry=geometry_metrics(disp, g.rotate_deg, g.crop, fr.shape[:2],
                                                 (g.perspective_v, g.perspective_h),
                                                 self._photo_level()),
                       camera=camera_metrics(disp, cam, raw=is_raw(self.image),
                                             subject=self._subject(g))
                       if cam is not None else {},
                       artifacts=damage, colour=colour, bird=bird, portrait=portrait)

    def colour_check(self, params: EditParams, display: np.ndarray, start: np.ndarray
                ) -> dict[str, Any]:
        """How far the colour went from the photo, and which sections pushed it when far."""
        from lumora.ai.checks import run_checks
        from lumora.ai.colour_checks import SIDE, colour_causes, colour_metrics
        from lumora.core.params import GeometryParams
        from lumora.single.lens import apply_geometry

        sky = self.masks().get("sky")
        if sky is not None:
            sky = downscale(np.repeat(np.asarray(sky, np.float32)[..., None], 3, 2), SIDE)
            if params.geometry != GeometryParams():
                sky = apply_geometry(sky, params.geometry)
            sky = sky[..., 0]
        m = colour_metrics(display, start, sky)
        if run_checks(m):
            m["pushed_by"] = colour_causes(lambda p: self.display(p, SIDE), params, start)
        return m

    def start_view(self, params: EditParams, max_side: int) -> np.ndarray:
        """Where the edit started (the root state), in the framing of `params`: what damage
        is measured against."""
        root = self.ensure_root().params
        return self.display(root.model_copy(update={
            "geometry": params.geometry, "lens": params.lens, "heal": params.heal,
            "scripted": params.scripted}), max_side)

    def apply_plan_answer(self, answer: Answer, node_id: str, by: str, prompt: str | None,
                          extra: dict[str, Any]) -> dict[str, Any]:
        """Add the states of a plan another task decided, with every guard and lock."""
        stale = self.state.head != node_id
        res = self._apply_answer(answer, node_id, by, prompt, 1.0, extra=extra, keep_head=stale,
                                 skip_noop=True)
        return self._with_previews(res, True)
