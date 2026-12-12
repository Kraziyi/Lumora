"""Edit sessions: a tree of states a person and an AI build together, one turn at a time.

Every state is an immutable `Node` holding complete `EditParams` (or, for multi-image
results, the merge record) plus who made it and why. `head` is the state the person is
looking at; new turns, manual tweaks and strength changes add children to it. Undo, redo and
checkout only move `head`, so nothing is ever lost and any state can be continued from.

    s = EditSession.open("IMG_001.ARW")
    req = s.prepare(prompt="cooler, Nordic winter")        # bound to the head node
    ... an AI reads the request folder and writes an answer (lumora.answer/2) ...
    s.submit(req, answer, by="claude-chat")                # new node(s) + previews
    s.tweak({"tone.exposure_ev": "+0.3"})                  # a person's change, auto-locked
    s.prepare(prompt="less purple in the sky", kind="edit")
    s.checkout("n2"); s.prepare(prompt="warmer instead")   # branch from an earlier state

Storage: `<photo folder>/.lumora/sessions/<file name>/session.json`, previews under
`nodes/<id>/`, request folders under `requests/`. Originals are never touched. A linear
history from `.lumora/edits/<file name>.json` (v1) is migrated on first open.
See docs/ai-contract.md.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from lumora.ai import external
from lumora.ai.answer import EDIT, Answer
from lumora.ai.plan import (
    EditPlan,
    apply_stages,
    changed_paths,
    flatten,
    is_locked,
)
from lumora.ai.request import Turn, build_request, downscale, encode_jpeg
from lumora.ai.task import TaskError, run_task
from lumora.core.params import EditParams

SESSION_VERSION = "lumora.session/1"
PREVIEW_SIDE = 1024
IMPROVE_PROMPT = ("Look at the current state critically and improve it (or keep it if it is "
                  "already good).")
NodeKind = Literal["root", "ai", "stage", "variant", "user", "strength", "merge"]


class Rating(BaseModel):
    good: bool | None = None
    note: str = ""


class Node(BaseModel):
    id: str
    parent: str | None = None
    kind: NodeKind
    by: str
    at: datetime
    params: EditParams
    turn: int | None = None
    prompt: str | None = None
    label: str = ""  # stage name, variant label or a summary of a manual change
    plan: EditPlan | None = None  # the turn's whole plan (variants: that variant's plan)
    stage: int | None = None  # how many stages of `plan` this node includes (1-based)
    base: str | None = None  # the node the turn started from
    message: str = ""
    suggestions: list[str] = []
    warnings: list[str] = []
    changed: list[str] = []  # fields that differ from the parent
    rating: Rating | None = None
    extra: dict[str, Any] = {}  # merge nodes: {tool, inputs, params, plan, outputs}

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "parent": self.parent, "kind": self.kind, "by": self.by,
                "turn": self.turn, "prompt": self.prompt, "label": self.label,
                "intent": self.plan.intent if self.plan else "", "message": self.message,
                "changed": self.changed[:20], "warnings": self.warnings,
                "rating": self.rating.model_dump() if self.rating else None}


class SessionState(BaseModel):
    version: str = SESSION_VERSION
    image: str
    nodes: dict[str, Node] = {}
    head: str | None = None
    locks: list[str] = []
    feedback: list[str] = []
    turns: int = 0
    next_id: int = 0
    pending_clarify: dict[str, Any] | None = None


def _parse_value(current: Any, value: Any) -> Any:
    """'+0.3' / '-0.2' are relative to the current number; anything else is absolute."""
    if isinstance(value, str) and value[:1] in "+-" and isinstance(current, (int, float)):
        try:
            return current + float(value)
        except ValueError:
            pass
    return value


def _set_path(d: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        if not isinstance(cur.get(k), dict):
            raise KeyError(path)
        cur = cur[k]
    if keys[-1] not in cur:
        raise KeyError(path)
    cur[keys[-1]] = _parse_value(cur[keys[-1]], value)


def _side_by_side(images: list[np.ndarray], gap: int = 8) -> np.ndarray:
    h = max(im.shape[0] for im in images)
    padded = [np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)), constant_values=1.0)
              for im in images]
    sep = np.ones((h, gap, 3), np.float32)
    parts: list[np.ndarray] = []
    for i, im in enumerate(padded):
        parts += ([sep] if i else []) + [im]
    return np.concatenate(parts, axis=1)


class EditSession:
    """A person and an AI editing one photo together. See the module docstring."""

    def __init__(self, image: Path, state: SessionState):
        self.image = image
        self.state = state
        self._frame = None

    # ---- storage ----------------------------------------------------------------------

    @staticmethod
    def dir_for(image: Path | str) -> Path:
        image = Path(image).resolve()
        return image.parent / ".lumora" / "sessions" / image.name

    @classmethod
    def open(cls, image: Path | str) -> EditSession:
        image = Path(image).resolve()
        p = cls.dir_for(image) / "session.json"
        if p.exists():
            return cls(image, SessionState.model_validate_json(p.read_text(encoding="utf-8")))
        s = cls(image, SessionState(image=str(image)))
        s._migrate_v1()
        return s

    def save(self) -> Path:
        p = self.dir_for(self.image) / "session.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(self.state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(p)
        return p

    def _migrate_v1(self) -> None:
        from lumora.ai.edit import EditHistory

        legacy = EditHistory.path_for(self.image)
        if not legacy.exists():
            return
        h = EditHistory.open(self.image)
        parent = self._add(Node(id="", kind="root", by="migrated", at=datetime.now(),
                                params=EditParams(), label="v1 history start"))
        for step in h.steps:
            parent = self._add(Node(
                id="", parent=parent.id, kind="ai" if step.plan else "user",
                by=step.decided_by, at=step.at, params=step.params, prompt=step.prompt,
                plan=step.plan, base=parent.id, warnings=step.warnings,
                turn=self._next_turn()))
        self.state.head = parent.id
        self.save()

    # ---- tree -------------------------------------------------------------------------

    def node(self, node_id: str | None = None) -> Node:
        node_id = node_id or self.state.head
        if node_id is None:
            raise KeyError("this photo has no edit yet")
        if node_id in self.state.nodes:
            return self.state.nodes[node_id]
        raise KeyError(f"no state '{node_id}' in this edit; see `lumora ai log`")

    @property
    def root(self) -> Node | None:
        return next((n for n in self.state.nodes.values() if n.parent is None), None)

    def current(self) -> EditParams:
        """Parameters of the head state (identity for a photo that was never edited)."""
        return self.node().params if self.state.head else EditParams()

    def path(self, node_id: str | None = None) -> list[Node]:
        out = []
        n: Node | None = self.node(node_id) if self.state.head or node_id else None
        while n is not None:
            out.append(n)
            n = self.state.nodes.get(n.parent) if n.parent else None
        return out[::-1]

    def children(self, node_id: str) -> list[Node]:
        return [n for n in self.state.nodes.values() if n.parent == node_id]

    def _next_turn(self) -> int:
        self.state.turns += 1
        return self.state.turns

    def _add(self, node: Node) -> Node:
        node.id = f"n{self.state.next_id}"
        self.state.next_id += 1
        if node.parent and not node.changed:
            node.changed = changed_paths(self.node(node.parent).params, node.params)
        self.state.nodes[node.id] = node
        return node

    def _ensure_root(self) -> Node:
        if self.root is not None:
            return self.root
        from lumora.single.grading import auto_tone, merge_auto_tone

        params = merge_auto_tone(EditParams(), auto_tone(self.frame().data))
        root = self._add(Node(id="", kind="root", by="rule", at=datetime.now(), params=params,
                              label="neutral start with per-image auto exposure"))
        self.state.head = root.id
        self.save()
        return root

    # ---- images -----------------------------------------------------------------------

    def frame(self):
        if self._frame is None:
            from lumora.core.raw import load

            self._frame = load(self.image, half_size=True)
        return self._frame

    def _display(self, params: EditParams, max_side: int) -> np.ndarray:
        from lumora.core.io import to_display
        from lumora.single.render import render

        fr = self.frame()
        small = downscale(np.asarray(fr.data, np.float32), max_side)
        return to_display(render(small, params, meta=fr.exif)).astype(np.float32)

    def _write(self, display: np.ndarray, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encode_jpeg(display, 90))
        return path

    def preview(self, node_id: str | None = None, max_side: int = PREVIEW_SIDE) -> Path:
        """sRGB JPEG preview of a state (cached; params are the truth, images are derived)."""
        self._ensure_root()
        n = self.node(node_id)
        p = self.dir_for(self.image) / "nodes" / n.id / f"preview_{max_side}.jpg"
        if not p.exists():
            self._write(self._display(n.params, max_side), p)
        return p

    def compare(self, a: str, b: str | None = None, max_side: int = PREVIEW_SIDE) -> Path:
        """Side-by-side image of state `a` (left) and `b` (right; default: a's parent)."""
        self._ensure_root()
        na = self.node(a)
        b = b or na.parent or na.id
        p = self.dir_for(self.image) / "compare" / f"{b}_vs_{na.id}_{max_side}.jpg"
        if not p.exists():
            imgs = [self._display(self.node(x).params, max_side) for x in (b, na.id)]
            self._write(_side_by_side(imgs), p)
        return p

    def contact_sheet(self, node_ids: list[str], max_side: int = 512) -> Path:
        p = self.dir_for(self.image) / "compare" / ("sheet_" + "_".join(node_ids) + ".jpg")
        if not p.exists():
            self._write(_side_by_side(
                [self._display(self.node(i).params, max_side) for i in node_ids]), p)
        return p

    def render(self, out: Path | str, node_id: str | None = None,
               max_side: int | None = None) -> Path:
        from lumora.single.pipeline import render_file

        return render_file(self.image, self.node(node_id).params if (
            node_id or self.state.head) else EditParams(), out, max_side=max_side)

    # ---- what the AI sees -------------------------------------------------------------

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
                 genre_hint: str | None, max_side: int):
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
        root = self._ensure_root()
        return build_request(
            fr.data, node.params, mode, prompt, meta=fr.exif, taste=self._taste(),
            history=[Turn(n.prompt, n.plan.intent if n.plan else "")
                     for n in self.path(node.id) if n.kind in ("ai", "variant")],
            genre_hint=genre_hint, max_side=max_side,
            base=root.params if node.id != root.id else None,
            request_kind=kind, n_variants=n_variants, locks=list(self.state.locks),
            path=path, feedback=feedback)

    def _taste(self) -> str:
        p = self.image.parent / ".lumora" / "taste.md"
        return p.read_text(encoding="utf-8") if p.exists() else ""

    # ---- AI turns ---------------------------------------------------------------------

    def prepare(self, prompt: str | None = None, kind: Literal["edit", "variants"] = "edit",
                from_node: str | None = None, n_variants: int = 3,
                genre_hint: str | None = None, max_side: int = 1024) -> Path:
        """Write a request folder for an external AI, bound to `from_node` (default: head)."""
        self._ensure_root()
        node = self.node(from_node)
        req = self._request(node, prompt, kind, n_variants, genre_hint, max_side)
        return external.prepare(EDIT, req, self.dir_for(self.image) / "requests", context={
            "image": str(self.image), "node": node.id, "head": self.state.head})

    def submit(self, request_dir: Path | str, answer: str | dict, by: str = "external",
               strength: float = 1.0, previews: bool = True) -> dict[str, Any]:
        """Validate an AI's answer for a request and add its states to the tree.

        The new states are children of the node the request was prepared from, even if the
        head moved meanwhile (then the result is a new branch and `branched` is true).
        """
        task, req, ans, ctx = external.submit(Path(request_dir), answer)
        if task.name == "grading":  # a v1 request folder: bare plan
            ans = Answer(plan=ans)
        elif task.name != "edit":
            raise TaskError(f"{request_dir} is a '{task.name}' request, not an edit request")
        if Path(ctx["image"]).resolve() != self.image:
            raise TaskError(f"{request_dir} belongs to {ctx['image']}, not {self.image}")
        base = ctx.get("node") or self._ensure_root().id
        prompt = req.prompt if req.mode == "prompt" and req.prompt != IMPROVE_PROMPT else None
        return self._apply_answer(ans, base, by, prompt, strength, previews,
                                  branched=self.state.head != base)

    def run(self, prompt: str | None = None, kind: Literal["edit", "variants"] = "edit",
            providers=None, allow_remote: bool = True, from_node: str | None = None,
            strength: float = 1.0, previews: bool = True) -> dict[str, Any]:
        """Headless turn: ask the built-in provider chain (rules as fallback)."""
        from lumora.ai.providers import build_chain

        self._ensure_root()
        node = self.node(from_node)
        req = self._request(node, prompt, kind, 3, None, 1024)
        r = run_task(EDIT, req, build_chain(providers, allow_remote))
        res = self._apply_answer(r.output, node.id, r.provider, prompt, strength, previews,
                                 branched=False)
        res["attempts"] = [a.__dict__ for a in r.attempts]
        return res

    def _apply_answer(self, ans: Answer, base_id: str, by: str, prompt: str | None,
                      strength: float, previews: bool, branched: bool) -> dict[str, Any]:
        base = self.node(base_id)
        res: dict[str, Any] = {"kind": ans.kind, "message": ans.message,
                               "suggestions": ans.suggestions, "branched": branched,
                               "nodes": [], "images": []}
        if ans.kind == "clarify":
            self.state.pending_clarify = {**ans.clarify.model_dump(), "node": base_id}
            self.save()
            res["clarify"] = ans.clarify.model_dump()
            res["head"] = self.state.head
            return res
        self.state.pending_clarify = None
        turn = self._next_turn()
        new: list[Node] = []
        for label, plan in ans.plans():
            parent = base
            stages = apply_stages(base.params, plan, None, strength)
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
                    extra={"strength": strength} if strength != 1.0 else {}))
                new.append(node)
                parent = node
        finals = [n for n in new if n.kind in ("ai", "variant")]
        self.state.head = finals[0].id
        self.save()
        res["nodes"] = [n.summary() for n in new]
        res["head"] = self.state.head
        res["warnings"] = [w for n in new for w in n.warnings]
        if previews:
            if ans.kind == "variants":
                res["images"] = [str(self.contact_sheet([n.id for n in finals]))]
            else:
                res["images"] = [str(self.preview(n.id)) for n in new]
                res["compare"] = str(self.compare(finals[0].id, base.id))
        return res

    # ---- the person's actions ---------------------------------------------------------

    def checkout(self, node_id: str) -> Node:
        n = self.node(node_id)
        self.state.head = n.id
        self.save()
        return n

    def select(self, node_id: str) -> Node:
        """Pick one of several variants; the others are remembered as not chosen."""
        n = self.checkout(node_id)
        others = [s for s in self.children(n.parent) if s.turn == n.turn and s.id != n.id
                  and s.kind == "variant"] if n.parent else []
        if others:
            self.state.feedback.append(
                f'picked "{n.label}" over ' + ", ".join(f'"{o.label}"' for o in others))
            self.save()
        return n

    def undo(self) -> Node:
        n = self.node()
        return self.checkout(n.parent) if n.parent else n

    def redo(self) -> Node:
        kids = sorted(self.children(self.node().id), key=lambda k: int(k.id[1:]))
        return self.checkout(kids[-1].id) if kids else self.node()

    def tweak(self, changes: dict[str, Any], by: str = "user", lock: bool = True,
              note: str = "") -> Node:
        """A person's own change ('tone.exposure_ev': '+0.3' is relative). Auto-locks it."""
        self._ensure_root()
        head = self.node()
        d = head.params.model_dump(mode="json")
        for path, value in changes.items():
            try:
                _set_path(d, path, value)
            except KeyError as e:
                raise KeyError(f"unknown parameter '{path}'") from e
        params = EditParams.model_validate(d)
        node = self._add(Node(id="", parent=head.id, kind="user", by=by, at=datetime.now(),
                              params=params, label=note or ", ".join(
                                  f"{k}={v}" for k, v in changes.items())))
        if lock:
            self.lock(*changes, save=False)
        self.state.head = node.id
        self.save()
        return node

    def lock(self, *paths: str, save: bool = True) -> list[str]:
        for p in paths:
            if not is_locked(p, self.state.locks):
                self.state.locks = [lk for lk in self.state.locks
                                    if not lk.startswith(p + ".")] + [p]
        if save:
            self.save()
        return self.state.locks

    def unlock(self, *paths: str) -> list[str]:
        self.state.locks = [lk for lk in self.state.locks
                            if not any(lk == p or lk.startswith(p + ".") for p in paths)]
        self.save()
        return self.state.locks

    def strength(self, node_id: str, value: float) -> Node:
        """Re-apply the plan that made `node_id` at another strength, as a sibling state."""
        n = self.node(node_id)
        if n.plan is None or n.base is None:
            raise ValueError(f"{n.id} was not made by a plan")
        stages = apply_stages(self.node(n.base).params, n.plan, None, value)
        params = stages[(n.stage or len(stages)) - 1][1]
        node = self._add(Node(id="", parent=n.base, kind="strength", by="user",
                              at=datetime.now(), params=params, turn=n.turn, plan=n.plan,
                              stage=n.stage, base=n.base, prompt=n.prompt,
                              label=f"{n.id} at strength {value:g}",
                              extra={"of": n.id, "strength": value}))
        self.state.head = node.id
        self.save()
        return node

    def rate(self, node_id: str | None, good: bool | None = None, note: str = "") -> Node:
        n = self.node(node_id)
        n.rating = Rating(good=good, note=note)
        verdict = {True: "liked", False: "disliked", None: "commented on"}[good]
        desc = n.label or (n.plan.intent if n.plan else n.kind)
        self.state.feedback.append(f"{verdict} {n.id} ({desc})" + (f": {note}" if note else ""))
        self.save()
        return n

    def add_node(self, kind: NodeKind, params: EditParams | None = None, by: str = "tool",
                 plan: EditPlan | None = None, label: str = "",
                 extra: dict[str, Any] | None = None, parent: str | None = None) -> Node:
        """Record a state made by a tool (e.g. a multi-image merge, kind 'merge')."""
        parent_id = parent if parent is not None else self.state.head
        node = self._add(Node(id="", parent=parent_id, kind=kind, by=by, at=datetime.now(),
                              params=params or (self.node(parent_id).params if parent_id
                                                else EditParams()),
                              plan=plan, label=label, extra=extra or {},
                              turn=self._next_turn()))
        self.state.head = node.id
        self.save()
        return node

    # ---- overview ---------------------------------------------------------------------

    def log(self) -> dict[str, Any]:
        """The whole tree, for an agent or a UI history panel."""
        on_path = {n.id for n in self.path()} if self.state.head else set()
        return {"image": str(self.image), "head": self.state.head, "locks": self.state.locks,
                "pending_clarify": self.state.pending_clarify,
                "nodes": [{**n.summary(), "on_head_path": n.id in on_path}
                          for n in self.state.nodes.values()]}

    def tree_text(self) -> str:
        lines: list[str] = []

        def walk(n: Node, depth: int) -> None:
            mark = " <- HEAD" if n.id == self.state.head else ""
            what = n.label or (n.plan.intent if n.plan else "")
            prompt = f' "{n.prompt}"' if n.prompt and n.kind != "stage" else ""
            lines.append(f"{'  ' * depth}{n.id} [{n.kind} {n.by}]{prompt} {what}{mark}")
            for c in sorted(self.children(n.id), key=lambda k: int(k.id[1:])):
                walk(c, depth + 1)

        if self.root:
            walk(self.root, 0)
        return "\n".join(lines)


def session_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)
