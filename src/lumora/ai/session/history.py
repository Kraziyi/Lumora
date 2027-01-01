"""The states of an edit: the tree they form, and what the person does with it.

`History` is the part of `EditSession` that adds states, moves HEAD and keeps the locks.
Nothing is ever taken out of the tree.
"""

from __future__ import annotations

import functools
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, field_validator

from lumora.ai.plan import (
    EditPlan,
    apply_stages,
    changed_paths,
    is_locked,
)
from lumora.ai.session.repair_checks import check_repairs
from lumora.ai.session.taste import add_taste
from lumora.core.names import UnknownName, leaf_paths, unknown
from lumora.core.params import (
    EditParams,
    current_path,
)

SESSION_VERSION = "lumora.session/3"
NodeKind = Literal["root", "ai", "stage", "variant", "user", "strength", "merge", "sync",
                   "script"]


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
                "rating": self.rating.model_dump() if self.rating else None,
                **({"finish": self.extra["finish"]} if "finish" in self.extra else {}),
                # light added or moved: some competitions want to know
                **({} if self.params.light.is_identity() else {"relit": True})}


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
    guide: list[str] = []  # guide fragment ids chosen for this photo (#167)
    caption: dict[str, Any] | None = None  # confirmed by the user; written into exports
    caption_suggestion: dict[str, Any] | None = None  # from the `caption` task; never written
    old_raw_area: bool = False  # masks and spots were placed on the RAW crop of session/2

    @field_validator("locks")
    @classmethod
    def _current_locks(cls, v: list[str]) -> list[str]:
        """A lock saved under a former parameter name still holds."""
        return [current_path(p) for p in v]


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


def _mutation(fn):
    """Run a state change under the session lock, on the latest state from disk."""

    @functools.wraps(fn)
    def wrapper(self: History, *args, **kwargs):
        with self.transaction():
            return fn(self, *args, **kwargs)

    return wrapper


class History:
    """The tree of states for `EditSession`, which brings `state` and `transaction`."""

    def node(self, node_id: str | None = None) -> Node:
        node_id = node_id or self.state.head
        if node_id is None:
            raise KeyError("this photo has no edit yet")
        if node_id in self.state.nodes:
            return self.state.nodes[node_id]
        known = list(self.state.nodes)
        if not known:
            raise UnknownName(f"no state '{node_id}': this photo has no edit yet")
        raise UnknownName(f"no state '{node_id}' in this edit; its states are "
                          f"{', '.join(known[-8:])}"
                          + (f" and {len(known) - 8} older ones" if len(known) > 8 else "")
                          + "; edit_log (lumora ai log) describes them")

    @property
    def root(self) -> Node | None:
        """The root of HEAD's tree (a re-run merge starts a new tree in the same session)."""
        if self.state.head in self.state.nodes:
            return self.path()[0]
        return next((n for n in self.state.nodes.values() if n.parent is None), None)

    def roots(self) -> list[Node]:
        return [n for n in self.state.nodes.values() if n.parent is None]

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
        check_repairs(self, node)
        node.id = f"n{self.state.next_id}"
        self.state.next_id += 1
        if node.parent and not node.changed:
            node.changed = changed_paths(self.node(node.parent).params, node.params)
        self.state.nodes[node.id] = node
        return node

    @_mutation
    def note_review(self, node_id: str, report: dict[str, Any]) -> None:
        """Keep the final check's verdict with the state it judged."""
        node = self.node(node_id)
        node.extra = {**node.extra, "review": report}

    @_mutation
    def checkout(self, node_id: str) -> Node:
        n = self.node(node_id)
        self.state.head = n.id
        return n

    @_mutation
    def select(self, node_id: str) -> Node:
        """Pick one of several variants; the others are remembered as not chosen."""
        n = self.checkout(node_id)
        others = [s for s in self.children(n.parent) if s.turn == n.turn and s.id != n.id
                  and s.kind == "variant"] if n.parent else []
        if others:
            self.state.feedback.append(
                f'picked "{n.label}" over ' + ", ".join(f'"{o.label}"' for o in others))
        return n

    @_mutation
    def undo(self) -> Node:
        n = self.node()
        return self.checkout(n.parent) if n.parent else n

    @_mutation
    def redo(self) -> Node:
        kids = sorted(self.children(self.node().id), key=lambda k: int(k.id[1:]))
        return self.checkout(kids[-1].id) if kids else self.node()

    @_mutation
    def tweak(self, changes: dict[str, Any], by: str = "user", lock: bool = True,
              note: str = "") -> Node:
        """A person's own change ('tone.exposure_ev': '+0.3' is relative). Auto-locks it."""
        self.ensure_root()
        head = self.node()
        d = head.params.model_dump(mode="json")
        changes = {current_path(p): v for p, v in changes.items()}
        for path, value in changes.items():
            try:
                _set_path(d, path, value)
            except KeyError as e:
                raise unknown("parameter", path, leaf_paths(d)) from e
        params = EditParams.model_validate(d)
        if params.film.lut and params.film.lut != head.params.film.lut:
            from lumora.single.lut import load_lut

            try:  # a state that cannot render would fail every change made after it
                load_lut(params.film.lut)
            except Exception as e:
                raise ValueError(f"film.lut {params.film.lut}: cannot be read ({e})") from e
        node = self._add(Node(id="", parent=head.id, kind="user", by=by, at=datetime.now(),
                              params=params, label=note or ", ".join(
                                  f"{k}={v}" for k, v in changes.items())))
        if lock:
            self.lock(*changes)
        self.state.head = node.id
        return node

    @_mutation
    def lock(self, *paths: str) -> list[str]:
        for p in map(current_path, paths):
            if not is_locked(p, self.state.locks):
                self.state.locks = [lk for lk in self.state.locks
                                    if not lk.startswith(p + ".")] + [p]
        return self.state.locks

    @_mutation
    def unlock(self, *paths: str) -> list[str]:
        paths = tuple(map(current_path, paths))
        self.state.locks = [lk for lk in self.state.locks
                            if not any(lk == p or lk.startswith(p + ".") for p in paths)]
        return self.state.locks

    @_mutation
    def strength(self, node_id: str, value: float) -> Node:
        """Re-apply the plan that made `node_id` at another strength, as a sibling state."""
        n = self.node(node_id)
        if n.plan is None or n.base is None:
            raise ValueError(f"{n.id} was not made by a plan")
        stages = apply_stages(self.node(n.base).params, n.plan, set(self.masks()), value)
        params = stages[(n.stage or len(stages)) - 1][1]
        node = self._add(Node(id="", parent=n.base, kind="strength", by="user",
                              at=datetime.now(), params=params, turn=n.turn, plan=n.plan,
                              stage=n.stage, base=n.base, prompt=n.prompt,
                              label=f"{n.id} at strength {value:g}",
                              extra={"of": n.id, "strength": value,
                                     **({"finish": n.extra["finish"]}
                                        if "finish" in n.extra else {})}))
        self.state.head = node.id
        return node

    @_mutation
    def rate(self, node_id: str | None, good: bool | None = None, note: str = "") -> Node:
        n = self.node(node_id)
        n.rating = Rating(good=good, note=note)
        verdict = {True: "liked", False: "disliked", None: "commented on"}[good]
        desc = n.label or (n.plan.intent if n.plan else n.kind)
        self.state.feedback.append(f"{verdict} {n.id} ({desc})" + (f": {note}" if note else ""))
        if good is not None or note:  # remembered across photos in this folder
            genre = n.plan.scene.genre if n.plan else ""
            look = n.plan.intent if n.plan and n.plan.intent else desc
            add_taste(self.image.parent, f'{verdict} "{look}"' + (f" ({genre})" if genre and
                      genre != "other" else "") + (f": {note}" if note else ""),
                      source=self.image.name)
        return n

    @_mutation
    def add_node(self, kind: NodeKind, params: EditParams | None = None, by: str = "tool",
                 plan: EditPlan | None = None, label: str = "",
                 extra: dict[str, Any] | None = None, parent: str | None = None,
                 prompt: str | None = None) -> Node:
        """Record a state made by a tool.

        A `merge` (new pixels from a multi-image tool) starts a new tree with identity
        parameters, because earlier edits were made for other pixels; other kinds become a
        child of `parent` (default HEAD) and inherit its parameters.
        """
        if kind == "merge":
            parent_id = parent
        else:
            parent_id = parent if parent is not None else self.state.head
        node = self._add(Node(id="", parent=parent_id, kind=kind, by=by, at=datetime.now(),
                              params=params or (self.node(parent_id).params if parent_id
                                                else EditParams()),
                              plan=plan, label=label, extra=extra or {}, prompt=prompt,
                              base=parent_id, turn=self._next_turn()))
        self.state.head = node.id
        return node

    @_mutation
    def add_variants(self, parent: str, variants: list[tuple[str, dict[str, Any], dict[str, Any]]],
                     by: str = "tool") -> list[Node]:
        """States beside each other on `parent`, from (label, adjustments, extra), with a plan
        each so that `strength` works on them. HEAD stays where it is; `select` picks one."""
        base = self.node(parent)
        turn = self._next_turn()
        out = []
        for label, adjustments, extra in variants:
            plan = EditPlan(intent=label, adjustments=adjustments)
            params = apply_stages(base.params, plan, set(self.masks()), 1.0)[-1][1]
            out.append(self._add(Node(
                id="", parent=base.id, kind="variant", by=by, at=datetime.now(), params=params,
                turn=turn, label=label, plan=plan, base=base.id, extra=extra)))
        return out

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

        for r in sorted(self.roots(), key=lambda k: int(k.id[1:])):
            walk(r, 0)
        return "\n".join(lines)
