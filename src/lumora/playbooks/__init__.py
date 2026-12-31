"""Guide fragments (#165): how a photographer would process a kind of shot, as data.

The person states the intent ("portrait close-up, natural skin", "流星雨合成"); the AI reads
the short index, picks fragments, and gets the ordered steps, the Lumora tools for each step,
grading hints and pitfalls. Lumora never classifies a photo here and no genre appears in
this code: a fragment is a TOML file in `library/<area>/<name>.toml`, and adding a sub-genre
is adding a file.

Fragment fields: id, title, zh (Chinese title), aliases (English and Chinese terms used by
`lookup`), includes (fragments always merged in, e.g. "base/every-photo"), composes_with
(fragments that are often combined with this one), steps, grading, pitfalls, notes.
A step: id, need ("must" | "should" | "optional"), stage (sort key: 10 cleanup,
20 merge/stack, 30 detect, 40 composite, 50 night-sky processing, 60 masks, 80 grade,
90 export), tools, why, after (step ids that must come first), status ("planned" = the
tools do not exist yet; never offered as a step, listed under `planned`).

`tasks.toml` lists jobs the person may name instead ("去痘", "black and white"): the tools
and plan fields for each and one line of advice, returned by `lookup` as `tasks`.

Same id in a later source replaces the built-in fragment: the user's
`<config dir>/lumora/playbooks/` and then the photo folder's `.lumora/playbooks/`.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from lumora.core.names import did_you_mean

LIBRARY = Path(__file__).with_name("library")
TASKS = Path(__file__).with_name("tasks.toml")
TASKS_SHOWN = 4
NEEDS = ("must", "should", "optional")
FIELDS = {"id", "title", "zh", "aliases", "includes", "composes_with", "steps", "grading",
          "pitfalls", "notes"}
STEP_FIELDS = {"id", "need", "stage", "tools", "why", "after", "status"}


@dataclass(frozen=True)
class Fragment:
    id: str
    title: str
    zh: str = ""
    aliases: tuple[str, ...] = ()
    includes: tuple[str, ...] = ()
    composes_with: tuple[str, ...] = ()
    steps: tuple[dict[str, Any], ...] = ()
    grading: str = ""
    pitfalls: tuple[str, ...] = ()
    notes: str = ""
    source: str = field(default="", compare=False)

    @classmethod
    def parse(cls, data: dict[str, Any], source: str = "") -> Fragment:
        unknown = set(data) - FIELDS
        if unknown:
            raise ValueError(f"{source}: unknown keys {sorted(unknown)}")
        for key in ("id", "title"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError(f"{source}: `{key}` is required")
        steps = []
        for s in data.get("steps", []):
            bad = set(s) - STEP_FIELDS
            if bad or not s.get("id") or not s.get("tools") or s.get("need") not in NEEDS:
                raise ValueError(f"{source}: step {s.get('id')!r} needs id, tools and need "
                                 f"in {NEEDS}" + (f"; unknown keys {sorted(bad)}" if bad else ""))
            steps.append({"stage": 50, "after": [], "why": "", **s})
        return cls(id=data["id"], title=data["title"], zh=data.get("zh", ""),
                   aliases=tuple(data.get("aliases", ())),
                   includes=tuple(data.get("includes", ())),
                   composes_with=tuple(data.get("composes_with", ())), steps=tuple(steps),
                   grading=data.get("grading", "").strip(),
                   pitfalls=tuple(data.get("pitfalls", ())), notes=data.get("notes", "").strip(),
                   source=source)


def _user_dir() -> Path:
    from lumora.core.config import user_config_path

    return user_config_path().parent / "playbooks"


def _read_dir(root: Path, out: dict[str, Fragment], problems: list[str]) -> None:
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*.toml")):
        try:
            frag = Fragment.parse(tomllib.loads(path.read_text(encoding="utf-8")), str(path))
        except (ValueError, tomllib.TOMLDecodeError) as e:
            problems.append(f"{path}: {e}")
            continue
        out[frag.id] = frag


def load(folder: Path | str | None = None) -> tuple[dict[str, Fragment], list[str]]:
    """All fragments (built-in, then user, then folder overrides) and the problems found in
    override files, which are skipped. A broken built-in fragment raises."""
    frags: dict[str, Fragment] = {}
    builtin_problems: list[str] = []
    _read_dir(LIBRARY, frags, builtin_problems)
    if builtin_problems:
        raise ValueError("; ".join(builtin_problems))
    problems: list[str] = []
    _read_dir(_user_dir(), frags, problems)
    if folder is not None:
        from lumora.core.state import state_dir

        _read_dir(state_dir(folder) / "playbooks", frags, problems)
    return frags, problems


def index(frags: dict[str, Fragment]) -> list[str]:
    """One line per fragment: `id: title / 中文`."""
    return [f"{f.id}: {f.title}" + (f" / {f.zh}" if f.zh else "")
            for f in sorted(frags.values(), key=lambda f: f.id) if not f.id.startswith("base/")]


def _terms(f: Fragment) -> list[str]:
    return list(dict.fromkeys(t.lower() for t in (f.title, f.zh, *f.aliases) if t))


def _ancestors(frags: dict[str, Fragment], fid: str) -> set[str]:
    out: set[str] = set()
    todo = list(frags[fid].includes)
    while todo:
        i = todo.pop()
        if i not in out and i in frags:
            out.add(i)
            todo.extend(frags[i].includes)
    return out


@lru_cache(maxsize=1)
def tasks() -> tuple[dict[str, Any], ...]:
    """Jobs by name: id, title, zh, aliases, tools, fields, how."""
    return tuple(tomllib.loads(TASKS.read_text(encoding="utf-8"))["tasks"])


def _says(query: str, term: str) -> bool:
    """Is `term` in the person's words: a Latin one as whole words, a Chinese one anywhere."""
    if not term.isascii():
        return term in query
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", query) is not None


def find_tasks(query: str) -> list[dict[str, Any]]:
    """The jobs named in `query`, best match first."""
    q = _joined(query)
    found = []
    for t in tasks():
        hits = [a for a in t["aliases"] if _says(q, a.lower())]
        if hits:
            found.append((sum(len(a.encode()) for a in hits), t))
    found.sort(key=lambda f: -f[0])
    return [{"id": t["id"], "title": t["title"],
             **{k: t[k] for k in ("tools", "fields") if t[k]}, "how": t["how"]}
            for _, t in found[:TASKS_SHOWN]]


def _joined(query: str) -> str:
    """Lower case, without the spaces people put between Chinese words ("逆光 人像")."""
    return re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", query.lower())


def lookup(frags: dict[str, Fragment], query: str) -> dict[str, Any]:
    """Rank fragments by the aliases found in `query` (each occurrence counts its length, so
    longer and repeated terms count most) and suggest a selection: the best match plus
    matched fragments it composes with (named by either of the two). A fragment also gets
    the score of the matched fragments it includes, so "portrait close-up" ranks the close-up
    fragment above the general one it builds on, while "portrait" alone still finds the
    general one.

    Jobs named in the query come as `tasks`. When nothing at all matches, `next` says where
    to look instead of leaving the caller with an empty answer."""
    q = _joined(query)
    own: dict[str, tuple[int, list[str]]] = {}
    for f in frags.values():
        if f.id.startswith("base/"):
            continue
        hits = [t for t in _terms(f) if t in q]
        if hits:
            own[f.id] = (sum(len(t) * q.count(t) for t in hits), hits)
    ranked = sorted(((sc + sum(own[a][0] for a in _ancestors(frags, fid) if a in own), fid, h)
                     for fid, (sc, h) in own.items()), key=lambda r: (-r[0], r[1]))
    ids: list[str] = []
    if ranked:
        best = frags[ranked[0][1]]
        covered = _ancestors(frags, best.id)
        ids = [best.id] + [fid for _, fid, _ in ranked[1:]
                           if fid not in covered and (
                               fid in best.composes_with or best.id in frags[fid].composes_with)]
    out: dict[str, Any] = {"ids": ids, "candidates": [
        {"id": fid, "score": s, "matched": h} for s, fid, h in ranked[:5]]}
    jobs = find_tasks(query)
    if jobs:
        out["tasks"] = jobs
    elif not ids:
        out["next"] = ("no fragment has these words; it does not mean Lumora cannot do it. "
                       "Try other words, guide {} for every kind of shot, or list_tools for "
                       "every tool. Known jobs: " + ", ".join(t["title"] for t in tasks()))
    return out


def _expand(frags: dict[str, Fragment], ids: list[str]) -> list[Fragment]:
    seen: list[str] = []

    def visit(fid: str) -> None:
        if fid in seen:
            return
        if fid not in frags:
            raise ValueError(f"unknown guide fragment {fid!r}{did_you_mean(fid, frags)}; "
                             "guide {} lists them")
        for inc in frags[fid].includes:
            visit(inc)
        seen.append(fid)

    for fid in ids:
        visit(fid)
    return [frags[f] for f in seen]


def compose(frags: dict[str, Fragment], ids: list[str],
            available: set[str] | None = None) -> dict[str, Any]:
    """Merge fragments (and their includes) into one ordered step list. A step id that
    appears again replaces the earlier step (a specific fragment refines the base one).
    Steps whose tools are not all in `available`, or marked planned, go to `planned`."""
    parts = _expand(frags, ids)
    steps: dict[str, dict[str, Any]] = {}
    source: dict[str, str] = {}
    for f in parts:
        for s in f.steps:
            steps[s["id"]] = s
            source[s["id"]] = f.id
    ready, planned = [], []
    for s in sorted(steps.values(), key=lambda s: s["stage"]):
        missing = [t for t in s["tools"] if available is not None and t not in available]
        if s.get("status") == "planned" or missing:
            planned.append(f"{s['id']}: {s['why'] or ', '.join(s['tools'])}")
            continue
        step = {"id": s["id"], s["need"]: True, "tools": list(s["tools"])}
        if s["why"]:
            step["why"] = s["why"]
        if s["after"]:
            step["after"] = list(s["after"])
        step["from"] = source[s["id"]]
        ready.append(step)
    position = {s["id"]: i for i, s in enumerate(ready)}
    conflicts = [f"{s['id']} must come after {a}" for s in ready for a in s.get("after", [])
                 if a in position and position[a] > position[s["id"]]]
    out: dict[str, Any] = {"ids": [f.id for f in parts], "steps": ready}
    grading = [f"{f.id}: {f.grading}" for f in parts if f.grading]
    if grading:
        out["grading"] = grading
    pitfalls = [p for f in parts for p in f.pitfalls]
    if pitfalls:
        out["pitfalls"] = pitfalls
    notes = [f"{f.id}: {f.notes}" for f in parts if f.notes]
    if notes:
        out["notes"] = notes
    if planned:
        out["planned"] = planned
    if conflicts:
        out["conflicts"] = conflicts
    return out


GUIDANCE_CHARS = 1100  # ~300 tokens in a grading request


def grading_hints(composed: dict[str, Any], limit: int = GUIDANCE_CHARS) -> list[str]:
    """The grading hints and pitfalls of a composed guide, for a grading request."""
    lines = list(composed.get("grading", [])) + [
        f"avoid: {p}" for p in composed.get("pitfalls", [])]
    out, used = [], 0
    for line in lines:
        if used + len(line) > limit:
            break
        out.append(line)
        used += len(line)
    return out


START = """Lumora edits photos through tools; you decide, Lumora validates and renders.
1. Know what the person wants: the kind of shot and the look. Ask once if it is unclear.
2. `guide {}` lists how-to fragments. Pick the ids that fit, or `guide {query: <their words>}`,
   which also finds jobs (acne, crop, black and white).
3. `guide {ids}` gives ordered steps (must / should / optional) with the tools for each,
   grading hints and pitfalls. Steps are advice; skip or add steps when the photo needs it.
4. Call the tools. Tools not listed are callable by name; `list_tools {names}` gives their
   schemas. Pass the ids to `prepare_edit` as `guide` so grading turns see the hints.
5. Read each result's warnings and metrics, and look at the picture yourself: they miss much.
   After masks, healing, cleaning or a rebuild look enlarged (`prepare_review`).
   Export with `edit_render`."""


def to_markdown(frag: Fragment, composed: dict[str, Any]) -> str:
    """A fragment and its includes as Markdown (MCP resource, Claude Skill file)."""
    lines = [f"# {frag.title}" + (f" / {frag.zh}" if frag.zh else ""), "",
             f"id: `{frag.id}`"]
    if frag.aliases:
        lines.append("aliases: " + ", ".join(frag.aliases))
    if frag.composes_with:
        lines.append("combine with: " + ", ".join(f"`{c}`" for c in frag.composes_with))
    lines += ["", "## Steps", ""]
    for s in composed["steps"]:
        need = next(n for n in NEEDS if s.get(n))
        why = f": {s['why']}" if s.get("why") else ""
        lines.append(f"- **{s['id']}** ({need}) " + ", ".join(f"`{t}`" for t in s["tools"]) + why)
    for title, key in (("Grading", "grading"), ("Pitfalls", "pitfalls"),
                       ("Notes", "notes"), ("Planned (tools not available yet)", "planned")):
        if composed.get(key):
            lines += ["", f"## {title}", ""] + [f"- {x}" for x in composed[key]]
    return "\n".join(lines) + "\n"


SKILL_HEADER = Path(__file__).with_name("skill_header.md")  # front matter + title


def export_skill(out_dir: Path | str, available: set[str] | None = None) -> list[Path]:
    """Write a Claude Skill: SKILL.md (how to start + the fragment index) and one Markdown
    file per fragment, generated from the same TOML files as the `guide` tool."""
    out = Path(out_dir)
    (out / "guide").mkdir(parents=True, exist_ok=True)
    frags, _ = load()
    written = []
    rows = []
    for f in sorted(frags.values(), key=lambda f: f.id):
        name = f.id.replace("/", "-") + ".md"
        p = out / "guide" / name
        p.write_text(to_markdown(f, compose(frags, [f.id], available)), encoding="utf-8")
        written.append(p)
        if not f.id.startswith("base/"):
            rows.append(f"- [{f.id}](guide/{name}): {f.title}" + (f" / {f.zh}" if f.zh else ""))
    header = SKILL_HEADER.read_text(encoding="utf-8").rstrip()
    body = (header + "\n\n" + START + "\n\nWithout MCP, run any tool as "
            "`lumora tool run NAME '{json}'` "
            "(`lumora tool list`, `lumora tool schema NAME`); the guide is "
            "`lumora tool run guide '{\"ids\": [...]}'` or the files below.\n\n"
            "## Guide fragments\n\nRead only the fragments that fit the person's intent; "
            "each one already includes the base steps.\n\n" + "\n".join(rows) + "\n")
    skill = out / "SKILL.md"
    skill.write_text(body, encoding="utf-8")
    return [skill, *written]
