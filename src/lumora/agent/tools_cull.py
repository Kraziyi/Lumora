"""Culling tools (issue #50): scan and group a folder, let the AI (or the rules, or the
person) choose, write ratings, hand the kept photos to the processing tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import _decide, _rule_confidence
from lumora.core.names import Renamed

_PICK = Decision("Which frames of each group to keep, how to rate them, whether to merge.",
                 "cull_group", "best technical score per burst, whole sets for merges, "
                               "only spoiled frames rejected")


def _catalog(folder: str):
    from lumora.cull.catalog import Catalog

    cat = Catalog(folder)
    if not cat.photos:
        cat.scan()
    return cat


def _group_rows(cat, limit: int = 60) -> list[dict[str, Any]]:
    rows = []
    for g in cat.groups[:limit]:
        names = g["photos"]
        r = {"id": g["id"], "kind": g["kind"], "n": len(names), "first": names[0]}
        if len(names) > 1:
            r["last"] = names[-1]
        if g["confidence"] < 0.6:
            r["unsure"] = g["why"]
        kept = [n for n in names if cat.decisions.get(n, {}).get("keep")]
        if any(n in cat.decisions for n in names):
            r["kept"] = kept if len(kept) <= 3 else len(kept)
        rows.append(r)
    return rows


class CullScanInput(BaseModel):
    folder: str
    refresh: bool = Field(False, description="Measure every photo again")
    gap_s: float = Field(3.0, ge=0, le=600, description="Longest pause inside a burst, seconds")
    use_ratings: bool = Field(False, description=(
        "Take ratings already in XMP sidecars as the person's own (locked) decisions"))


@tool("cull_scan", "Scan a photo folder for culling: groups bursts, brackets, focus stacks, "
      "panoramas, night sequences, timelapses and retakes, and measures every photo "
      "(sharpness where it matters, exposure, faces with eyes open, stars). Reads only new or "
      "changed files after the first time. Returns the groups; next: prepare_grouping_review "
      "for unsure groups, then prepare_cull_group / cull_group.", CullScanInput, category="cull",
      decision=Decision("What an unsure group is (focus stack, panorama, burst, ...).",
                        "grouping_review", "time, exposure, overlap and moving focus"))
def cull_scan(inp: CullScanInput) -> dict[str, Any]:
    """Group a folder (burst, near duplicate, bracket, focus stack, panorama, astro stack,
    timelapse, single) from time, exposure, how the view moves and whether focus travels;
    measure every photo (sharpness where it matters, motion blur, exposure, eyes open and smile
    per face, stars and clouds at night). Incremental; `use_ratings` takes existing XMP ratings
    as the person's locked choices."""
    from lumora.cull.catalog import Catalog
    from lumora.cull.taste import import_ratings

    cat = Catalog(inp.folder)
    res = cat.scan(refresh=inp.refresh, gap_s=inp.gap_s)
    out = {**cat.summary(), "read": res["read"], "skipped": res["skipped"]}
    if inp.use_ratings:
        out["ratings_used"] = len(import_ratings(cat))
        out.update({k: cat.summary()[k] for k in ("decided", "kept", "locked")})
    out["group_list"] = _group_rows(cat)
    if len(cat.groups) > len(out["group_list"]):
        out["more_groups"] = len(cat.groups) - len(out["group_list"])
    return out


def _prepare(task, req, cat, include_spec: bool) -> dict[str, Any]:
    from lumora.ai import external
    from lumora.core.state import state_dir

    d = external.prepare(task, req, state_dir(cat.folder) / "requests",
                         context={"folder": str(cat.folder)})
    return external.describe(d, include_spec=include_spec)


def _answer(task_name: str, request: str, plan: dict[str, Any]):
    """(catalog, request, answer) of a prepared culling request."""
    from lumora.ai import external
    from lumora.ai.task import TaskError
    from lumora.cull.catalog import Catalog

    task, req, out, ctx = external.submit(Path(request), plan)
    if task.name != task_name:
        raise TaskError(f"{request} is a '{task.name}' request, not {task_name}")
    return Catalog(ctx["folder"]), req, out


class PrepareGroupingInput(BaseModel):
    folder: str
    groups: list[str] | None = Field(None, description="Group ids (default: the unsure ones)")
    prompt: str | None = None
    include_spec: bool = Field(False, description="Also return full instructions and schema")


@tool("prepare_grouping_review", "Ask what the groups are that cull_scan was unsure about "
      "(burst, focus stack, panorama, ...): one small sheet per group. Answer with "
      "review_grouping.", PrepareGroupingInput, category="cull",
      decision=Decision("What an unsure group is.", "grouping_review",
                        "time, exposure, overlap and moving focus"))
def prepare_grouping_review(inp: PrepareGroupingInput) -> dict[str, Any]:
    """One small sheet per unsure group (or the `groups` you name); the answer sets each
    group's kind and survives a rescan."""
    from lumora.ai.cull import GROUPING_TASK, build_grouping_request

    cat = _catalog(inp.folder)
    req = build_grouping_request(cat, inp.groups, inp.prompt)
    if not req.groups:
        return {"groups": [], "message": "every group is clear; nothing to review"}
    return _prepare(GROUPING_TASK, req, cat, inp.include_spec)


class SubmitCullInput(BaseModel):
    request: str
    plan: dict[str, Any]
    decided_by: str = "external-agent"


@tool("review_grouping", "Submit the answer for prepare_grouping_review: sets each group's kind.",
      SubmitCullInput, category="cull")
def review_grouping(inp: SubmitCullInput) -> dict[str, Any]:
    from lumora.ai.cull import apply_grouping
    from lumora.ai.task import TaskError

    try:
        cat, _, out = _answer("grouping_review", inp.request, inp.plan)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    return {"changed": apply_grouping(cat, out, inp.decided_by), "decided_by": inp.decided_by}


class PrepareCullInput(BaseModel):
    folder: str
    groups: list[str] | None = Field(None, description=(
        "Group ids (default: the next undecided ones that fit on one sheet, up to 24 frames)"))
    prompt: str | None = Field(None, description="Criteria, e.g. 'one photo per scene'")
    include_spec: bool = Field(False, description="Also return full instructions and schema")


@tool("prepare_cull_group", "Start an AI culling turn: one numbered contact sheet of the next "
      "undecided groups (plus a sheet of faces close up), measurements per frame, taste notes "
      "and the person's choices so far. Decide keep, rating and reason per frame, then call "
      "cull_group with the request and plan. Repeat until `remaining` is 0.", PrepareCullInput,
      category="cull", decision=_PICK)
def prepare_cull_group(inp: PrepareCullInput) -> dict[str, Any]:
    """Contact sheet of the next undecided groups (≤ 24 frames), faces close up on a second
    sheet, measurements per frame, taste notes, the person's choices so far; file names are not
    sent."""
    from lumora.ai.cull import CULL_TASK, build_group_request, next_groups

    cat = _catalog(inp.folder)
    ids = inp.groups or next_groups(cat)
    if not ids:
        return {"remaining": 0, "message": "every group is decided; next: prepare_cull_picks, "
                                           "cull_plan or cull_write"}
    try:
        req = build_group_request(cat, ids, inp.prompt)
    except (KeyError, ValueError) as e:
        return {"rejected": True, "reason": str(e).strip("'\"")}
    undecided = [g["id"] for g in cat.groups
                 if any(p not in cat.decisions for p in g["photos"])]
    return {**_prepare(CULL_TASK, req, cat, inp.include_spec),
            "remaining": len(set(undecided) - set(ids))}


class CullGroupInput(BaseModel):
    folder: str | None = None
    request: str | None = Field(None, description="Request folder from prepare_cull_group")
    plan: dict[str, Any] | None = Field(None, description="The answer for `request`")
    groups: list[str] | None = Field(None, description="Without a request: groups to decide "
                                                       "(default: all undecided)")
    provider: str | None = Field(None, description="Let a built-in model decide")
    prompt: str | None = None
    decided_by: str = "external-agent"


@tool("cull_group", "Decide which frames of each group to keep: submit the answer for a "
      "prepare_cull_group request, or let a built-in provider or the rules decide every "
      "undecided group of a folder. Photos the person decided are never changed. For group "
      "photos `people` lists the frames where everyone's eyes are open.", CullGroupInput,
      category="cull", decision=_PICK)
def cull_group(inp: CullGroupInput) -> dict[str, Any]:
    """Submit that answer, or decide every undecided group with a provider or the rules.
    `people` reports for each group photo the frames where all eyes are open and each person's
    best frame."""
    from lumora.ai.cull import CULL_TASK, apply_groups, build_group_request, next_groups
    from lumora.ai.task import TaskError

    if inp.request is not None:
        if inp.plan is None:
            return {"rejected": True, "reason": "give the plan that answers the request"}
        try:
            cat, req, out = _answer("cull_group", inp.request, inp.plan)
        except TaskError as e:
            return {"rejected": True, "reason": str(e)}
        res = apply_groups(cat, req, out, inp.decided_by)
        left = sum(any(p not in cat.decisions for p in g["photos"]) for g in cat.groups)
        return {**res, "decided_by": inp.decided_by, "message": out.message, "remaining": left}
    if inp.folder is None:
        return {"rejected": True, "reason": "give a folder, or a request with its plan"}
    cat = _catalog(inp.folder)
    todo = list(inp.groups or [])
    total: dict[str, Any] = {"decided": 0, "kept_by_person": [], "people": []}
    by, conf = "rule", {}
    try:
        while batch := ([todo.pop(0)] if todo else [] if inp.groups else next_groups(cat)):
            req = build_group_request(cat, batch, inp.prompt)
            out, by = _decide(CULL_TASK, req, None, inp.provider, inp.decided_by)
            res = apply_groups(cat, req, out, by)
            got = _rule_confidence({"decided_by": by})
            if got and got["confidence"] <= conf.get("confidence", 1.0):
                conf = got
            total["decided"] += res["decided"]
            total["kept_by_person"] += res["kept_by_person"]
            total["people"] += res["people"]
    except KeyError as e:
        return {"rejected": True, "reason": str(e).strip("'\"")}
    return {**total, "decided_by": by, **conf, "kept": len(cat.kept()), "remaining": 0}


class PreparePicksInput(BaseModel):
    folder: str
    target: int = Field(10, ge=1, le=36, description="At most this many picks")
    prompt: str | None = None
    include_spec: bool = Field(False, description="Also return full instructions and schema")


_TOP = Decision("Which kept photos deserve a careful edit.", "cull_picks",
                "highest technical score")


@tool("prepare_cull_picks", "Start an AI decision on the shortlist: one contact sheet of the "
      "photos that won their groups. Choose the best `target`, then call cull_picks.",
      PreparePicksInput, category="cull", decision=_TOP)
def prepare_cull_picks(inp: PreparePicksInput) -> dict[str, Any]:
    """Choose the best `target` photos among the kept ones (5 stars)"""
    from lumora.ai.cull import SHORTLIST_TASK, build_shortlist_request

    cat = _catalog(inp.folder)
    try:
        req = build_shortlist_request(cat, inp.target, inp.prompt)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
    return _prepare(SHORTLIST_TASK, req, cat, inp.include_spec)


class CullPicksInput(BaseModel):
    folder: str | None = None
    request: str | None = Field(None, description="Request folder from prepare_cull_picks")
    plan: dict[str, Any] | None = None
    target: int = Field(10, ge=1, le=36, description="How many photos get 5 stars at most")
    provider: str | None = None
    prompt: str | None = None
    decided_by: str = "external-agent"


@tool("cull_picks", "Set the shortlist (5 stars): submit the answer for prepare_cull_picks, or "
      "let a provider or the rules choose the best `target` of a folder's kept photos.",
      CullPicksInput, category="cull", decision=_TOP)
def cull_picks(inp: CullPicksInput) -> dict[str, Any]:
    from lumora.ai.cull import SHORTLIST_TASK, apply_shortlist, build_shortlist_request
    from lumora.ai.task import TaskError

    try:
        if inp.request is not None:
            if inp.plan is None:
                return {"rejected": True, "reason": "give the plan that answers the request"}
            cat, req, out = _answer("cull_picks", inp.request, inp.plan)
            by = inp.decided_by
        elif inp.folder is not None:
            cat = _catalog(inp.folder)
            req = build_shortlist_request(cat, inp.target, inp.prompt)
            out, by = _decide(SHORTLIST_TASK, req, inp.plan, inp.provider, inp.decided_by)
        else:
            return {"rejected": True, "reason": "give a folder, or a request with its plan"}
    except (TaskError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}
    return {**apply_shortlist(cat, req, out, by), "decided_by": by, "message": out.message}


class CullSetInput(Renamed):
    OLD_NAMES = {"photos": "files"}

    folder: str
    files: list[str] = Field(..., description="File names in the folder")
    keep: bool | None = Field(None, description="true keeps, false rejects, null leaves it")
    rating: int | None = Field(None, ge=-1, le=5, description="-1 = reject")
    label: Literal["red", "yellow", "green", "blue", "purple"] | None = Field(None, description=(
        "Colour label"))
    reason: str = Field("", description="In the person's words")
    unlock: bool = Field(False, description="Give the photos back to the AI instead")


@tool("cull_set", "The person's own culling choice: keep, rating, label for some photos. It is "
      "locked: neither the AI nor the rules change it until unlocked.", CullSetInput,
      category="cull")
def cull_set(inp: CullSetInput) -> dict[str, Any]:
    """The person keeps, rates or labels photos by hand; locked until `unlock`."""
    cat = _catalog(inp.folder)
    unknown = [n for n in inp.files if n not in cat.photos]
    if unknown:
        return {"rejected": True, "reason": f"not in the catalog: {', '.join(unknown[:5])}"}
    if inp.unlock:
        cat.unlock(inp.files)
        return {"unlocked": inp.files}
    if inp.keep is None and inp.rating is None:
        return {"rejected": True, "reason": "give keep, a rating, or unlock"}
    keep = inp.keep if inp.keep is not None else inp.rating >= 3
    rating = inp.rating if inp.rating is not None else (4 if keep else 1)
    if keep and rating < 0:
        return {"rejected": True, "reason": "keep contradicts rating -1 (reject)"}
    cat.decide({n: {"keep": keep, "rating": rating, "label": inp.label, "reason": inp.reason}
                for n in inp.files}, "photographer", person=True)
    return {"set": inp.files, "keep": keep, "rating": rating, "locked": True}


class CullFolderInput(BaseModel):
    folder: str


@tool("cull_undo", "Take back the last culling change in a folder (AI, rules or person).",
      CullFolderInput, category="cull")
def cull_undo(inp: CullFolderInput) -> dict[str, Any]:
    """Take back the last culling change."""
    return {"undone": _catalog(inp.folder).undo()}


@tool("cull_status", "Where the culling of a folder stands: groups, decisions with reasons, "
      "what is left.", CullFolderInput, category="cull")
def cull_status(inp: CullFolderInput) -> dict[str, Any]:
    """Groups, decisions with who and why, what is left."""
    cat = _catalog(inp.folder)
    d = {n: {k: v for k, v in x.items() if k in ("keep", "rating", "label", "reason", "by") and v
             not in (None, "")} for n, x in cat.decisions.items()}
    names = sorted(d, key=lambda n: (-cat.decisions[n]["rating"], n))
    return {**cat.summary(), "group_list": _group_rows(cat),
            "decisions": {n: d[n] for n in names[:80]}}


class CullWriteInput(BaseModel):
    folder: str
    overwrite: bool = Field(False, description="Replace ratings already in the sidecars")


@tool("cull_write", "Write the culling to XMP sidecars. For Lightroom / darktable: "
      "stars, colour label, reject flag, and a keyword per set to merge. Merges into existing "
      "sidecars; the photographer's own ratings stay unless overwrite.", CullWriteInput,
      category="cull")
def cull_write(inp: CullWriteInput) -> dict[str, Any]:
    """Write ratings, labels and group keywords to XMP sidecars; existing ratings stay unless
    `overwrite_ratings`."""
    return _catalog(inp.folder).write_xmp(inp.overwrite)


@tool("cull_plan", "The kept photos as processing jobs in order: which prepare_* tool to call "
      "with which files (HDR, focus, panorama, astro, timelapse, single edits).",
      CullFolderInput, category="cull")
def cull_plan(inp: CullFolderInput) -> dict[str, Any]:
    """Ready-to-run jobs for the kept photos: `prepare_edit`, `prepare_hdr`, `prepare_focus`,
    `prepare_panorama`, `prepare_astro_stack`, `prepare_timelapse` with their arguments."""
    cat = _catalog(inp.folder)
    jobs = cat.tasks()
    if not jobs:
        return {"jobs": [], "message": "nothing kept yet; run cull_group first"}
    return {"jobs": jobs}
