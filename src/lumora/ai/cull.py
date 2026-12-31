"""Culling decisions as AI tasks (issue #50): what a group is, which frames of each group
to keep, and which of the winners deserve a careful edit.

    cat = Catalog(folder); cat.scan()
    req = build_group_request(cat, next_groups(cat))   # up to 24 frames on one sheet
    apply_groups(cat, req, answer, by="claude")        # recorded, person's choices kept

The model sees one numbered contact sheet, a table of measurements, the group kinds, the
folder's taste notes and what the person already decided here. Frames a person decided are
marked locked and an answer that changes them is refused. Rule fallback: best technical
score per burst, whole sets for merges, only hopeless frames rejected.
"""

from __future__ import annotations

import json
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task
from lumora.cull.bird import usable
from lumora.cull.catalog import Catalog, read_thumb
from lumora.cull.measure import EYE_OPEN, rejects
from lumora.ingest.grouping import KINDS, MERGE_KINDS

MAX_FRAMES = 24
MAX_PICKS = 36
SHEET_SIDE = 1024
PICK_ONE = ("burst", "near_duplicate")


# ---- shared: sheets and rows -----------------------------------------------------------------

def sheet(tiles: list[np.ndarray | None], labels: list[str], side: int = SHEET_SIDE,
          max_tile: int = 480) -> bytes:
    """Numbered tiles (uint8 RGB, any shape, letterboxed) on one JPEG of at most `side` px."""
    from lumora.core.frames import encode_jpeg

    n = max(1, len(tiles))
    cols = int(np.ceil(np.sqrt(n)))
    rows = -(-n // cols)
    t = min(max_tile, side // cols, side // rows)
    grid = np.zeros((rows * t, cols * t, 3), np.uint8)
    for i, (img, label) in enumerate(zip(tiles, labels, strict=True)):
        r, c = divmod(i, cols)
        cell = grid[r * t:(r + 1) * t, c * t:(c + 1) * t]
        if img is not None:
            s = min(t / img.shape[0], t / img.shape[1])
            small = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                               interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            y, x = (t - small.shape[0]) // 2, (t - small.shape[1]) // 2
            cell[y:y + small.shape[0], x:x + small.shape[1]] = small
        cv2.rectangle(cell, (0, 0), (9 * len(label) + 8, 18), (0, 0, 0), -1)
        cv2.putText(cell, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 90), 1,
                    cv2.LINE_AA)
    return encode_jpeg(grid.astype(np.float32) / 255.0)


def _brief(m: dict[str, Any]) -> dict[str, Any]:
    """The measurements a model needs, short."""
    out: dict[str, Any] = {"score": m["score"], "focus": m["focus"]}
    if m["motion"]["strength"] > 0.6:
        out["motion_blur"] = m["motion"]["strength"]
    ex = m["exposure"]
    out["brightness"] = ex["median"]
    if ex["clipped_pct"] > 1:
        out["clipped_pct"] = ex["clipped_pct"]
    if m.get("faces"):
        out["faces"] = [{k: f[k] for k in ("sharp", "eyes_open", "smile", "cut") if k in f}
                        for f in m["faces"]]
    if "bird" in m:
        b = m["bird"]
        out["bird"] = {"eye": b["eye_sharpness"], "body": b["body_sharpness"],
                       "sharp_part": b["subject_sharp_frac"], "size": b["subject_frac"]}
        if not b["eye_visible"]:
            out["bird"]["eye"] = "not found"
        if b.get("white_clip_pct", 0) > 1:
            out["bird"]["blown_pct"] = b["white_clip_pct"]
        if not usable(b):  # soft body or blown feathers
            out["bird"]["spoiled"] = True
    if "astro" in m:
        out["astro"] = {k: m["astro"][k] for k in ("stars", "fwhm_px", "elongation")}
    return out


class CullFrame(BaseModel):
    id: str
    file: str
    metrics: dict[str, Any] = {}
    problem: str | None = Field(None, description="Measured defect that spoils the frame")
    locked: dict[str, Any] | None = Field(None, description="The person's decision; keep it")


def _row(f: CullFrame) -> str:
    """One table line for the model; file names stay on this machine."""
    return json.dumps({k: v for k, v in f.model_dump(exclude={"file"}).items()
                       if v is not None}, separators=(",", ":"))


# ---- 1. grouping_review ------------------------------------------------------------------------

class ReviewGroup(BaseModel):
    group: str
    rule_kind: str
    why: str = ""
    frames: int
    exposure: dict[str, Any] = {}


class GroupingRequest(BaseModel):
    groups: list[ReviewGroup]
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class GroupKind(BaseModel):
    group: str
    kind: Literal["single", "burst", "near_duplicate", "bracket", "focus_stack", "panorama",
                  "astro_stack", "timelapse"]
    reason: str = ""


class GroupingReview(BaseModel):
    groups: list[GroupKind]


GROUPING_SYSTEM = """You check how Lumora grouped photos of one shoot where the rules were unsure.
Image i shows the frames of group i in capture order (at most 9, evenly spread).
Say what each group is:
- burst: same view and exposure, a moment repeated; one frame gets picked.
- near_duplicate: the same view retaken; one frame gets picked.
- focus_stack: still view, the sharp zone moves from near to far. Merged.
- panorama: the camera turns, neighbouring frames overlap. Merged.
- bracket: the same view at different exposures. Merged for HDR.
- astro_stack: repeated long exposures of a night sky. Stacked.
- timelapse: many frames at a regular interval, made to become a video.
- single: the frames have nothing to do with each other.
Answer with one JSON object only, one entry per group id:
{"groups": [{"group": str, "kind": str, "reason": str}]}"""


class GroupingReviewTask(AITask[GroupingRequest, GroupingReview]):
    name = "grouping_review"
    output = GroupingReview

    def system(self) -> str:
        return GROUPING_SYSTEM

    def message(self, req: GroupingRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps({"image": i, **g.model_dump()}) for i, g in enumerate(req.groups)]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: GroupingRequest, out: GroupingReview) -> None:
        _exact([g.group for g in req.groups], [g.group for g in out.groups], "group")
        size = {g.group: g.frames for g in req.groups}
        for g in out.groups:
            if g.kind in MERGE_KINDS and size[g.group] < 2:
                raise TaskError(f"{g.group} has one frame; it cannot be a {g.kind}")

    def fallback(self, req: GroupingRequest) -> GroupingReview:
        return GroupingReview(groups=[GroupKind(group=g.group, kind=g.rule_kind,
                                                reason=f"rule: {g.why}") for g in req.groups])

    def dump(self, req: GroupingRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> GroupingRequest:
        return GroupingRequest.model_validate({**data, "thumbnails": images})


def _exact(want: list[str], got: list[str], what: str) -> None:
    if sorted(want) != sorted(got):
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        raise TaskError(f"need exactly one entry per {what} id; missing {missing}, "
                        f"unknown or repeated {extra or 'repeated ids'}")


GROUPING_TASK = register_task(GroupingReviewTask())


def build_grouping_request(cat: Catalog, groups: list[str] | None = None,
                           prompt: str | None = None, limit: int = 8) -> GroupingRequest:
    gs = [cat.group(g) for g in groups] if groups else \
        [g for g in cat.groups if g["confidence"] < 0.6]
    infos, thumbs = [], []
    for g in gs[:limit]:
        names = g["photos"]
        k = sorted({round(i * (len(names) - 1) / 8) for i in range(9)}) if len(names) > 9 \
            else range(len(names))
        thumbs.append(sheet([read_thumb(cat.thumb_path(names[i])) for i in k],
                            [str(i) for i in k], side=640))
        ps = [cat.photos[n] for n in names]
        infos.append(ReviewGroup(
            group=g["id"], rule_kind=g["kind"], why=g["why"], frames=len(names),
            exposure={"exposure_s": sorted({p["exposure_s"] for p in ps if p["exposure_s"]})[:6],
                      "iso": sorted({p["iso"] for p in ps if p["iso"]})[:4],
                      "focal_length": ps[0]["focal_length"]}))
    return GroupingRequest(groups=infos, prompt=prompt, thumbnails=thumbs)


def apply_grouping(cat: Catalog, out: GroupingReview, by: str) -> list[dict[str, Any]]:
    changed = []
    for g in out.groups:
        old = cat.group(g.group)["kind"]
        cat.set_kind(g.group, g.kind, by, g.reason)
        if g.kind != old:
            changed.append({"group": g.group, "from": old, "to": g.kind})
    return changed


# ---- 2. cull_group -----------------------------------------------------------------------------

class CullSet(BaseModel):
    group: str
    kind: str
    frames: list[CullFrame]
    more_frames: int = Field(0, description="Frames of this group left to the rule")


class CullRequest(BaseModel):
    sets: list[CullSet]
    prompt: str | None = None
    taste: str = ""
    history: list[str] = Field([], description="What the person decided in this folder so far")
    heads: bool = Field(False, description="The sheet shows head crops, not whole frames")
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class FramePick(BaseModel):
    id: str
    keep: bool
    rating: int = Field(..., ge=-1, le=5)
    label: str | None = None
    reason: str = ""


class MergeChoice(BaseModel):
    do: bool = True
    reference: str | None = None
    reason: str = ""


class SetPick(BaseModel):
    group: str
    frames: list[FramePick]
    merge: MergeChoice | None = None


class CullAnswer(BaseModel):
    groups: list[SetPick]
    message: str = ""


CULL_SYSTEM = """You cull a photographer's shoot: decide which frames are worth keeping.
Image 0 is a contact sheet; every tile carries its frame id. When there is an image 1, it
shows the faces of the same frames close up (black where a frame has none).
The table lists each group, its kind and per frame: score (technical, 0..1), focus (1.0+
crisp, 0.5 soft, 0.35 blurred), motion_blur, brightness, clipped_pct, faces (sharp,
eyes_open 0..1, smile = mouth width, cut = touches the frame edge), bird (eye and body
sharpness, sharp_part = share of the bird that is sharp, size in the frame; spoiled =
soft body or blown feathers), astro, and
problem when a measurement says the frame is spoiled.
Decide per frame: keep, rating, label (optional colour: red, yellow, green, blue, purple)
and a short reason a photographer understands ("only frame with everyone's eyes open").
Ratings: 5 = edit carefully, 4 = the pick of its group, 3 = keep as material, 1-2 = weaker
alternative (keep false), -1 = reject (technically hopeless).
- burst / near_duplicate: normally keep one. Judge the moment first (expression, gesture,
  pose, nothing in the way), then sharpness where it matters. A soft frame never wins for
  its moment unless every frame is soft. For people: everyone's eyes open. For birds: a sharp
  eye and a sharp body, then the pose, wings and where the bird looks; "not found" may only
  mean the eye is hard to see, look at the crop.
- bracket, focus_stack, panorama, astro_stack, timelapse are source frames of one picture:
  keep the set together, drop only frames that spoil it (shake, a car's lights, clouds)
  and say in "merge" whether to merge and which frame is the reference.
- single: keep it if you would show it or use it; do not pad.
Numbers can mislead (a backlit or dark photo may be meant that way); trust your eyes on
the sheet for content, the numbers for sharpness. Frames marked locked were decided by the
photographer: repeat that keep and rating. Learn from history and taste notes.
Answer with one JSON object only, with every group and every frame id listed:
{"groups": [{"group": str, "frames": [{"id": str, "keep": bool, "rating": int,
  "label": str|null, "reason": str}], "merge": {"do": bool, "reference": id|null,
  "reason": str} | null}], "message": str}"""


class CullGroupTask(AITask[CullRequest, CullAnswer]):
    name = "cull_group"
    output = CullAnswer

    def system(self) -> str:
        return CULL_SYSTEM

    def message(self, req: CullRequest) -> tuple[str, list[bytes]]:
        lines = []
        if req.prompt:
            lines.append(f"Photographer's request: {req.prompt}")
        if req.taste:
            lines.append(f"Taste notes:\n{req.taste}")
        if req.history:
            lines.append("Decided by the photographer here: " + "; ".join(req.history))
        if req.heads:
            lines.append("The sheet shows the head region of each frame.")
        for s in req.sets:
            extra = f", {s.more_frames} more not shown" if s.more_frames else ""
            lines.append(f"Group {s.group} ({s.kind}{extra}):")
            lines += ["  " + _row(f) for f in s.frames]
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: CullRequest, out: CullAnswer) -> None:
        _exact([s.group for s in req.sets], [g.group for g in out.groups], "group")
        sets = {s.group: s for s in req.sets}
        for g in out.groups:
            s = sets[g.group]
            _exact([f.id for f in s.frames], [f.id for f in g.frames], f"frame ({g.group})")
            by_id = {f.id: f for f in g.frames}
            for f in s.frames:
                if f.locked and (by_id[f.id].keep != f.locked["keep"]
                                 or by_id[f.id].rating != f.locked["rating"]):
                    raise TaskError(f"{f.id} was decided by the photographer (keep "
                                    f"{f.locked['keep']}, rating {f.locked['rating']}); keep it")
            for f in g.frames:
                if f.keep and f.rating < 0:
                    raise TaskError(f"{f.id}: keep true contradicts rating -1 (reject)")
            m = g.merge
            if m is not None and s.kind in MERGE_KINDS:
                if m.reference is not None and not (m.reference in by_id
                                                    and by_id[m.reference].keep):
                    raise TaskError(f"{g.group}: the merge reference must be a kept frame id")
                if m.do and sum(f.keep for f in g.frames) + s.more_frames < 2:
                    raise TaskError(f"{g.group}: a merge needs at least 2 kept frames")

    def fallback(self, req: CullRequest) -> CullAnswer:
        return CullAnswer(groups=[_rule_set(s) for s in req.sets],
                          message="rule: technical scores")

    def confidence(self, req: CullRequest, out: CullAnswer) -> float:
        """Low when the best two frames of a burst measure the same: that is taste."""
        worst = 0.9
        for s in req.sets:
            if s.kind in PICK_ONE and len(s.frames) > 1:
                top = sorted((f.metrics.get("score", 0) for f in s.frames), reverse=True)
                worst = min(worst, 0.4 + 5 * (top[0] - top[1]))
        return float(worst)

    def dump(self, req: CullRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> CullRequest:
        return CullRequest.model_validate({**data, "thumbnails": images})


def _stars(score: float) -> int:
    return max(1, round(score * 5))


def _rule_set(s: CullSet) -> SetPick:
    picks: dict[str, FramePick] = {}
    bad = {f.id: f.problem for f in s.frames if f.problem}
    order = sorted((f for f in s.frames if not bad.get(f.id)),
                   key=lambda f: (f.metrics.get("bird", {}).get("spoiled", False),
                                  -_eyes_ok(f.metrics), -f.metrics.get("score", 0), f.id))
    if s.kind in MERGE_KINDS and len(order) >= 2 or s.kind == "single":
        winners = {f.id for f in order}
    else:
        winners = {f.id for f in order[:1]}
        if any(f.locked and f.locked["keep"] for f in s.frames):
            winners = set()  # the person already picked from this burst
    for f in s.frames:
        score = f.metrics.get("score", 0)
        if f.locked:
            picks[f.id] = FramePick(id=f.id, keep=f.locked["keep"], rating=f.locked["rating"],
                                    reason="decided by the photographer")
        elif bad.get(f.id):
            picks[f.id] = FramePick(id=f.id, keep=False, rating=-1, reason=f"rule: {bad[f.id]}")
        elif f.id in winners:
            why = "source frame of the set" if s.kind in MERGE_KINDS else \
                "best technical score of the group" if len(s.frames) > 1 else "technical score"
            rating = 3 if s.kind in MERGE_KINDS else _stars(score)
            picks[f.id] = FramePick(id=f.id, keep=True, rating=rating, reason=f"rule: {why}")
        else:
            picks[f.id] = FramePick(id=f.id, keep=False, rating=min(2, _stars(score)),
                                    reason="rule: " + _weaker(f, order[0] if order else f))
    merge = None
    if s.kind in MERGE_KINDS:
        n = sum(p.keep for p in picks.values()) + s.more_frames
        merge = MergeChoice(do=n >= 2, reason="rule")
    return SetPick(group=s.group, frames=[picks[f.id] for f in s.frames], merge=merge)


def _eyes_ok(m: dict[str, Any]) -> bool:
    return all(f.get("eyes_open", 1) >= EYE_OPEN for f in m.get("faces") or [])


def _weaker(f: CullFrame, best: CullFrame) -> str:
    if not _eyes_ok(f.metrics) and _eyes_ok(best.metrics):
        return f"eyes closed, {best.id} has them open"
    a, b = f.metrics.get("focus"), best.metrics.get("focus")
    if a is not None and b is not None and a < 0.9 * b:
        return f"softer than {best.id}"
    return f"similar to {best.id}"


def astro_outliers(frames: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Frames of a night sequence that spoil a stack: trailed stars, bloated stars, or cloud
    (areas that lose their stars compared with the rest of the sequence, issue #6)."""
    a = {k: m["astro"] for k, m in frames.items() if "astro" in m}
    if len(a) < 3:
        return {}
    fw = np.median([v["fwhm_px"] for v in a.values() if v["stars"]] or [0])
    el = np.median([v["elongation"] for v in a.values() if v["stars"]] or [1])
    tiles = np.median([v["tiles"] for v in a.values()], axis=0)
    seen = tiles >= 2
    out = {}
    for k, v in a.items():
        cloud = float((np.asarray(v["tiles"])[seen] < 0.35 * tiles[seen]).mean()) if seen.any() \
            else 0.0
        if cloud > 0.35:
            out[k] = f"cloud hides the stars in {cloud:.0%} of the sky"
        elif v["elongation"] > max(1.6, 1.35 * el):
            out[k] = f"trailed stars (elongation {v['elongation']:.1f})"
        elif fw and v["fwhm_px"] > 1.4 * fw:
            out[k] = f"bloated stars (FWHM {v['fwhm_px']:.1f} px, others {fw:.1f})"
    return out if len(out) <= len(a) / 2 else {}


CULL_TASK = register_task(CullGroupTask())


def next_groups(cat: Catalog, limit: int = MAX_FRAMES) -> list[str]:
    """Ids of undecided groups that fit on one sheet (a larger group goes alone)."""
    out, n = [], 0
    for g in cat.groups:
        if all(p in cat.decisions for p in g["photos"]):
            continue
        k = min(len(g["photos"]), limit)
        if out and n + k > limit:
            break
        out.append(g["id"])
        n += k
        if n >= limit:
            break
    return out


def _shown(cat: Catalog, g: dict[str, Any]) -> list[str]:
    """At most MAX_FRAMES frames of a group: the person's and the technically best of a
    burst; an even sample of a sequence."""
    names = g["photos"]
    if len(names) <= MAX_FRAMES:
        return names
    if g["kind"] in MERGE_KINDS:
        k = {round(i * (len(names) - 1) / (MAX_FRAMES - 1)) for i in range(MAX_FRAMES)}
        return [names[i] for i in sorted(k)]
    best = sorted(names, key=lambda n: (not cat.is_locked(n),
                                        -cat.photos[n]["metrics"]["score"]))[:MAX_FRAMES]
    return [n for n in names if n in best]


def build_group_request(cat: Catalog, groups: list[str], prompt: str | None = None
                        ) -> CullRequest:
    from lumora.ai.session import read_taste

    sets, names = [], []
    i = 0
    for gid in groups:
        g = cat.group(gid)
        shown = _shown(cat, g)
        if names and len(names) + len(shown) > MAX_FRAMES:
            raise ValueError(f"these groups have more than {MAX_FRAMES} frames together; "
                             "ask for fewer groups at a time")
        frames = []
        full = {n: cat.photos[n]["metrics"] for n in g["photos"]}
        spoiled = {n: rejects(m) for n, m in full.items()}
        if g["kind"] == "astro_stack":
            spoiled |= astro_outliers(full)
        for n in shown:
            i += 1
            d = cat.decisions.get(n)
            frames.append(CullFrame(
                id=f"f{i}", file=n, metrics=_brief(full[n]), problem=spoiled[n],
                locked={"keep": d["keep"], "rating": d["rating"]}
                if d and cat.is_locked(n) else None))
        sets.append(CullSet(group=gid, kind=g["kind"], frames=frames,
                            more_frames=len(g["photos"]) - len(shown)))
        names += shown
    birds = [n for n in names if "bird" in cat.photos[n]["metrics"]]
    heads = [read_thumb(cat.head_path(n)) for n in names]
    labels = [f.id for s in sets for f in s.frames]
    only_heads = len(birds) == len(names) and bool(names) and all(h is not None for h in heads)
    if only_heads:
        thumbs = [sheet(heads, labels)]
    else:
        thumbs = [sheet([read_thumb(cat.thumb_path(n)) for n in names], labels)]
        if any(h is not None for h in heads):
            thumbs.append(sheet(heads, labels))
    from lumora.cull.taste import history_notes

    return CullRequest(sets=sets, prompt=prompt, taste=read_taste(cat.folder)[-1500:],
                       history=history_notes(cat), heads=only_heads, thumbnails=thumbs)


def apply_groups(cat: Catalog, req: CullRequest, out: CullAnswer, by: str) -> dict[str, Any]:
    """Record an answer. Frames of a group that were not shown follow the rule."""
    files = {f.id: f.file for s in req.sets for f in s.frames}
    changes: dict[str, dict[str, Any]] = {}
    for g in out.groups:
        for f in g.frames:
            changes[files[f.id]] = f.model_dump(exclude={"id"})
        group = cat.group(g.group)
        for n in group["photos"]:
            if n not in changes:
                whole = group["kind"] in MERGE_KINDS
                changes[n] = {"keep": whole, "rating": 3 if whole else 1,
                              "reason": "not shown: " + ("kept with its set" if whole else
                                                         "lower technical score")}
        if g.merge is not None:
            group["merge"] = {"do": g.merge.do, "reference": files.get(g.merge.reference or ""),
                              "reason": g.merge.reason}
    skipped = cat.decide(changes, by)
    return {"decided": len(changes) - len(skipped), "kept_by_person": skipped,
            "people": people_report(cat, [g.group for g in out.groups])}


def people_report(cat: Catalog, groups: list[str]) -> list[dict[str, Any]]:
    """For group photos: the frames where everybody's eyes are open, or, when there is none,
    which frame is best for each person (left to right). Heads are never swapped (#139)."""
    out = []
    for gid in groups:
        g = cat.group(gid)
        rows = {n: cat.photos[n]["metrics"].get("faces") or [] for n in g["photos"]}
        n_people = max((len(v) for v in rows.values()), default=0)
        if n_people < 2 or len(rows) < 2:
            continue
        full = {n: [f for f in v if "eyes_open" in f] for n, v in rows.items()}
        full = {n: v for n, v in full.items() if len(v) == n_people}
        good = [n for n, v in full.items() if all(f["eyes_open"] >= EYE_OPEN for f in v)]
        entry: dict[str, Any] = {"group": gid, "people": n_people, "all_eyes_open": good}
        if not good and full:
            entry["best_per_person"] = [
                max(full, key=lambda n, i=i: (full[n][i]["eyes_open"] >= EYE_OPEN,
                                              full[n][i]["sharp"] or 0))
                for i in range(n_people)]
        out.append(entry)
    return out


# ---- 3. cull_shortlist ---------------------------------------------------------------------------

class ShortlistRequest(BaseModel):
    frames: list[CullFrame]
    target: int = Field(..., ge=1)
    prompt: str | None = None
    taste: str = ""
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class Pick(BaseModel):
    id: str
    reason: str = ""


class Shortlist(BaseModel):
    picks: list[Pick] = Field(..., description="Best first")
    message: str = ""


SHORTLIST_SYSTEM = """You choose the photos of a shoot that deserve a careful edit.
Image 0 is a contact sheet of the photos that won their groups; every tile carries its id.
Choose at most `target` of them, best first. Judge light, composition, moment and subject;
prefer a varied set that tells the story of the shoot over several versions of one view.
Choose fewer when the rest is not good enough. Give one short reason per pick.
Answer with one JSON object only:
{"picks": [{"id": str, "reason": str}], "message": str}"""


class ShortlistTask(AITask[ShortlistRequest, Shortlist]):
    name = "cull_picks"
    old_names = ("cull_shortlist",)
    output = Shortlist

    def system(self) -> str:
        return SHORTLIST_SYSTEM

    def message(self, req: ShortlistRequest) -> tuple[str, list[bytes]]:
        lines = [f"target: {req.target}"]
        if req.prompt:
            lines.append(f"Photographer's request: {req.prompt}")
        if req.taste:
            lines.append(f"Taste notes:\n{req.taste}")
        lines += [_row(f) for f in req.frames]
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: ShortlistRequest, out: Shortlist) -> None:
        ids = [p.id for p in out.picks]
        unknown = sorted(set(ids) - {f.id for f in req.frames})
        if unknown:
            raise TaskError(f"unknown frame ids {unknown}")
        if len(set(ids)) != len(ids):
            raise TaskError("each frame can be picked once")
        if len(ids) > req.target:
            raise TaskError(f"pick at most {req.target} frames, got {len(ids)}")

    def fallback(self, req: ShortlistRequest) -> Shortlist:
        best = sorted(req.frames, key=lambda f: (-f.metrics.get("score", 0), f.id))
        return Shortlist(picks=[Pick(id=f.id, reason="rule: technical score")
                                for f in best[:req.target]], message="rule")

    def dump(self, req: ShortlistRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> ShortlistRequest:
        return ShortlistRequest.model_validate({**data, "thumbnails": images})


SHORTLIST_TASK = register_task(ShortlistTask())


def build_shortlist_request(cat: Catalog, target: int = 10, prompt: str | None = None
                            ) -> ShortlistRequest:
    """Winners of every group (one frame stands for a set that will be merged)."""
    from lumora.ai.session import read_taste

    names = []
    for g in cat.groups:
        keep = [n for n in g["photos"] if cat.decisions.get(n, {}).get("keep")]
        if g["kind"] in MERGE_KINDS and keep:
            ref = (g.get("merge") or {}).get("reference")
            keep = [ref if ref in keep else keep[len(keep) // 2]]
        names += keep
    if not names:
        raise ValueError("no kept photos yet; run cull_group first")
    if len(names) > MAX_PICKS:
        names = sorted(names, key=lambda n: (-cat.decisions[n]["rating"],
                                             -cat.photos[n]["metrics"]["score"]))[:MAX_PICKS]
        names = [n for n in cat.photos if n in names]
    frames = [CullFrame(id=f"p{i}", file=n, metrics=_brief(cat.photos[n]["metrics"]))
              for i, n in enumerate(names, 1)]
    return ShortlistRequest(frames=frames, target=target, prompt=prompt,
                            taste=read_taste(cat.folder)[-1500:],
                            thumbnails=[sheet([read_thumb(cat.thumb_path(n)) for n in names],
                                              [f.id for f in frames])])


def apply_shortlist(cat: Catalog, req: ShortlistRequest, out: Shortlist, by: str
                    ) -> dict[str, Any]:
    """Picks get 5 stars; the person's own ratings stay."""
    files = {f.id: f.file for f in req.frames}
    changes = {files[p.id]: {"keep": True, "rating": 5, "reason": p.reason,
                             "label": cat.decisions[files[p.id]].get("label")}
               for p in out.picks}
    skipped = cat.decide(changes, by)
    return {"picks": [{"file": files[p.id], "reason": p.reason} for p in out.picks],
            "kept_by_person": skipped}


assert set(KINDS) == set(GroupKind.model_fields["kind"].annotation.__args__)
