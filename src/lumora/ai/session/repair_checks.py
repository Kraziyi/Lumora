"""What a new state does to the photo, worked out and checked before the state is kept.

`check_repairs` runs for every state that joins the edit. It turns strengths into places
(blemishes, stray hairs, the movement to undo), drops heals that would do harm, and adds
warnings that name what the AI or the person should look at.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from lumora.core.params import EditParams, HealSpot

if TYPE_CHECKING:
    from lumora.ai.session.history import Node
    from lumora.ai.session.session import EditSession

GONE_MAX = 6  # things ground cleaning took away named in a warning
EDGE_LOOK_MAX = 16  # heals and rebuild areas on an edge of light named for a closer look
AI_HEAL_REACH = 1.5  # heal radii an AI spot's patch reaches (hole 1.2, and its soft edge)
AI_HEAL_HAIR = 0.05  # an AI spot on the skin whose patch has more hair than this is refused
AI_HEAL_SKIN = 0.2  # "on the skin": more of its patch skin than this (a speck on the backdrop
# or on the clothes is another matter)


def check_repairs(s: EditSession, node: Node) -> None:
    """Resolve and check the repairs of `node`, which is about to join the edit."""
    r = node.params.retouch
    if r.blemish_removal > 0 or r.stray_hair_removal > 0 or any(
            hs.by in ("blemish", "hair") for hs in node.params.heal):
        _resolve_auto_heal(s, node)
    if any(hs.by == "ai" and hs.type == "spot" for hs in node.params.heal):
        _refuse_ai_heals_off_skin(s, node)
        _report_ai_heals_left_undone(s, node)
    if node.params.retouch.skin_rebuild:
        _report_rebuild_off_skin(s, node)
    if node.params.retouch.skin_rebuild or any(
            hs.by == "ai" and hs.type == "spot" for hs in node.params.heal):
        _report_edge_prints(s, node)
    if node.params.deblur.amount > 0:
        _resolve_deblur(s, node)
    g = node.params.ground
    if (g.clean or g.debris) and not (
            node.parent and s.node(node.parent).params.ground == g):
        node.warnings = [*node.warnings, "ground rebuilt: tracks and marks were replaced by "
                         "made-up ground; tell the photographer (contests may forbid it)"]
        gone = ground_removed(s, node.params)
        if gone:
            names = ", ".join(f"({x:.2f}, {y:.2f})" for x, y in gone[:GONE_MAX])
            more = f" and {len(gone) - GONE_MAX} more" if len(gone) > GONE_MAX else ""
            node.warnings = [*node.warnings, f"ground cleaning took away what stood out at "
                             f"{names}{more}: look at each before and after "
                             "(prepare_review enlarges them). A stain may go; a thing (a "
                             "board, a pole, a branch) must stay: cut it out with "
                             "segment_object and subtract it in ground.mask"]
    if node.params.scripted and node.parent:
        _report_stale_scripts(s, node)


def _report_stale_scripts(s: EditSession, node: Node) -> None:
    """A script worked on the photo as the repairs had left it."""
    from lumora.ai.scripted import repairs_mark

    before = s.node(node.parent).params
    stale = [st.id for st in node.params.scripted
             if st.made_on and repairs_mark(node.params, st.id) != st.made_on
             and repairs_mark(before, st.id) == st.made_on]
    if stale:
        node.warnings = [*node.warnings, f"the repairs before scripted step "
                         f"{', '.join(stale)} changed: look at its place; if it no longer "
                         "fits, make it anew (prepare_script with step)"]


PICK_FIRST = "blemishes wait for your choice"


def at_points(hs: HealSpot, points) -> bool:
    """Whether one of `points` marks the same spot as `hs` (its centre, give or take)."""
    x, y = hs.points[0]
    return any(np.hypot(x - px, y - py) <= 0.6 * hs.radius for px, py in points)


def left_alone(s: EditSession, node_id: str | None) -> list[tuple[float, float]] | None:
    """The spots somebody looked at and did not heal (lumora.ai.blemishes), up to `node_id`;
    None when nobody has picked since blemish removal was last off."""
    for n in reversed(s.path(node_id) if node_id else []):
        if n.params.retouch.blemish_removal <= 0:
            return None
        if "left" in n.extra:
            return [tuple(q) for q in n.extra["left"]]
    return None


def _planned_by_ai(s: EditSession, node: Node) -> bool:
    """Whether an AI, not the rule or a person, asked for what this state changes."""
    if node.kind == "strength":  # a person fades an AI's plan: the same plan
        node = s.state.nodes.get(node.extra.get("of", ""), node)
    return node.kind in ("ai", "stage", "variant") and node.by != "rule"


def _resolve_auto_heal(s: EditSession, node: Node) -> None:
    """Turn retouch.blemish_removal / stray_hair_removal into heal entries (by
    "blemish" / "hair") found on the source frame.

    Entries are inherited unchanged while the setting stays as the parent had it, and
    detected again when it changes; at 0 they are removed. Blemishes an AI's plan would add
    are not healed: they wait until somebody has looked at them (lumora.ai.blemishes).
    """
    parent = s.state.nodes.get(node.parent) if node.parent else None
    for by, field, label in (("blemish", "blemish_removal", "blemish"),
                             ("hair", "stray_hair_removal", "stray hair")):
        p = node.params
        want = getattr(p.retouch, field)
        have = [hs for hs in p.heal if hs.by == by]
        if want <= 0:
            if have:
                node.params = p.model_copy(update={
                    "heal": [hs for hs in p.heal if hs.by != by]})
            continue
        if by == "blemish" and node.extra.get("task") == "blemishes":
            continue  # these were picked one by one
        by_ai = by == "blemish" and _planned_by_ai(s, node)
        before = [hs for hs in parent.params.heal if hs.by == by] if parent else []
        waiting = parent.extra.get("blemishes_waiting", 0) if parent and by == "blemish" else 0
        if parent is not None and (have or waiting):
            pr, cr = parent.params.retouch, p.retouch
            same = (getattr(pr, field) == want and pr.heal_skip == cr.heal_skip
                    and (by != "blemish"
                         or (pr.keep_moles, pr.blemish_body, pr.freckles, pr.mole_heal)
                         == (cr.keep_moles, cr.blemish_body, cr.freckles,
                             cr.mole_heal)))
            if same and have == before:
                if waiting:
                    _wait(node, waiting, say=by_ai)
                continue
        if by == "blemish":
            found = s.blemishes(want, p.retouch.keep_moles,
                                   p.retouch.blemish_body, p.retouch.freckles,
                                   p.retouch.mole_heal).spots
        else:
            found = s.stray_hairs(want).strokes
        found = _skip_spots(found, p.retouch.heal_skip, s.frame().data.shape)
        left = left_alone(s, node.parent) if by == "blemish" else None
        if left:
            found = [hs for hs in found if not at_points(hs, left)]
        if by_ai:
            seen = [hs for hs in found if at_points(hs, [b.points[0] for b in before])]
            waiting, found = len(found) - len(seen), seen
            _wait(node, waiting)
        node.params = p.model_copy(update={
            "heal": [hs for hs in p.heal if hs.by != by] + list(found)})
        if not s.faces():
            node.warnings = [*node.warnings, f"retouch.{field}: no face was found "
                             "(face detection needs its model: compute_masks with "
                             "models: true downloads it), so nothing was healed"]
        elif not found and not left and not waiting:
            node.warnings = [*node.warnings, f"retouch.{field}: no {label} found at "
                             "this strength"]


def _wait(node: Node, n: int, say: bool = True) -> None:
    """Mark that `n` blemishes found in this state are not healed until somebody picks."""
    if n <= 0:
        return
    node.extra = {**node.extra, "blemishes_waiting": n}
    if say:
        node.warnings = [*node.warnings, f"{n} {PICK_FIRST}: nothing new was healed. "
                         "prepare_blemishes shows each one; heal those that should go"]


def _refuse_ai_heals_off_skin(s: EditSession, node: Node) -> None:
    """Drop AI heal spots on the skin whose patch reaches hair (round 12, 9390: heals on
    the cheek's edge against the hair cut a dark bite of hair into the cheek). Without a
    face there is no skin mask, and nothing is checked."""
    if not s.faces():
        return
    m = s.masks()
    skin, hair = m.get("skin"), m.get("hair")
    if skin is None:
        return
    h, w = skin.shape
    yy, xx = np.mgrid[0:h, 0:w]
    keep, dropped = [], []
    for hs in node.params.heal:
        if hs.by != "ai" or hs.type != "spot":
            keep.append(hs)
            continue
        (x, y), = hs.points[:1]
        # the hole and the ring the heal rebuilds it from (lumora.single.heal)
        r = max(1.5, AI_HEAL_REACH * hs.radius * w)
        disc = np.hypot(xx - x * w, yy - y * h) <= r
        if not disc.any():
            keep.append(hs)
            continue
        on_hair = 0.0 if hair is None else float((hair[disc] > 0.5).mean())
        on_skin = float((skin[disc] > 0.5).mean())
        if on_skin > AI_HEAL_SKIN and on_hair > AI_HEAL_HAIR:
            dropped.append(f"({x:.4f}, {y:.4f})")
        else:
            keep.append(hs)
    if dropped:
        node.params = node.params.model_copy(update={"heal": keep})
        node.warnings = [*node.warnings, "heal: dropped AI spot(s) at "
                         + ", ".join(dropped) + ": the patch reaches from the skin onto "
                         "hair, and a heal there would pull hair into the skin"]


def _report_ai_heals_left_undone(s: EditSession, node: Node) -> None:
    """Say which AI heal spots the renderer will leave undone: by an edge of light or
    hair, healing them would move the light, not take out a mark
    (lumora.single.heal.ai_heal_refused)."""
    from lumora.single.heal import ai_heal_refused

    img = s.frame().data
    undone = [f"({hs.points[0][0]:.4f}, {hs.points[0][1]:.4f})" for hs in node.params.heal
              if ai_heal_refused(img, hs)]
    if undone:
        node.warnings = [*node.warnings, "heal: AI spot(s) at " + ", ".join(undone)
                         + " left undone: they lie by an edge of light or of hair, and "
                         "a heal would move it (a dark patch, hair pulled in)"]


def _report_edge_prints(s: EditSession, node: Node) -> None:
    """Name the AI heals and skin_rebuild areas that lie on an edge of light, largest
    first: there a heal or a rebuild can leave a round print (9390 nose bridge, 9369
    cheek, e0e73 temple) that no measure tells from a good one, so the AI is to look at
    exactly these, enlarged with raised contrast."""
    from lumora.single.heal import ai_heal_by_an_edge
    from lumora.single.retouch.skin_rebuild import rebuild_by_an_edge

    img = s.frame().data
    h, w = img.shape[:2]
    heals = []  # (number in the heals view, x px, y px, radius px)
    for i, hs in enumerate(node.params.heal):
        r = ai_heal_by_an_edge(img, hs)
        if r is not None:
            heals.append((i + 1, hs.points[0][0] * w, hs.points[0][1] * h, float(r)))
    areas = node.params.retouch.skin_rebuild
    on_edge = rebuild_by_an_edge(img, areas)
    # one place to look at per area or cluster (9369: 24 on the edge, 16 listed hid
    # three inside the first rebuild area): heals inside a rebuild area go with it,
    # heals that overlap go together
    # heals where areas overlap go with the nearest one only (9369: heal 22 was listed
    # under two areas)
    near = {}
    for t in heals:
        d = [np.hypot(t[1] - a.x * w, t[2] - a.y * h) / (a.radius * w) for a in areas]
        if d and min(d) <= 1:
            near[t[0]] = int(np.argmin(d))
    places = []  # [x, y, radius, label, heal indices]
    for k, (a, on) in enumerate(zip(areas, on_edge, strict=True)):
        ax, ay, ar = a.x * w, a.y * h, a.radius * w
        inside = [t for t in heals if near.get(t[0]) == k]
        if on or inside:
            places.append([ax, ay, ar, f"skin_rebuild ({a.x:.4f}, {a.y:.4f})",
                           [t[0] for t in inside]])
    folded = {i for p in places for i in p[4]}
    groups: list[list[tuple[int, float, float, float]]] = []
    for t in heals:
        if t[0] in folded:
            continue
        near = [g for g in groups if any(np.hypot(t[1] - u[1], t[2] - u[2])
                                         <= t[3] + u[3] for u in g)]
        for g in near:
            groups.remove(g)
        groups.append([t] + [u for g in near for u in g])
    for g in groups:
        g.sort(key=lambda t: t[0])
        x, y = g[0][1], g[0][2]
        reach = max(np.hypot(u[1] - x, u[2] - y) + u[3] for u in g)
        places.append([x, y, reach, f"heal ({x / w:.4f}, {y / h:.4f})",
                       [u[0] for u in g]])
    if not places:
        return
    places.sort(key=lambda p: -p[2])

    def name(p: list) -> str:
        ids = ", ".join(str(i) for i in p[4])
        if p[3].startswith("skin_rebuild"):
            return p[3] + (f" with heals {ids}" if ids else "")
        return p[3] + (f" (heals {ids})" if len(p[4]) > 1 else f" (heal {ids})")

    names = [name(p) for p in places[:EDGE_LOOK_MAX]]
    more = len(places) - len(names)
    node.warnings = [*node.warnings, "look closely: " + ", ".join(names)
                     + (f" and {more} more" if more else "")
                     + " lie on an edge of light, where a heal or rebuild can leave a "
                     "round print (a disc evened out, or with its own rim): view each "
                     "enlarged with raised contrast and move, shrink or drop it if it "
                     "shows"]


def _report_rebuild_off_skin(s: EditSession, node: Node) -> None:
    """Name the skin_rebuild areas that lie mostly off the skin mask: the rebuild
    leaves them nearly as they are (e0e73: the fitted brow band ran across the
    temple, so the bumps there stayed without a word)."""
    from lumora.single.retouch.skin_rebuild import ON_SKIN, rebuild_coverage

    if not s.faces():
        return
    m = s.masks()
    if "skin" not in m:
        return
    h, w = m["skin"].shape[:2]
    areas = node.params.retouch.skin_rebuild
    off = [f"({a.x:.4f}, {a.y:.4f}) {c:.0%}"
           for a, c in zip(areas, rebuild_coverage(areas, m, h, w), strict=True)
           if a.strength > 0 and c is not None and c < ON_SKIN]
    if off:
        node.warnings = [*node.warnings, "retouch.skin_rebuild: area(s) at "
                         + ", ".join(off) + " on the skin mask; the rest (counted as "
                         "brow, hair, eye or not skin) is left as it is, so marks there "
                         "stay: check the skin and brows masks"]


def _resolve_deblur(s: EditSession, node: Node) -> None:
    """Measure the movement deblur.amount is to undo, once per edit; a blur that is too
    long or not a clear movement is refused."""
    from lumora.core.color import luminance
    from lumora.core.image import linear_to_srgb
    from lumora.single.deblur import MAX_LENGTH, MIN_LENGTH, MIN_SURE, measure_motion

    d = node.params.deblur
    if d.length:
        return
    masks, img = s.masks(), s.frame().data
    name = next((k for k in (d.mask, "bird", "subject") if k in masks), None)
    why = ""
    if name is None:
        why = "no bird or main subject was found to work on (segment_object can cut one out)"
    else:
        y = linear_to_srgb(np.clip(luminance(img), 0, 1)).astype(np.float32)
        m = measure_motion(y, masks[name])
        if m.length_px > MAX_LENGTH:
            why = f"moved {m.length_px:.0f} px, too far to recover"
        elif m.sure < MIN_SURE or m.length_px < MIN_LENGTH:
            why = "no clear, even movement was measured (missed focus cannot be undone)"
    if why:
        new = type(d)()
        node.warnings = [*node.warnings, f"deblur.amount rejected: {why}"]
    else:
        new = d.model_copy(update={
            "mask": name, "length": round(m.length_px / max(img.shape[:2]), 6),
            "angle_deg": round(m.deg, 1)})
    node.params = node.params.model_copy(update={"deblur": new})


def ground_removed(s: EditSession, params: EditParams) -> list[tuple[float, float]]:
    """Centres of what ground cleaning takes away, 0..1 of the picture as shown."""
    from lumora.masks.render import named_in, rasterize
    from lumora.single.ground import removed
    from lumora.single.lens import shown_points

    g = params.ground
    if not g.clean and not g.debris:
        return []
    img = np.asarray(s.frame().data, np.float32)
    masks = s.masks_for(params) or {}
    if any(k not in masks for k in named_in(g.mask)):
        return []
    boxes = removed(img, rasterize(g.mask, img, masks), g.clean, g.debris)
    at = shown_points(np.array([(x + w / 2, y + h / 2) for x, y, w, h in boxes]),
                      params.geometry, *img.shape[1::-1])
    return [(float(x), float(y)) for x, y in at if 0 <= x <= 1 and 0 <= y <= 1]


def _skip_spots(spots, skip, shape) -> list:
    """Auto-found heal spots without the ones at retouch.heal_skip points: a spot is left
    out when a point lies within its radius (at least 1 % of the width) of any of its
    points."""
    if not skip:
        return list(spots)
    h, w = shape[:2]
    out = []
    for hs in spots:
        r = max(hs.radius, 0.01) * w
        if not any(np.hypot((px - sx) * w, (py - sy) * h) <= r
                   for sx, sy in skip for px, py in hs.points):
            out.append(hs)
    return out
