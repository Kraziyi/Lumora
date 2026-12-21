"""What the photographer's own choices say, for the next culling request (#50, stage M4a).

Only comparisons inside a group count: a kept frame next to the ones passed over for it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lumora.cull.catalog import Catalog

_ASPECTS = {
    "the sharpest frame": lambda m: m.get("focus") or 0,
    "the brightest frame": lambda m: m["exposure"]["median"],
    "the frame with the widest smile": lambda m: (
        max((f.get("smile", 0) for f in m["faces"]), default=0) if m.get("faces") else None),
}


def import_ratings(cat: Catalog) -> list[str]:
    """Take ratings the photographer already gave in Lightroom / darktable (XMP sidecars) as
    their decisions: 3 stars and more keep, 1-2 stars pass, -1 reject. Unrated (0) photos and
    photos that already have a decision here are left alone."""
    from lumora.cull.xmp import read_sidecar, sidecar_path

    changes = {}
    for name in cat.photos:
        side = sidecar_path(cat.file(name))
        if name in cat.decisions or not side.exists():
            continue
        try:
            r = read_sidecar(side)["rating"]
        except (ValueError, OSError):
            continue
        if r:
            changes[name] = {"keep": r >= 3, "rating": r, "reason": "rated in the sidecar"}
    if changes:
        cat.decide(changes, "sidecar", person=True)
    return list(changes)


def history_notes(cat: Catalog, limit: int = 6) -> list[str]:
    """Short sentences for the model: the person's recent choices and any clear habit."""
    wins: dict[str, list[bool]] = {k: [] for k in _ASPECTS}
    recent = []
    for g in cat.groups:
        mine = [n for n in g["photos"] if cat.is_locked(n)]
        keep = [n for n in mine if cat.decisions[n]["keep"]]
        others = [n for n in g["photos"] if n not in keep]
        if not keep or not others:
            continue
        for what, value in _ASPECTS.items():
            vals: dict[str, Any] = {n: value(cat.photos[n]["metrics"]) for n in g["photos"]}
            if any(v is None for v in vals.values()):
                continue
            v = np.array(list(vals.values()), float)
            if np.ptp(v) > 0.05 * max(abs(v).max(), 1e-6):
                wins[what].append(max(vals, key=vals.get) in keep)
        why = cat.decisions[keep[0]]["reason"]
        if why and why != "rated in the sidecar":
            recent.append(f"kept {keep[0]} over {len(others)} others: {why}")
    out = []
    for what, w in wins.items():
        if len(w) >= 3 and np.mean(w) >= 0.75:
            out.append(f"kept {what} in {sum(w)} of {len(w)} groups")
        elif len(w) >= 4 and np.mean(w) <= 0.2:
            out.append(f"rarely kept {what} ({sum(w)} of {len(w)} groups)")
    return (out + recent[::-1])[:limit]
