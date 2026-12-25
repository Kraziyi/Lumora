"""Colour looks for landscapes and cities, tried in several strengths side by side.

A look is data: the two colours of a `palette`. Trying looks adds one state per look and
strength beside each other on the photo's current edit and leaves the edit itself where it is,
so the look stays apart from the edit below: another one replaces it, and `edit_strength`
changes the dose of a chosen one later. Which one to keep is the person's (or the AI's) choice.

Photos given together get one look as a set. The same settings leave a blue and a cyan sky apart,
because each colour only goes part of the way, so the hues are shifted a little per photo until
they end where the middle of the set ends.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from lumora.core.params import PaletteParams

STRENGTHS = (0.4, 0.7)
MOST_ROWS = 12
MATCH_SIDE = 160
FAR = 30  # degrees a look's hue may move for one photo of a set
STEP = 3
LEAST_COLOUR = 0.004  # mean Oklab chroma of warm (or cool) light worth matching
SHEET_WIDTH = 2400
BAR = 34  # px above each picture for its label


@dataclass(frozen=True)
class Look:
    description: str
    palette: dict[str, float]


LOOKS: dict[str, Look] = {
    "violet_gold": Look("dusk: violet shade, golden light", {"warm_hue": 28, "cool_hue": 276}),
    "rose_blue": Look("soft pink light, blue shade", {"warm_hue": 335, "cool_hue": 225}),
    "gold_teal": Look("golden light, teal shade", {"warm_hue": 28, "cool_hue": 192}),
    "coral_blue": Look("coral light, clean blue shade", {"warm_hue": 12, "cool_hue": 225}),
}


class LookSpec(BaseModel):
    """Two colours of your own instead of a named look; hues as in `palette`."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field("own colours", max_length=24)
    warm_hue: float = Field(ge=0, le=360)
    cool_hue: float = Field(ge=0, le=360)
    balance: float = Field(0.0, ge=-1, le=1)
    saturation: float = Field(0.0, ge=-1, le=1)


def _named(look: str | LookSpec) -> tuple[str, dict[str, float]]:
    if isinstance(look, LookSpec):
        return look.name, look.model_dump(exclude={"name"})
    if look not in LOOKS:
        raise ValueError(f"no look '{look}'; there are: " + ", ".join(LOOKS))
    return look, dict(LOOKS[look].palette)


# ---- one look across a set ------------------------------------------------------------------

def side_hues(before: np.ndarray, after: np.ndarray) -> dict[str, float | None]:
    """Mean Oklab hue (degrees) in `after` of what was warm and what was cool light in `before`
    (working-space RGB, same size); None for a side with hardly any colour."""
    from lumora.single.filters import smoothstep
    from lumora.single.palette import SOFT, to_oklab, warmth

    a, b = to_oklab(np.maximum(before, 0)), to_oklab(np.maximum(after, 0))
    w = warmth(a)
    out: dict[str, float | None] = {}
    for side, share in (("warm", smoothstep(w, 0.0, SOFT)), ("cool", smoothstep(-w, 0.0, SOFT))):
        x, y = float((share * b[..., 1]).mean()), float((share * b[..., 2]).mean())
        out[side] = float(np.degrees(np.arctan2(y, x))) if np.hypot(x, y) > LEAST_COLOUR else None
    return out


def _away(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def match_set(pictures: Sequence[np.ndarray], look: PaletteParams) -> list[PaletteParams]:
    """`look` for each small picture (working-space RGB, without a palette), with its hues moved
    by at most `FAR` degrees so that warm light, and cool light, ends at the set's middle hue."""
    from lumora.single.palette import apply_palette

    ends = [side_hues(im, apply_palette(im, look)) for im in pictures]
    fitted = [look] * len(pictures)
    for side in ("warm", "cool"):
        have = [e[side] for e in ends if e[side] is not None]
        if len(have) < 2:
            continue
        # the hue with the least distance to all others: one odd photo does not pull it
        goal = min(have, key=lambda h: sum(_away(h, o) for o in have))
        field = f"{side}_hue"
        for i, im in enumerate(pictures):
            if ends[i][side] is None:
                continue
            tries = [look.model_copy(update={field: (getattr(look, field) + d) % 360})
                     for d in sorted(range(-FAR, FAR + 1, STEP), key=abs)]
            best = min(tries, key=lambda p: round(_away(
                side_hues(im, apply_palette(im, p))[side] or goal, goal)))
            fitted[i] = fitted[i].model_copy(update={field: getattr(best, field)})
    return fitted


# ---- the sheet ------------------------------------------------------------------------------

def labelled_grid(rows: Sequence[Sequence[tuple[str, np.ndarray]]]) -> np.ndarray:
    """Rows of (label, sRGB display picture) with each label above its picture. A picture keeps
    its proportions; every column is as wide as the others."""
    import cv2

    cols = max(len(r) for r in rows)
    width = min(max(im.shape[1] for r in rows for _, im in r), (SHEET_WIDTH - 8) // cols - 8)
    lines = []
    for r in rows:
        height = max(round(im.shape[0] * min(1.0, width / im.shape[1])) for _, im in r)
        line = np.full((height + BAR + 8, 8 + cols * (width + 8), 3), 28, np.uint8)
        for c, (label, im) in enumerate(r):
            s = min(width / im.shape[1], height / im.shape[0])
            small = cv2.resize(im, (max(1, round(im.shape[1] * s)), max(1, round(im.shape[0] * s))),
                               interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            x = 8 + c * (width + 8)
            line[BAR:BAR + small.shape[0], x:x + small.shape[1]] = np.round(
                255 * np.clip(small, 0, 1)).astype(np.uint8)
            # the drawing font knows ASCII only
            text = label.encode("ascii", "replace").decode()
            size = min(0.7, 0.7 * width / max(1, cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0][0]))
            cv2.putText(line, text, (x, BAR - 11), cv2.FONT_HERSHEY_SIMPLEX, size,
                        (242, 242, 242), 1, cv2.LINE_AA)
        lines.append(line)
    return np.concatenate(lines).astype(np.float32) / 255


# ---- trying looks ---------------------------------------------------------------------------

def _below(s) -> Any:
    """The state a look goes on: HEAD, or the edit under it when HEAD is a look itself."""
    n = s.node()
    while n.parent and "look" in n.extra:
        n = s.node(n.parent)
    return n


def _check_input(images, looks, strengths) -> None:
    if not images:
        raise ValueError("no photos given")
    if not looks:
        raise ValueError("no looks given; there are: " + ", ".join(LOOKS))
    if not 1 <= len(strengths) <= 4 or not all(0 < x <= 1 for x in strengths):
        raise ValueError("give one to four strengths, each above 0 and up to 1")
    if len(images) * len(looks) > MOST_ROWS:
        raise ValueError(f"{len(images)} photos with {len(looks)} looks do not fit on one sheet; "
                         f"at most {MOST_ROWS} rows")


def try_looks(images: Sequence[Path | str], looks: Sequence[str | LookSpec] = ("violet_gold",),
              strengths: Sequence[float] = STRENGTHS, match: bool = True) -> dict[str, Any]:
    """Add each look at each strength as a `variant` state on every photo, without moving HEAD,
    and draw them on one sheet beside the photo as it is. With `match`, several photos are
    fitted to each other. A photo whose palette is locked is skipped."""
    from lumora.ai.checks import run_checks
    from lumora.ai.session import CHECK_SIDE, EditSession

    _check_input(images, looks, strengths)
    named = [_named(x) for x in looks]
    paths = list(dict.fromkeys(Path(p).resolve() for p in images))
    result: list[dict[str, Any]] = []
    open_: list[tuple[Any, Any, dict[str, Any]]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(2, "file not found", str(path))
        s = EditSession.open(path)
        item: dict[str, Any] = {"image": str(path), "variants": []}
        result.append(item)
        if any(lock.split(".")[0] == "palette" for lock in s.state.locks):
            item["skipped"] = "the palette is locked on this photo"
            continue
        s._ensure_root()
        open_.append((s, _below(s), item))
    if not open_:
        return {"photos": result, "images": []}

    plain = [s._render_small(n.params.model_copy(update={"palette": PaletteParams()}), MATCH_SIDE)
             for s, n, _ in open_] if match and len(open_) > 1 else None
    todo: list[list[tuple[str, float, PaletteParams]]] = [[] for _ in open_]
    for name, colours in named:
        for x in strengths:
            look = PaletteParams(amount=x, **colours)
            fitted = match_set(plain, look) if plain else [look] * len(open_)
            for own, p in zip(todo, fitted, strict=True):
                own.append((name, x, p))

    rows = []
    for (s, below, item), own in zip(open_, todo, strict=True):
        nodes = s.add_variants(below.id, [
            (f"{name} {x:g}", {"palette": p.model_dump()}, {"look": name, "strength": x})
            for name, x, p in own])
        start = s.start_view(below.params, CHECK_SIDE)
        now = s._display(below.params, CHECK_SIDE)
        shots = []
        for (name, x, p), n in zip(own, nodes, strict=True):
            shot = s._display(n.params, CHECK_SIDE)
            shots.append((f"{name} {x:g}  ({n.id})", shot))
            v: dict[str, Any] = {"node": n.id, "look": name, "strength": x,
                                 "warm_hue": p.warm_hue, "cool_hue": p.cool_hue}
            colour = s._colour(n.params, shot, start)
            if found := run_checks(colour):
                v["checks"], v["pushed_by"] = found, colour["pushed_by"]
            item["variants"].append(v)
        title = f"{Path(item['image']).stem}: now ({below.id})"
        for i in range(0, len(shots), len(strengths)):
            rows.append([(title, now), *shots[i:i + len(strengths)]])
    first = open_[0][0]
    ids = "_".join(v["node"] for v in open_[0][2]["variants"])
    sheet = first._write(labelled_grid(rows), first.dir_for(first.image) / "compare"
                         / f"looks_{ids}.jpg")
    return {"photos": result, "images": [str(sheet)]}
