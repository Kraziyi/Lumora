"""Work on many photos at once: sync one photo's look to others, export many.

Sync is the photographer's choice (like Lightroom's Sync Settings), not a judgement, so no
AI task is involved: the chosen sections of the source's HEAD replace the same sections of
each target's HEAD, as a new `sync` state. Fields the photographer locked on a target are
kept. The starting look taken from each
photo's own camera JPEG (`base`), framing (`geometry`), lens corrections and local masks are
per photo and are left out
unless named in `only`.

Healing (`heal`) is added to a target's own spots, never replaces them. Sensor dust
(by `detect`) sits at the same place in every frame and is always taken along. Spots placed
on the scene (a wire, clutter) go along only when `only` names `heal`, and only to photos
taken from the same position, moved to where the scene is there. Blemishes and stray hairs
belong to one face in one photo and are found again on each target.

`match_skin` (issue #136) keeps one person's skin the same colour across a set: after the
sync, each target's relative white balance (color.temperature_shift / tint_shift) is
fine-tuned so the median skin colour (CIELAB a, b) matches the source's. It needs faces on
the photos (the face detector); without them the target is left as synced, with a note.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from lumora.ai.plan import changed_paths, is_locked
from lumora.ai.session import EditSession
from lumora.core.export import ExportConfig, ExportOptions, load_export_config
from lumora.core.params import EditParams, HealSpot

# what a script made is made of one photo's own pixels and never copied to another
SECTIONS = [k for k in EditParams.model_fields if k not in ("version", "scripted")]
PER_PHOTO = ("base", "geometry", "lens", "local")
DEFAULT_SECTIONS = [s for s in SECTIONS if s not in PER_PHOTO]


def _near(a: HealSpot, b: HealSpot) -> bool:
    """The same repair: every point of `a` lies on a point of `b`."""
    return len(a.points) == len(b.points) and all(
        np.hypot(p[0] - q[0], p[1] - q[1]) < max(a.radius, b.radius) / 2
        for p, q in zip(a.points, b.points, strict=True))


def sync_heal(src: EditSession, target: EditSession, scene: bool
              ) -> tuple[list[HealSpot], dict[str, Any]]:
    """The target's heal list with the source's dust (and, with `scene`, its scene spots)."""
    spots = [s for s in src.current().heal if s.by not in ("blemish", "hair")]
    dust = [s for s in spots if s.by == "detect"]
    rest = [s for s in spots if s.by != "detect"]
    own = list(target.current().heal)
    notes = []
    if not spots:
        return own, {}
    a, b = src.frame().data, target.frame().data
    if a.shape != b.shape:
        return own, {"added": 0, "notes": ["another size or orientation than the source: "
                                           "heal spots were left out"]}
    if rest and not scene:
        notes.append(f"{len(rest)} spot(s) placed on the scene were left out; name heal in "
                     "only to copy them to photos of the same view")
        rest = []
    if rest:
        from lumora.multi.frame_blend import DifferentView, same_view

        h, w = a.shape[:2]
        try:
            warp, _ = same_view(a, b, Path(target.image).name)
            moved = []
            for s in rest:
                pts = [(warp @ (x * w, y * h, 1)) / (w, h) for x, y in s.points]
                if any(((p < 0) | (p > 1)).any() for p in pts):
                    notes.append("a spot outside this photo was left out")
                    continue
                moved.append(s.model_copy(update={
                    "points": [(float(x), float(y)) for x, y in pts]}))
            rest = moved
        except DifferentView:
            notes.append(f"{len(rest)} spot(s) placed on the scene were left out: this photo "
                         "shows another view")
            rest = []
    new = [s for s in dust + rest if not any(_near(s, o) for o in own)]
    info: dict[str, Any] = {"added": len(new)}
    if notes:
        info["notes"] = notes
    return own + new, info


def carried_locals(src: EditSession, target: EditSession) -> tuple[list, list[int]]:
    """The source's local adjustments that find their place on the target by themselves (sky,
    foreground, a brightness range, a gradient), and the indices of those that do not: areas
    drawn, circled or cut out on the source photo."""
    from lumora.masks.render import named_in
    from lumora.masks.spec import BrushMask, RadialGradientMask

    own, there = src._own_masks(), target.masks()
    take, left = [], []
    for i, x in enumerate(src.current().local):
        placed = not isinstance(x.mask, str) and any(
            isinstance(c.shape, (BrushMask, RadialGradientMask)) for c in x.mask.components)
        names = named_in(x.mask)
        if placed or names & own.keys() or names - there.keys():
            left.append(i)
        else:
            take.append(x)
    return take, left


def _sections(only: list[str] | None, exclude: list[str] | None) -> list[str]:
    for s in (only or []) + (exclude or []):
        if s not in SECTIONS:
            raise ValueError(f"unknown section '{s}'; sections: {', '.join(SECTIONS)}")
    chosen = list(only) if only else list(DEFAULT_SECTIONS)
    return [s for s in chosen if s not in (exclude or [])]


MATCH_SIDE = 384
MATCH_STEPS = 4


def skin_ab(session: EditSession, params: EditParams) -> tuple[float, float] | None:
    """Median CIELAB (a, b) of the skin of `session`'s photo rendered with `params`."""
    import cv2

    from lumora.core.color import rgb_to_lab, srgb_to_work
    from lumora.core.image import srgb_to_linear

    masks = session.masks()
    if "skin" not in masks or not session.faces():
        return None
    disp = session._display(params, MATCH_SIDE)
    lin = srgb_to_work(srgb_to_linear(np.clip(disp, 0, 1)))
    h, w = lin.shape[:2]
    m = cv2.resize(np.asarray(masks["skin"], np.float32), (w, h),
                   interpolation=cv2.INTER_AREA) > 0.5
    if m.sum() < 30:
        return None
    lab = rgb_to_lab(lin[m][None])[0]
    return float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))


def match_skin_colour(session: EditSession, params: EditParams,
                      ref: tuple[float, float]) -> tuple[EditParams, dict[str, Any]]:
    """Adjust color.temperature_shift / tint_shift so the skin's (a, b) meets `ref`."""
    from lumora.ai.plan import is_locked

    locks = session.state.locks
    names = [k for k in ("temperature_shift", "tint_shift")
             if not is_locked(f"color.{k}", locks)]
    cur = skin_ab(session, params)
    if cur is None:
        return params, {"matched": False, "note": "no face/skin found on this photo"}
    if not names:
        return params, {"matched": False, "note": "white balance shifts are locked"}
    start = float(np.hypot(cur[0] - ref[0], cur[1] - ref[1]))

    def with_x(p: EditParams, x: np.ndarray) -> EditParams:
        c = p.color.model_dump()
        for k, v in zip(names, x, strict=True):
            c[k] = float(np.clip(v, -1, 1))
        return p.model_copy(update={"color": type(p.color)(**c)})

    x = np.array([getattr(params.color, k) for k in names], np.float64)
    best, best_d = params, start
    for _ in range(MATCH_STEPS):
        p0 = with_x(params, x)
        f0 = np.subtract(skin_ab(session, p0), ref)
        d0 = float(np.hypot(*f0))
        if d0 < best_d:
            best, best_d = p0, d0
        if d0 < 0.5:
            break
        jac = []
        for i in range(len(names)):
            dx = np.zeros_like(x)
            dx[i] = 0.05
            jac.append((np.subtract(skin_ab(session, with_x(params, x + dx)), ref) - f0)
                       / 0.05)
        jac = np.array(jac).T  # 2 x n
        step, *_ = np.linalg.lstsq(jac, -f0, rcond=None)
        x = np.clip(x + step, -1, 1)
    p_last = with_x(params, x)
    d_last = float(np.hypot(*np.subtract(skin_ab(session, p_last), ref)))
    if d_last < best_d:
        best, best_d = p_last, d_last
    return best, {"matched": True, "skin_delta_ab": [round(start, 2), round(best_d, 2)],
                  "fields": {f"color.{k}": round(getattr(best.color, k), 3) for k in names}}


def sync(source: Path | str, targets: list[Path | str], only: list[str] | None = None,
         exclude: list[str] | None = None, match_skin: bool = False, *, scene: bool = False,
         match_look: bool = False
         ) -> list[dict[str, Any]]:
    """Copy the chosen sections of SOURCE's HEAD onto each target as a `sync` state;
    with `match_skin`, then match each target's skin colour to the source's, with
    `match_look` its brightness and white balance (photos of the same picture). `scene`: the
    local adjustments that find their place by themselves go along."""
    sections = _sections(only, exclude)
    src = EditSession.open(source)
    if src.state.head is None:
        raise ValueError(f"{Path(source).name} has no edits to sync")
    src_params = src.current().model_dump(mode="json")
    ref = skin_ab(src, src.current()) if match_skin else None
    if match_look:
        from lumora.ai.scenes import match_scene, signature

        look = signature(src, src.current())
    out = []
    for target in targets:
        if Path(target).resolve() == Path(source).resolve():
            continue
        t = EditSession.open(target)
        with t.transaction():
            t._ensure_root()
            before = t.current()
            d = before.model_dump(mode="json")
            for s in sections:
                if s != "heal":
                    d[s] = src_params[s]
            healed: dict[str, Any] = {}
            if "heal" in sections:
                spots, healed = sync_heal(src, t, scene="heal" in (only or []))
                d["heal"] = [s.model_dump(mode="json") for s in spots]
            left: list[int] = []
            if scene and "local" not in sections:
                take, left = carried_locals(src, t)
                if take:
                    d["local"] = [x.model_dump(mode="json") for x in take]
            params = EditParams.model_validate(d)
            kept = [p for p in changed_paths(before, params) if is_locked(p, t.state.locks)]
            if kept:  # restore locked fields from the target
                tmp = params.model_dump(mode="json")
                cur = before.model_dump(mode="json")
                for path in kept:
                    a, b = tmp, cur
                    *parents, leaf = path.split(".")
                    for k in parents:
                        a, b = a[k], b[k]
                    a[leaf] = b[leaf]
                params = EditParams.model_validate(tmp)
            if match_look:
                params = match_scene(t, params, look)
            skin_info = None
            if match_skin:
                if ref is None:
                    skin_info = {"matched": False, "note": "no face/skin found on the source"}
                else:
                    params, skin_info = match_skin_colour(t, params, ref)
            node = t.add_node("sync", params, by="user",
                              label=f"synced {', '.join(sections)} from {Path(source).name}",
                              extra={"from": str(source), "node": src.state.head,
                                     "sections": sections, "kept_locked": kept})
            node.changed = changed_paths(before, params)
        item = {"image": str(target), "node": node.id, "changed": node.changed[:20],
                "kept_locked": kept}
        if left:
            item["local_left_out"] = left
        if healed:
            if "heal" in kept:
                healed = {"added": 0, "notes": ["heal is locked on this photo"]}
            item["heal"] = healed
        if skin_info is not None:
            item["skin"] = skin_info
        out.append(item)
    return out


def _unique(dst: Path, used: set[Path]) -> Path:
    cand, i = dst, 2
    while cand in used:
        cand = dst.with_name(f"{dst.stem}-{i}{dst.suffix}")
        i += 1
    used.add(cand)
    return cand


def export(images: list[Path | str], out_dir: Path | str, fmt: str = "jpg",
           max_side: int | None = None, quality: int = 95,
           strip_gps: bool | None = None, *, opts: ExportOptions | None = None,
           recipes: list[str] | None = None, device: str | None = None
           ) -> list[dict[str, Any]]:
    """Render each image's HEAD to OUT_DIR/<stem>.<fmt>, or with `recipes` to one
    <stem>_<recipe>.<format> per recipe. `opts` replaces max_side, quality and strip_gps; an
    explicit strip_gps wins over the recipe's. A failing file is reported in its entry
    ({"image", "error"}) and the rest still export."""
    from lumora.accel.render_context import RenderContext

    ctx = RenderContext(device)
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("jpg", "jpeg", "png", "tif", "tiff"):
        raise ValueError(f"unknown format '{fmt}' (jpg, png or tif)")
    opts = opts or ExportOptions(max_side=max_side, quality=quality, strip_gps=strip_gps)
    if recipes is not None and not recipes:
        raise ValueError("recipes is empty")
    out_dir = Path(out_dir)
    used: set[Path] = set()
    res = []
    for image in images:
        image = Path(image)
        jobs: list[tuple[str | None, str, ExportOptions]] = [(None, fmt, opts)]
        config = None
        if image.exists():
            config = load_export_config(image.parent)
            if recipes:
                jobs = [(n, *_recipe(n, config, opts)) for n in dict.fromkeys(recipes)]
        for name, ext, o in jobs:
            stem = image.stem + (f"_{name}" if name else "")
            dst = _unique(out_dir / f"{stem}.{ext}", used)
            entry: dict[str, Any] = {"image": str(image), **({"recipe": name} if name else {})}
            try:
                if not image.exists():
                    raise FileNotFoundError(2, "file not found", str(image))
                entry.update(EditSession.open(image).export(dst, None, o, config=config,
                                                            device=ctx))
            except Exception as e:  # noqa: BLE001 - one bad file must not stop a batch
                msg = (f"file not found: {image}" if isinstance(e, FileNotFoundError)
                       else str(e))
                entry["error"] = " ".join(msg.split())
            res.append(entry)
    return res


def _recipe(name: str, config: ExportConfig, opts: ExportOptions) -> tuple[str, ExportOptions]:
    if name not in config.recipes:
        raise ValueError(f"no export recipe '{name}'; there are: "
                         + ", ".join(sorted(config.recipes)))
    r = config.recipes[name]
    if opts.strip_gps is not None:
        r = r.model_copy(update={"strip_gps": opts.strip_gps})
    return r.format, r
