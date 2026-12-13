"""Work on many photos at once: sync one photo's look to others, export many.

Sync is the photographer's choice (like Lightroom's Sync Settings), not a judgement, so no
AI task is involved: the chosen sections of the source's HEAD replace the same sections of
each target's HEAD, as a new `sync` state. Fields the photographer locked on a target are
kept. Framing (`geometry`), lens corrections and local masks are per photo and are left out
unless named in `only`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lumora.ai.plan import changed_paths, is_locked
from lumora.ai.session import EditSession
from lumora.core.params import EditParams

SECTIONS = [k for k in EditParams.model_fields if k != "version"]
PER_PHOTO = ("geometry", "lens", "local")
DEFAULT_SECTIONS = [s for s in SECTIONS if s not in PER_PHOTO]


def _sections(only: list[str] | None, exclude: list[str] | None) -> list[str]:
    for s in (only or []) + (exclude or []):
        if s not in SECTIONS:
            raise ValueError(f"unknown section '{s}'; sections: {', '.join(SECTIONS)}")
    chosen = list(only) if only else list(DEFAULT_SECTIONS)
    return [s for s in chosen if s not in (exclude or [])]


def sync(source: Path | str, targets: list[Path | str], only: list[str] | None = None,
         exclude: list[str] | None = None) -> list[dict[str, Any]]:
    """Copy the chosen sections of SOURCE's HEAD onto each target as a `sync` state."""
    sections = _sections(only, exclude)
    src = EditSession.open(source)
    if src.state.head is None:
        raise ValueError(f"{Path(source).name} has no edits to sync")
    src_params = src.current().model_dump(mode="json")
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
                d[s] = src_params[s]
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
            node = t.add_node("sync", params, by="user",
                              label=f"synced {', '.join(sections)} from {Path(source).name}",
                              extra={"from": str(source), "node": src.state.head,
                                     "sections": sections, "kept_locked": kept})
            node.changed = changed_paths(before, params)
        out.append({"image": str(target), "node": node.id, "changed": node.changed[:20],
                    "kept_locked": kept})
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
           strip_gps: bool = False) -> list[dict[str, Any]]:
    """Render each image's HEAD to OUT_DIR/<stem>.<fmt>; a failing file is reported in its
    entry ({"image", "error"}) and the rest still export."""
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("jpg", "jpeg", "png", "tif", "tiff"):
        raise ValueError(f"unknown format '{fmt}' (jpg, png or tif)")
    out_dir = Path(out_dir)
    used: set[Path] = set()
    res = []
    for image in images:
        image = Path(image)
        dst = _unique(out_dir / f"{image.stem}.{fmt}", used)
        try:
            if not image.exists():
                raise FileNotFoundError(2, "file not found", str(image))
            path = EditSession.open(image).render(dst, max_side=max_side, quality=quality,
                                                  strip_gps=strip_gps)
            res.append({"image": str(image), "output": str(path)})
        except Exception as e:  # noqa: BLE001 - one bad file must not stop a batch
            msg = f"file not found: {image}" if isinstance(e, FileNotFoundError) else str(e)
            res.append({"image": str(image), "error": " ".join(msg.split())})
    return res
