"""The culling catalog: what is in a folder, how it groups, and who decided what (#50).

`<state dir>/cull/catalog.json` holds, per photo, its capture data, measurements
(lumora.cull.measure) and a small thumbnail; the groups (lumora.ingest.grouping); and the
decisions with who made them and why. Scanning again only reads new or changed files.
Decisions a person made are locked: neither rules nor a model change them until unlocked.
Every change is journalled, so it can be undone. Originals are never touched.
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.image import linear_to_srgb
from lumora.core.state import state_dir
from lumora.ingest.grouping import (
    KINDS,
    MERGE_KINDS,
    ShotGroup,
    ShotInfo,
    grey_thumb,
    group_photos,
    sharp_energy,
)

VERSION = 1
THUMB_SIDE = 512
SKIP_SUFFIXES = {".xmp", ".json", ".txt", ".mp4", ".mov", ".avi", ".pdf", ".md", ".csv", ".db",
                 ".toml", ".zip", ".psd", ".ini", ".lrcat"}
Detector = Callable[[np.ndarray], list]


def _pack(a: np.ndarray, hi: float) -> dict[str, Any]:
    q = np.clip(a / hi * 255 + 0.5, 0, 255).astype(np.uint8)
    return {"shape": list(a.shape), "max": round(float(hi), 6),
            "data": base64.b64encode(q.tobytes()).decode()}


def _unpack(d: dict[str, Any]) -> np.ndarray:
    q = np.frombuffer(base64.b64decode(d["data"]), np.uint8).reshape(d["shape"])
    return q.astype(np.float32) / 255.0 * d["max"]


def _faces(img: np.ndarray) -> list:
    from lumora.masks.portrait import detect_faces

    return detect_faces(img, "auto")[0]


def _bird(img: np.ndarray):
    """The main bird of a photo, when the object detector's weights are there."""
    from lumora.masks.bird import detect_birds

    birds, by = detect_birds(img)
    return birds[0] if birds and by == "model" else None


def _at_full_size(bird, full: np.ndarray):
    """The same bird for the full-size photo (its places are relative; the mask is not)."""
    from dataclasses import replace

    import cv2

    h, w = full.shape[:2]
    if bird.mask.shape == (h, w):
        return bird
    return replace(bird, mask=cv2.resize(bird.mask, (w, h), interpolation=cv2.INTER_LINEAR))


def _head_box(bird, img: np.ndarray) -> tuple[float, float, float, float]:
    """What the sheet shows of a bird: its head, or all of it when no eye was found."""
    if bird.head is None:
        return bird.box
    h, w = img.shape[:2]
    x, y, r = bird.head
    rx, ry = 1.3 * r * max(h, w) / w, 1.3 * r * max(h, w) / h
    return x - rx, y - ry, 2 * rx, 2 * ry


class Catalog:
    def __init__(self, folder: Path | str):
        self.folder = Path(folder).resolve()
        if not self.folder.is_dir():
            raise FileNotFoundError(2, "not a folder", str(folder))
        self.dir = state_dir(self.folder) / "cull"
        self.path = self.dir / "catalog.json"
        self.data: dict[str, Any] = {"version": VERSION, "photos": {}, "groups": [],
                                     "decisions": {}, "journal": [], "locked": []}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))

    # ---- storage -------------------------------------------------------------------------

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def photos(self) -> dict[str, Any]:
        return self.data["photos"]

    @property
    def groups(self) -> list[dict[str, Any]]:
        return self.data["groups"]

    @property
    def decisions(self) -> dict[str, Any]:
        return self.data["decisions"]

    def file(self, name: str) -> Path:
        return self.folder / name

    def thumb_path(self, name: str) -> Path:
        return self.dir / "thumbs" / f"{name}.jpg"

    def head_path(self, name: str) -> Path:
        return self.dir / "heads" / f"{name}.jpg"

    def group(self, gid: str) -> dict[str, Any]:
        for g in self.groups:
            if g["id"] == gid:
                return g
        raise KeyError(f"no group '{gid}'; groups are g1..g{len(self.groups)}")

    # ---- scan ----------------------------------------------------------------------------

    def candidates(self) -> list[Path]:
        return sorted(p for p in self.folder.iterdir() if p.is_file()
                      and not p.name.startswith(".") and p.suffix.lower() not in SKIP_SUFFIXES)

    def scan(self, detect: Detector | None = None, refresh: bool = False,
             gap_s: float = 3.0, on_skip: Callable[[str, Exception], None] | None = None
             ) -> dict[str, Any]:
        """Read new and changed photos, forget deleted ones, group everything again."""
        files = self.candidates()
        names = {p.name for p in files}
        for gone in set(self.photos) - names:
            del self.photos[gone]
            self.decisions.pop(gone, None)
        read, skipped = [], {}
        for p in files:
            st = p.stat()
            key = [st.st_size, int(st.st_mtime)]
            old = self.photos.get(p.name)
            if old and old["key"] == key and not refresh:
                continue
            try:
                self.photos[p.name] = {"key": key, **self._read(p, detect or _faces)}
                read.append(p.name)
            except Exception as e:  # noqa: BLE001 - one bad file must not stop the folder
                self.photos.pop(p.name, None)
                skipped[p.name] = " ".join(str(e).split())[:200]
                if on_skip:
                    on_skip(p.name, e)
        if read or not self.groups or {n for g in self.groups for n in g["photos"]} != set(
                self.photos):
            self._regroup(gap_s)
        self.save()
        return {"read": len(read), "photos": len(self.photos), "skipped": skipped}

    def _read(self, p: Path, detect: Detector) -> dict[str, Any]:
        from lumora.core.frames import downscale, thumbnail_jpeg
        from lumora.cull.bird import bird_metrics
        from lumora.cull.measure import MEASURE_SIDE, load_preview, measure

        fr = load_preview(p)
        full = fr.data
        img = downscale(full, MEASURE_SIDE)
        fr.data = img
        faces = detect(img)
        bird = None if faces else _bird(img)
        m = measure(fr, faces, bird=bird_metrics(full, _at_full_size(bird, full))
                    if bird else None)
        y = linear_to_srgb(np.clip(luminance(img), 0, None).astype(np.float32))
        energy = sharp_energy(y)
        tp = self.thumb_path(p.name)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_bytes(thumbnail_jpeg(img, THUMB_SIDE))
        self._head(p.name, img, [f.box for f in faces] or ([_head_box(bird, img)] if bird else []))
        ex = fr.exif
        when = ex.get("captured_at") or datetime.fromtimestamp(p.stat().st_mtime)
        return {"captured_at": when.isoformat(), "exif_time": "captured_at" in ex,
                "ev": fr.exposure_value(), "exposure_s": ex.get("exposure_time"),
                "iso": ex.get("iso"), "f_number": ex.get("f_number"),
                "camera": ex.get("camera"), "focal_length": ex.get("focal_length"),
                "size": list(img.shape[:2]), "metrics": m,
                "grey": _pack(grey_thumb(y), 1.0),
                "sharp": _pack(energy, max(float(energy.max()), 1e-6))}

    def _head(self, name: str, img: np.ndarray, boxes: list) -> None:
        """A close crop of the largest face or bird head, for the sheet the AI compares."""
        hp = self.head_path(name)
        if not boxes:
            hp.unlink(missing_ok=True)
            return
        from lumora.core.frames import thumbnail_jpeg

        h, w = img.shape[:2]
        x0 = min(b[0] for b in boxes[:6])
        y0 = min(b[1] for b in boxes[:6])
        x1 = max(b[0] + b[2] for b in boxes[:6])
        y1 = max(b[1] + b[3] for b in boxes[:6])
        mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
        c = img[int(max(0, y0 - my) * h):int(min(1, y1 + my) * h) + 1,
                int(max(0, x0 - mx) * w):int(min(1, x1 + mx) * w) + 1]
        if min(c.shape[:2]) >= 8:
            hp.parent.mkdir(parents=True, exist_ok=True)
            hp.write_bytes(thumbnail_jpeg(c, THUMB_SIDE))

    # ---- groups --------------------------------------------------------------------------

    def _shot(self, name: str) -> ShotInfo:
        p = self.photos[name]
        return ShotInfo(name, datetime.fromisoformat(p["captured_at"]), p["ev"], p["exposure_s"],
                        p["iso"], p["camera"], p["focal_length"],
                        len(p["metrics"].get("faces") or []))

    def _regroup(self, gap_s: float) -> None:
        fixed = {tuple(g["photos"]): g for g in self.groups if g.get("by") not in (None, "rule")}
        shots = [self._shot(n) for n in self.photos]
        thumb = {n: _unpack(p["grey"]) for n, p in self.photos.items()}
        sharp = {n: _unpack(p["sharp"]) for n, p in self.photos.items()}
        # without capture times, files copied together would look like one burst
        dated = [s for s in shots if self.photos[s.file]["exif_time"]]
        undated = sorted((s for s in shots if not self.photos[s.file]["exif_time"]),
                         key=lambda s: s.file)
        groups = group_photos(dated, thumb, sharp, gap_s)
        groups += [ShotGroup("single", [s], 1.0, "no capture time") for s in undated]
        self.data["groups"] = []
        for i, g in enumerate(groups, 1):
            names = [s.file for s in g.shots]
            old = fixed.get(tuple(names))
            self.groups.append({
                "id": f"g{i}", "kind": old["kind"] if old else g.kind, "photos": names,
                "confidence": 1.0 if old else round(g.confidence, 2),
                "why": old["why"] if old else g.why, "by": old["by"] if old else "rule",
                "merge": old.get("merge") if old else None})

    def set_kind(self, gid: str, kind: str, by: str, why: str = "") -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown group kind '{kind}'; use one of {', '.join(KINDS)}")
        self.group(gid).update(kind=kind, by=by, why=why, confidence=1.0)
        self.save()

    # ---- decisions -------------------------------------------------------------------------

    def is_locked(self, name: str) -> bool:
        return name in self.data["locked"]

    def decide(self, changes: dict[str, dict[str, Any]], by: str, person: bool = False
               ) -> list[str]:
        """Record decisions {photo: {keep, rating, label, reason}}. Photos a person decided
        are skipped unless `person`; returns the skipped names."""
        unknown = [n for n in changes if n not in self.photos]
        if unknown:
            raise KeyError(f"not in this folder's catalog: {', '.join(unknown[:5])}")
        skipped, before = [], {}
        for name, d in changes.items():
            if not person and self.is_locked(name):
                skipped.append(name)
                continue
            before[name] = {"decision": self.decisions.get(name), "locked": self.is_locked(name)}
            self.decisions[name] = {
                "keep": bool(d["keep"]), "rating": int(d["rating"]), "label": d.get("label"),
                "reason": str(d.get("reason") or "")[:300], "by": by,
                "time": datetime.now().isoformat(timespec="seconds")}
            if person and not self.is_locked(name):
                self.data["locked"].append(name)
        if before:
            self.data["journal"].append({"by": by, "before": before})
            self.data["journal"] = self.data["journal"][-200:]
        self.save()
        return skipped

    def undo(self) -> list[str]:
        """Take back the last recorded change (by anyone); returns the photos concerned."""
        if not self.data["journal"]:
            return []
        entry = self.data["journal"].pop()
        for name, old in entry["before"].items():
            if name not in self.photos:
                continue
            if old["decision"] is None:
                self.decisions.pop(name, None)
            else:
                self.decisions[name] = old["decision"]
            if not old["locked"] and self.is_locked(name):
                self.data["locked"].remove(name)
        self.save()
        return list(entry["before"])

    def unlock(self, names: Iterable[str]) -> None:
        self.data["locked"] = [n for n in self.data["locked"] if n not in set(names)]
        self.save()

    # ---- results ---------------------------------------------------------------------------

    def kept(self) -> list[str]:
        return [n for g in self.groups for n in g["photos"]
                if self.decisions.get(n, {}).get("keep")]

    def summary(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for g in self.groups:
            kinds[g["kind"]] = kinds.get(g["kind"], 0) + 1
        return {"folder": str(self.folder), "photos": len(self.photos), "groups": kinds,
                "decided": len(self.decisions), "kept": len(self.kept()),
                "locked": len(self.data["locked"]),
                "unsure_groups": [g["id"] for g in self.groups if g["confidence"] < 0.6]}

    def write_xmp(self, overwrite: bool = False) -> dict[str, Any]:
        """Merge the decisions into the photos' XMP sidecars (lumora.cull.xmp)."""
        from lumora.cull.xmp import update_sidecar

        written, kept, errors = [], [], {}
        kind = {n: g for g in self.groups for n in g["photos"]}
        for name, d in self.decisions.items():
            g = kind.get(name)
            words = [f"lumora:{g['kind'].replace('_', '-')}-{g['id']}"] \
                if g and g["kind"] in MERGE_KINDS and d["keep"] else None
            try:
                _, old = update_sidecar(self.file(name), d["rating"], d.get("label"), words,
                                        overwrite_rating=overwrite)
            except (ValueError, OSError) as e:
                errors[name] = " ".join(str(e).split())
                continue
            (kept if old is not None else written).append(name)
        return {"written": len(written), "kept_existing_rating": kept, "errors": errors}

    def tasks(self) -> list[dict[str, Any]]:
        """The kept photos as processing jobs: which prepare_* tool to call with which files."""
        tool = {"bracket": "prepare_hdr", "focus_stack": "prepare_focus",
                "panorama": "prepare_panorama", "astro_stack": "prepare_astro_stack",
                "timelapse": "prepare_timelapse"}
        out = []
        for g in self.groups:
            keep = [n for n in g["photos"] if self.decisions.get(n, {}).get("keep")]
            if not keep:
                continue
            merge = g.get("merge")
            if g["kind"] in MERGE_KINDS and len(keep) >= 2 and (merge is None or merge["do"]):
                job: dict[str, Any] = {"group": g["id"], "kind": g["kind"],
                                       "tool": tool[g["kind"]],
                                       "args": {"files": [str(self.file(n)) for n in keep]},
                                       "dropped": [n for n in g["photos"] if n not in keep]}
                if merge and merge.get("reference") in keep:
                    job["reference"] = keep.index(merge["reference"])
                out.append(job)
            else:
                out += [{"group": g["id"], "kind": g["kind"], "tool": "prepare_edit",
                         "args": {"input_path": str(self.file(n))},
                         "rating": self.decisions[n]["rating"]} for n in keep]
        return out


def read_thumb(path: Path) -> np.ndarray | None:
    """A stored thumbnail as uint8 RGB."""
    if not path.exists():
        return None
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else bgr[..., ::-1]
