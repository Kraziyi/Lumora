"""Curated real-RAW sample set: manifest model, fingerprints and local file lookup.

The manifest (manifest.json, committed) lists samples by file name, size and a content
fingerprint, never by folder path, and the photos themselves never enter the repo. Each
contributor points the benchmark at their own photo library:

    export LUMORA_SAMPLES_DIR=~/Pictures        # or pass --samples-dir
    python -m benchmarks.quality.run

Files are found by searching that directory for the manifest's file name and checking the
fingerprint, so the library can be organised in any way. Originals are only ever opened
for reading.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MANIFEST = Path(__file__).with_name("manifest.json")
ENV_VAR = "LUMORA_SAMPLES_DIR"
FINGERPRINT_BYTES = 4 * 2**20
RAW_EXTS = {".3fr", ".fff", ".cr2", ".cr3", ".arw", ".nef", ".raf", ".dng", ".orf", ".rw2"}


class Sample(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    file: str = Field(description="File name only, no folders")
    size_bytes: int = Field(gt=0)
    fingerprint: str = Field(description="sha256 of the first 4 MiB, hex")
    make: Literal["Hasselblad", "Canon", "Sony", "Nikon", "Fujifilm", "Other"]
    model: str
    scene: str = Field(description="landscape, astro, cityscape, sunset, moon, ...")
    lighting: str = Field(description="daylight, golden-hour, blue-hour, night, ...")
    challenges: list[str] = Field(default_factory=list,
                                  description="what makes this sample hard")
    reference: list[Literal["lightroom-jpg", "lightroom-xmp", "lightroom-ai-denoise"]] = \
        Field(default_factory=list, description="owner's edits stored next to the RAW")
    notes: str = ""

    @field_validator("file")
    @classmethod
    def _bare_name(cls, v: str) -> str:
        if "/" in v or "\\" in v or Path(v).suffix.lower() not in RAW_EXTS:
            raise ValueError(f"file must be a bare RAW file name, got {v!r}")
        return v


class Manifest(BaseModel):
    version: Literal[1] = 1
    samples: list[Sample]

    @field_validator("samples")
    @classmethod
    def _unique(cls, v: list[Sample]) -> list[Sample]:
        ids = [s.id for s in v]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate sample ids")
        return v


def load_manifest(path: Path = MANIFEST) -> Manifest:
    return Manifest.model_validate_json(path.read_text(encoding="utf-8"))


def fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
    return h.hexdigest()


def samples_dir(explicit: Path | None = None) -> Path:
    d = explicit or (Path(os.environ[ENV_VAR]) if os.environ.get(ENV_VAR) else None)
    if d is None:
        raise SystemExit(f"set {ENV_VAR} or pass --samples-dir to your photo library")
    d = d.expanduser()
    if not d.is_dir():
        raise SystemExit(f"samples dir does not exist: {d}")
    return d


def locate(samples: Iterable[Sample], root: Path) -> dict[str, Path]:
    """Map sample id -> local path. Matches name, then size, then fingerprint."""
    wanted: dict[str, list[Sample]] = {}
    for s in samples:
        wanted.setdefault(s.file.lower(), []).append(s)
    found: dict[str, Path] = {}
    for p in root.rglob("*"):
        cands = wanted.get(p.name.lower())
        if not cands or not p.is_file():
            continue
        size = p.stat().st_size
        for s in cands:
            if s.id not in found and s.size_bytes == size and fingerprint(p) == s.fingerprint:
                found[s.id] = p
    return found


def reference_jpg(raw: Path) -> Path | None:
    """The owner's exported JPEG next to the RAW: same stem, or stem plus a suffix."""
    cands = sorted(q for q in raw.parent.iterdir()
                   if q.suffix.lower() in (".jpg", ".jpeg") and q.stem.startswith(raw.stem))
    exact = [q for q in cands if q.stem == raw.stem]
    return (exact or cands or [None])[0]


def dump(manifest: Manifest, path: Path = MANIFEST) -> None:
    text = json.dumps(manifest.model_dump(mode="json"), indent=1, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")
