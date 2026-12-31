"""Finding and reading versions of films: those that come with Lumora and the person's own.

A version is one file, `<film>/<version>.json`; its id is `<film>/<version>`, for a film nobody
could name `unnamed/<version>`. A film id alone means that film's default version. The person's
own versions live next to the user config (or in LUMORA_FILMS) and never leave the computer.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from lumora.filmdata.schema import FilmVersion, stocks

SHIPPED = Path(__file__).with_name("versions")
UNNAMED = "unnamed"
_ID = re.compile(r"[a-z0-9-]+/[a-z0-9-]+")


def own_folder() -> Path:
    from lumora.ai.config import user_config_path

    env = os.environ.get("LUMORA_FILMS")
    return Path(env) if env else user_config_path().parent / "films"


def _paths() -> dict[str, Path]:
    """Id -> file. A shipped version wins over an own one with the same id."""
    out: dict[str, Path] = {}
    for root in (own_folder(), SHIPPED):
        for p in sorted(root.glob("*/*.json")):
            key = f"{p.parent.name}/{p.stem}"
            if _ID.fullmatch(key):
                out[key] = p
    return out


@lru_cache(maxsize=256)
def _read(path: str, stamp: int) -> FilmVersion:
    return FilmVersion.model_validate_json(Path(path).read_text(encoding="utf-8"))


def read(path: Path) -> FilmVersion:
    return _read(str(path), path.stat().st_mtime_ns)


def _readable() -> dict[str, tuple[Path, FilmVersion]]:
    out = {}
    for key, p in _paths().items():
        try:
            out[key] = (p, read(p))
        except ValueError:  # an own file from another Lumora, or damaged: check says why
            continue
    return out


def _defaults() -> dict[str, str]:
    """Film -> version chosen by hand (`defaults.json`); the person's own choice wins."""
    out: dict[str, str] = {}
    for root in (SHIPPED, own_folder()):
        path = root / "defaults.json"
        if path.is_file():
            out.update(json.loads(path.read_text(encoding="utf-8")))
    return out


def _best(v: FilmVersion) -> float:
    return sum(c.value for c in v.confidence.values())


def versions(film: str | None = None) -> list[dict[str, Any]]:
    """What there is to choose from, each film's default first. `film`: an id or part of a
    name; replaced versions are left out."""
    have = _readable()
    replaced = {v.replaces for _, v in have.values() if v.replaces}
    films: dict[str, list[str]] = {}
    known = stocks()
    for key, (_, v) in have.items():
        folder = key.split("/")[0]
        name = known.get(v.film.stock or "", {}).get("name", "")
        words = re.findall(r"[a-z0-9]+", (film or "").lower())
        text = f"{folder} {name} {known.get(folder, {}).get('maker', '')}".lower()
        if key not in replaced and all(w in text for w in words):
            films.setdefault(folder, []).append(key)
    out = []
    for folder, keys in sorted(films.items()):
        first = _defaults().get(folder)
        keys.sort(key=lambda k: (k != first, -_best(have[k][1]), k))
        for i, key in enumerate(keys):
            path, v = have[key]
            out.append({
                "id": key, "default": i == 0 and folder != UNNAMED,
                "film": known.get(v.film.stock or "", {}).get("name") or v.film.stock,
                "own": SHIPPED not in path.parents, **v.about.model_dump(),
                "has": sorted(v.confidence),
                "confidence": {k: c.model_dump() for k, c in v.confidence.items()}})
    return out


def resolve(name: str) -> str:
    """The full id behind a film id or version id."""
    if "/" in name:
        if name in _paths():
            return name
    elif found := [v["id"] for v in versions() if v["id"].split("/")[0] == name and v["default"]]:
        return found[0]
    raise ValueError(f"no film version {name!r} in the library; see list_film_grains")


def grain(name: str) -> dict[str, Any]:
    """Grain of a version, as `lumora.single.film` draws it."""
    path = _paths()[resolve(name)]
    return _grain(str(path), path.stat().st_mtime_ns)


@lru_cache(maxsize=256)
def _grain(path: str, stamp: int) -> dict[str, Any]:
    from lumora.filmdata.fit import grain_numbers

    v = _read(path, stamp)
    if v.measurements.grain is None:
        raise ValueError("this film version has no grain; take it from another version")
    return grain_numbers(v.measurements.grain, v.scan.route, v.scan.um_per_px)
