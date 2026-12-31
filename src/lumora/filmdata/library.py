"""Finding and reading versions of films: those that come with Lumora and the person's own.

A version is one file, `<film>/<version>.json`; its id is `<film>/<version>`, for a film nobody
could name `unnamed/<version>`. The file is called after its `name` (scene, light, scanner). A
film id alone means that film's default version. The person's own versions live next to the
user config (or in LUMORA_FILMS) and never leave the computer.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from lumora.filmdata.names import MAKERS_ZH, find_film, says
from lumora.filmdata.schema import FilmVersion, known_films

SHIPPED = Path(__file__).with_name("versions")
UNNAMED = "unnamed"
_ID = re.compile(r"[a-z0-9-]+/[a-z0-9-]+")


def place(v: FilmVersion) -> str:
    """Where a version belongs: `<film>/<scene>-<light>[-<scanner>].json`."""
    return f"{v.film.id or UNNAMED}/{v.name.text}.json"


def fits(path: Path, v: FilmVersion) -> bool:
    """Whether a file has the name its content gives it, with or without a number."""
    want = re.escape(place(v).removesuffix(".json"))
    return bool(re.fullmatch(want + r"(-[2-9]|-[1-9]\d+)?", f"{path.parent.name}/{path.stem}"))


def names_in_use(most: int = 40) -> list[str]:
    """Names in the library without numbers, for an AI that looks for the usual word."""
    return sorted({v.name.text for _, v in _readable().values()})[:most]


def free_place(v: FilmVersion) -> str:
    """`place` with the first number that is not taken. A name once given stays."""
    base, taken = place(v).removesuffix(".json"), _paths()
    n = 1
    while (key := base if n == 1 else f"{base}-{n}") in taken:
        n += 1
    return f"{key}.json"


def same_scans(v: FilmVersion, but: Path | None = None) -> list[str]:
    """Versions measured from any of the same scans, except the ones `v` corrects."""
    return [k for k, (p, other) in _readable().items()
            if set(v.sources) & set(other.sources) and k != v.replaces
            and (but is None or p.resolve() != but.resolve())]


def own_folder() -> Path:
    from lumora.core.config import user_config_path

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
    """The catalogue: one short entry per version, made from the files, never kept beside them.
    `details` opens one. Each film's default comes first. `film`: an id, a name
    in use or part of one; replaced versions are left out."""
    have = _readable()
    replaced = {v.replaces for _, v in have.values() if v.replaces}
    films: dict[str, list[str]] = {}
    known, exact = known_films(), find_film(film or "")
    for key in have:
        folder = key.split("/")[0]
        s = known.get(folder, {})
        text = " ".join([folder, s.get("name", ""), s.get("maker", ""),
                         MAKERS_ZH.get(s.get("maker", ""), ""), *s.get("aliases", ())])
        if key not in replaced and (folder in exact or says(film or "", text)):
            films.setdefault(folder, []).append(key)
    out = []
    for folder, keys in sorted(films.items()):
        first = _defaults().get(folder)
        keys.sort(key=lambda k: (k != first, -_best(have[k][1]), k))
        for i, key in enumerate(keys):
            path, v = have[key]
            out.append({
                "id": key, "default": i == 0 and folder != UNNAMED,
                "film": known.get(v.film.id or "", {}).get("name") or v.film.id,
                "own": SHIPPED not in path.parents, **v.about.model_dump(),
                "confidence": {k: c.value for k, c in v.confidence.items()}})
    return out


def details(name: str) -> dict[str, Any]:
    """All a file says except the readings themselves and the sums of the scans."""
    v = read(_paths()[resolve(name)])
    return {"id": resolve(name), **v.model_dump(exclude={"measurements", "sources"}),
            "scans": len(v.sources)}


def resolve(name: str) -> str:
    """The full id behind a version id, a film id or a clear name of a film."""
    if "/" in name:
        if name in _paths():
            return name
    else:
        film = find_film(name) or [name]
        found = [v["id"] for v in versions() if v["default"] and v["id"].split("/")[0] in film]
        if len(found) == 1:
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
