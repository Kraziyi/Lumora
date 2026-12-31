"""Data that people and AIs may add to: film looks, colour looks, portrait looks.

One entry is one TOML file named after its id. Built-in entries lie in `lumora/library/<kind>/`,
a person's own in `library/<kind>/` beside the user's config file (`Library.user_dir`); an own
entry with the id of a built-in one takes its place. Every kind has the same header (`Entry`)
and adds its own fields; values are checked when a file is read. A broken own file is left
out and named in `problems`, a broken built-in file is an error.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lumora.core.config import user_config_path
from lumora.core.names import closest_name

BUILTIN = Path(__file__).parents[1] / "library"
ID = r"^[a-z0-9]+([-_][a-z0-9]+)*$"


class Entry(BaseModel):
    """What every library entry says about itself."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=ID, max_length=40)
    about: str = Field(min_length=1, description="One line: how it looks and what it is for")
    title: str = ""
    zh: str = ""
    aliases: tuple[str, ...] = ()
    source: str = Field("", description="Where the numbers come from")
    licence: str = ""
    confidence: Literal["", "low", "medium", "high"] = ""
    replaces: tuple[str, ...] = Field((), description="Former ids: they find this entry")


E = TypeVar("E", bound=Entry)


class Library(Mapping[str, E], Generic[E]):
    """The entries of one kind by id, in the order of their ids. Files a person adds or
    changes while Lumora runs are seen at the next access."""

    def __init__(self, kind: str, model: type[E], what: str):
        self.kind, self.model, self.what = kind, model, what
        self._builtin: dict[str, E] | None = None
        self._stamp: object = None
        self._all: dict[str, E] = {}
        self.problems: list[str] = []

    def user_dir(self) -> Path:
        return user_config_path().parent / "library" / self.kind

    def _parse(self, path: Path) -> E:
        try:
            entry = self.model.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
        except ValidationError as e:
            why = "; ".join(f"{'.'.join(map(str, x['loc'])) or self.kind}: {x['msg']}"
                            for x in e.errors())
            raise ValueError(f"{path}: {why}") from e
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
            raise ValueError(f"{path}: {e}") from e
        if entry.id != path.stem:
            raise ValueError(f"{path}: the file is named {path.stem!r}, its id is {entry.id!r}")
        return entry

    def _load(self) -> dict[str, E]:
        if self._builtin is None:
            self._builtin = {p.stem: self._parse(p)
                             for p in sorted((BUILTIN / self.kind).glob("*.toml"))}
        d = self.user_dir()
        files = sorted(d.glob("*.toml")) if d.is_dir() else []
        stamp = [(str(p), (s := p.stat()).st_mtime_ns, s.st_size) for p in files]
        if stamp != self._stamp:
            own, problems = {}, []
            for p in files:
                try:
                    own[p.stem] = self._parse(p)
                except (ValueError, OSError) as e:
                    problems.append(str(e))
            self._all = dict(sorted({**self._builtin, **own}.items()))
            self.problems, self._stamp = problems, stamp
        return self._all

    def __getitem__(self, name: str) -> E:
        entries = self._load()
        if name in entries:
            return entries[name]
        for e in entries.values():
            if name in e.replaces:
                return e
        raise KeyError(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._load())

    def __len__(self) -> int:
        return len(self._load())

    def find(self, name: str) -> E:
        """Like `[]`, with an error that says what there is."""
        try:
            return self[name]
        except KeyError:
            near = closest_name(name, self)
            raise ValueError(
                f"unknown {self.what} {name!r}" + (f"; did you mean {near!r}?" if near else "")
                + f"; available: {', '.join(self)}"
                + ("; not loaded: " + "; ".join(self.problems) if self.problems else "")
            ) from None
