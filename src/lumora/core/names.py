"""Unknown names: say what was meant. One helper for tools, tasks, parameters, states and
guide ids, so that every error of this kind reads the same and says what to do next."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable
from typing import Any, ClassVar

from pydantic import BaseModel, model_validator


class UnknownName(KeyError):
    """A KeyError whose text is the plain message (KeyError quotes and escapes it)."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


def _words(name: str) -> tuple[str, ...]:
    return tuple(sorted(w for w in re.split(r"[^a-z0-9]+", name.lower()) if w))


def _leaf(name: str) -> str:
    return re.split(r"[./]", name)[-1]


def _only(found: list[str]) -> str | None:
    return found[0] if len(found) == 1 else None


def closest_name(name: str, names: Iterable[str]) -> str | None:
    """The one of `names` most likely meant: the same words in another order, then the same
    last part ("exposure_ev" for "tone.exposure_ev"), then a similar spelling. None when
    nothing is close or the last part fits several."""
    names = list(names)
    same = _only([n for n in names if _words(n) == _words(name)])
    if same:
        return same
    leaf = _leaf(name)
    ends = [n for n in names if _leaf(n) == leaf]
    if ends:
        return _only(ends)
    near = difflib.get_close_matches(name, names, n=1, cutoff=0.75 if "." in name else 0.6)
    if near:
        return near[0]
    leaves = difflib.get_close_matches(leaf, sorted({_leaf(n) for n in names}), n=1, cutoff=0.75)
    return _only([n for n in names if leaves and _leaf(n) == leaves[0]])


def did_you_mean(name: str, names: Iterable[str]) -> str:
    """" (did you mean 'x'?)", or nothing."""
    near = closest_name(name, names)
    return f" (did you mean '{near}'?)" if near else ""


def unknown(kind: str, name: str, names: Iterable[str], where: str = "") -> UnknownName:
    """The error for a name that does not exist. `where` names the tool that lists them."""
    return UnknownName(f"unknown {kind} '{name}'{did_you_mean(name, names)}"
                       + (f"; {where}" if where else ""))


def leaf_paths(data: object, prefix: str = "") -> list[str]:
    """Dotted paths of every value in nested dicts ("tone.exposure_ev")."""
    if not isinstance(data, dict) or not data:
        return [prefix[:-1]] if prefix else []
    return [p for k, v in data.items() for p in leaf_paths(v, f"{prefix}{k}.")]


class Renamed(BaseModel):
    """A model some of whose fields had another name. OLD_NAMES maps the former name to
    today's; saved edits, plans and calls that use it keep working."""

    OLD_NAMES: ClassVar[dict[str, str]] = {}

    @model_validator(mode="before")
    @classmethod
    def _former_names(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not any(k in data for k in cls.OLD_NAMES):
            return data
        return {current_name(cls, k, data): v for k, v in data.items()}


def current_name(model: type[BaseModel], key: str, given: Iterable[str] = ()) -> str:
    """Today's name of `key` in `model`; unchanged when `given` has that name too."""
    new = getattr(model, "OLD_NAMES", {}).get(key, key)
    return key if new in given else new
