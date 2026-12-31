"""Names of the folders in the film library: one per film, whatever people call it.

"RVP 50", "Velvia 50" and "富士RVP50" are the same film.

Names are compared whole, never by likeness: RVP 100F is not RVP 100. A name that fits several
films stays open, and the person is asked.
"""

from __future__ import annotations

import re
from difflib import get_close_matches

from lumora.filmdata.schema import known_films

# Makers and brand words say nothing that the rest of the name does not
_MAKERS = ("kodak", "fujifilm", "fujichrome", "fujicolor", "fuji", "ilford", "cinestill",
           "柯达", "富士胶片", "富士", "伊尔福", "professional", "专业")
MAKERS_ZH = {"Kodak": "柯达", "Fujifilm": "富士", "Ilford": "伊尔福"}


def _plain(name: str) -> str:
    text = re.sub(r"[\W_]+", "", name.lower().replace("+", "plus"))
    for word in _MAKERS:
        text = text.replace(word, "")
    return text


def _names() -> dict[str, list[str]]:
    """Plain name -> the films it may mean."""
    out: dict[str, list[str]] = {}
    for key, s in known_films().items():
        for name in {_plain(n) for n in (key, s["name"], *s["aliases"])} - {""}:
            out.setdefault(name, []).append(key)
    return out


def find_film(name: str) -> list[str]:
    """Ids of the films a name may mean: one = clear, several = ask, none = not in the list."""
    if name in known_films():
        return [name]
    return _names().get(_plain(name), [])


def similar(name: str) -> list[str]:
    names = _names()
    close = get_close_matches(_plain(name), names, n=3, cutoff=0.75)
    return list(dict.fromkeys(k for n in close for k in names[n]))


def film_id(name: str) -> str:
    """The id a version is filed under. A film that is not in the list yet may bring its own
    id, `<maker>-<name>`."""
    found = find_film(name)
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError(f"{name!r} may be {' or '.join(found)}; ask the person which one, or "
                         "read it from the film's edge")
    if re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)+", name):
        return name
    near = similar(name)
    raise ValueError(f"{name!r} is not in the film list" + (
        f"; is it {' or '.join(near)}?" if near else "") + " A film that is really missing "
        "gets a new id, <maker>-<name>, such as fujifilm-velvia-100f")


def says(query: str, text: str) -> bool:
    """Whether every word of the query is in the text."""
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", query.lower())
    return all(w in text.lower() for w in words)

