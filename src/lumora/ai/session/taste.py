"""The photographer's taste notes for a folder, which every later AI turn there reads."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

TASTE_FILE = "taste.md"
TASTE_PROMPT_CHARS = 2000  # the newest notes are what a model sees


def taste_path(folder: Path | str) -> Path:
    from lumora.core.state import state_dir

    return state_dir(folder) / TASTE_FILE


def read_taste(folder: Path | str) -> str:
    """The photographer's taste notes for a folder (ratings and notes added by hand)."""
    p = taste_path(folder)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def add_taste(folder: Path | str, note: str, source: str = "") -> Path:
    """Append one line to the folder's taste notes; every later AI turn there sees it."""
    p = taste_path(folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = f"- {datetime.now():%Y-%m-%d} {note.strip()}" + (f" [{source}]" if source else "")
    with p.open("a", encoding="utf-8") as f:
        f.write(line.replace("\n", " ") + "\n")
    return p
