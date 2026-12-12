"""Where Lumora keeps its working state for a folder of photos.

By default next to the photos, in `<photo folder>/.lumora/`: edit sessions, request folders
for AIs, taste notes, the folder's AI configuration and project files. Set `LUMORA_HOME`
(or pass `lumora --state-dir DIR`) to keep all of it elsewhere instead, for read-only or
synced photo folders and card readers: each photo folder then gets its own directory
`$LUMORA_HOME/folders/<folder name>-<hash of its path>/`, with `folder.txt` naming the
photo folder it belongs to. Originals are never written either way.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

STATE_ENV = "LUMORA_HOME"
FOLDER_STATE = ".lumora"


def state_home() -> Path | None:
    v = os.environ.get(STATE_ENV, "").strip()
    return Path(v).expanduser().resolve() if v else None


def state_dir(folder: Path | str, create: bool = False) -> Path:
    """The state directory for photos in `folder` (see the module docstring)."""
    folder = Path(folder).resolve()
    home = state_home()
    if home is None:
        d = folder / FOLDER_STATE
    else:
        key = hashlib.sha256(str(folder).encode("utf-8")).hexdigest()[:12]
        d = home / "folders" / f"{folder.name or 'root'}-{key}"
        if not (d / "folder.txt").exists():  # say which photo folder this belongs to
            d.mkdir(parents=True, exist_ok=True)
            (d / "folder.txt").write_text(str(folder) + "\n", encoding="utf-8")
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def state_dir_for(image: Path | str, create: bool = False) -> Path:
    """The state directory for one photo's folder."""
    return state_dir(Path(image).resolve().parent, create)
