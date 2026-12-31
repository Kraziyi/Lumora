"""Where Lumora's config files are (docs/ai-core.md). Each part reads its own section."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

CONFIG_ENV = "LUMORA_CONFIG"


class ConfigError(ValueError):
    pass


def user_config_path() -> Path:
    if os.environ.get(CONFIG_ENV):
        return Path(os.environ[CONFIG_ENV]).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "lumora" / "config.toml"


def project_config_path(folder: Path | str) -> Path:
    from lumora.core.state import state_dir

    return state_dir(folder) / "config.toml"


def merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
