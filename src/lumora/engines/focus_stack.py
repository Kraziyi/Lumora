from __future__ import annotations

from pathlib import Path

from lumora.engines.base import TOOLS


def run(inputs: list[Path], output: Path) -> Path:
    TOOLS["focus-stack"].run(f"--output={output}", *map(str, inputs))
    return output
