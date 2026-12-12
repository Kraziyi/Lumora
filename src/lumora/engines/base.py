from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExternalTool:
    name: str
    binary: str
    mac_hint: str
    licence: str

    def path(self) -> str | None:
        for cand in (self.binary, *MAC_APP_PATHS.get(self.name, [])):
            p = shutil.which(cand) or (cand if Path(cand).exists() else None)
            if p:
                return p
        return None

    def available(self) -> bool:
        return self.path() is not None

    def run(self, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
        exe = self.path()
        if not exe:
            raise RuntimeError(f"{self.name} not found. Install: {self.mac_hint}")
        return subprocess.run([exe, *args], cwd=cwd, check=True, capture_output=True, text=True)


MAC_APP_PATHS = {
    "siril": ["/Applications/Siril.app/Contents/MacOS/siril-cli"],
    "darktable": ["/Applications/darktable.app/Contents/MacOS/darktable-cli"],
}

TOOLS = {
    "siril": ExternalTool("siril", "siril-cli", "https://siril.org/download/", "GPL-3.0"),
    "darktable": ExternalTool("darktable", "darktable-cli", "brew install --cask darktable",
                              "GPL-3.0"),
    "enfuse": ExternalTool("enfuse", "enfuse", "brew install hugin (or enblend-enfuse)", "GPL-2.0"),
    "focus-stack": ExternalTool("focus-stack", "focus-stack",
                                "github.com/PetteriAimonen/focus-stack", "MIT"),
    "ffmpeg": ExternalTool("ffmpeg", "ffmpeg", "brew install ffmpeg", "LGPL/GPL by build"),
    "exiftool": ExternalTool("exiftool", "exiftool", "brew install exiftool", "Artistic/GPL"),
}


def status() -> dict[str, bool]:
    return {k: t.available() for k, t in TOOLS.items()}
