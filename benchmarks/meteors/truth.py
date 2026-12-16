"""Ground truth for the meteor benchmark: the owner's hand-confirmed meteors.

One JSON file per sequence (the photos stay outside git, in `samples/raw/` or anywhere on
disk; only this format and the runner are committed):

    {
      "version": 1,
      "name": "perseids-2025-D",
      "complete": true,                 # every meteor in these frames is listed
      "files": ["IMG_0001.CR3", ...],   # optional: the sequence, in order
      "meteors": [
        {"file": "IMG_0123.CR3"},                                   # frame only
        {"file": "IMG_0140.CR3", "x0": 812, "y0": 340, "x1": 1015, "y1": 602,
         "label": "shower"}                                          # with the streak
      ]
    }

`file` is relative to the sequence folder. Endpoints are full-resolution pixels; give all
four or none. `complete: false` means only recall is meaningful (a confirmed subset).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class TruthError(ValueError):
    """A ground-truth file that cannot be used (one-line message)."""


class TruthMeteor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    label: Literal["shower", "sporadic"] | None = None

    @model_validator(mode="after")
    def _all_or_no_endpoints(self) -> TruthMeteor:
        given = [v is not None for v in (self.x0, self.y0, self.x1, self.y1)]
        if any(given) and not all(given):
            raise ValueError("give all four endpoints (x0, y0, x1, y1) or none")
        return self

    @property
    def has_line(self) -> bool:
        return self.x0 is not None

    @property
    def length_px(self) -> float | None:
        if not self.has_line:
            return None
        return ((self.x1 - self.x0) ** 2 + (self.y1 - self.y0) ** 2) ** 0.5


class TruthSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    name: str
    complete: bool = True
    files: list[str] | None = None
    meteors: list[TruthMeteor] = Field(default_factory=list)

    @model_validator(mode="after")
    def _meteors_in_files(self) -> TruthSet:
        if self.files is not None:
            known = set(self.files)
            missing = sorted({m.file for m in self.meteors} - known)
            if missing:
                raise ValueError(f"meteor file not in files: {missing[0]}")
        return self


def load_truth(path: str | Path) -> TruthSet:
    """Read and validate a ground-truth file; raise TruthError with one line on failure."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise TruthError(f"{p}: no such file") from None
    except json.JSONDecodeError as e:
        raise TruthError(f"{p}: not JSON (line {e.lineno}: {e.msg})") from None
    try:
        return TruthSet.model_validate(data)
    except ValidationError as e:
        err = e.errors()[0]
        where = ".".join(str(x) for x in err["loc"]) or "file"
        raise TruthError(f"{p}: {where}: {err['msg']}") from None
