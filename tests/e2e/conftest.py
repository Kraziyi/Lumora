"""Fixtures for end-to-end journeys: the installed `lumora` command run as a subprocess on
synthetic files, checked by what lands on disk. See CONTRIBUTING.md, "Test layers"."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from lumora.core.color import REC2020_TO_XYZ

CAM = np.linalg.inv(REC2020_TO_XYZ)  # a camera whose native primaries are Rec.2020


def lumora_exe() -> str:
    exe = shutil.which("lumora", path=str(Path(sys.executable).parent)) or shutil.which("lumora")
    if not exe:
        raise RuntimeError("the `lumora` command is not installed in this environment")
    return exe


@dataclass
class Result:
    code: int
    out: str
    err: str

    def json(self):
        return json.loads(self.out)


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Run `lumora ARGS` in a clean environment (no API keys, no user config)."""
    env = {k: v for k, v in os.environ.items()
           if not k.endswith("_API_KEY") and k not in ("LUMORA_HOME", "LUMORA_GRADER")}
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    env["APPDATA"] = str(tmp_path / "config")
    # macOS keeps it in ~/Library: never read or write the developer's own
    env["LUMORA_CONFIG"] = str(tmp_path / "config" / "lumora" / "config.toml")
    env["PYTHONIOENCODING"] = "utf-8"
    env["COLUMNS"] = "200"

    def run(*args, cwd: Path | None = None, extra_env: dict | None = None,
            stdin: str | None = None, check: bool = True) -> Result:
        p = subprocess.run([lumora_exe(), *map(str, args)], cwd=cwd or tmp_path,
                           env={**env, **(extra_env or {})}, input=stdin,
                           capture_output=True, text=True, encoding="utf-8", timeout=300)
        r = Result(p.returncode, p.stdout, p.stderr)
        if check and r.code != 0:
            raise AssertionError(f"lumora {' '.join(map(str, args))} -> {r.code}\n{r.err}")
        return r

    run.env = env
    return run


def scene_rgb(h: int = 160, w: int = 240, seed: int = 0) -> np.ndarray:
    from tests.synthetic import gradient_sky_scene

    return gradient_sky_scene(h, w, seed)


def write_dng(path: Path, rgb: np.ndarray | None = None, gain: float = 1.0) -> Path:
    from tests.synthetic import write_synthetic_dng

    rgb = scene_rgb() if rgb is None else rgb
    h, w = rgb.shape[:2]
    rgb = rgb[: h - h % 2, : w - w % 2]
    xyz = np.clip(rgb * gain, 0, 1) @ REC2020_TO_XYZ.T
    write_synthetic_dng(path, xyz.astype(np.float32), CAM)
    return path


@pytest.fixture
def photo(tmp_path) -> Path:
    """A synthetic RAW (DNG, Make 'Lumora', Model 'Synthetic') in its own folder."""
    d = tmp_path / "shoot"
    d.mkdir()
    return write_dng(d / "photo.dng")


def jpeg_with_exif(path: Path, rgb8: np.ndarray, entries: list[tuple[int, int, object]]) -> Path:
    """Write a JPEG with an APP1 Exif segment holding one IFD (tag, type, value)."""
    from tests.synthetic import _tiff_ifd

    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR))
    assert ok
    data = enc.tobytes()
    payload = b"Exif\0\0" + _tiff_ifd(entries)
    app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    path.write_bytes(data[:2] + app1 + data[2:])
    return path


def plan_answer(adjustments: dict | None = None, deltas: dict | None = None,
                message: str = "ok") -> dict:
    plan = {"version": "lumora.edit_plan/1",
            "scene": {"genre": "landscape", "subjects": [], "issues": [], "horizon_y": 0.5,
                      "description": "synthetic sky over ground"},
            "intent": message, "adjustments": adjustments or {}, "local": [],
            "rationale": "test", "confidence": 0.5}
    if deltas:
        plan["deltas"] = deltas
    return {"version": "lumora.answer/2", "kind": "plan", "message": message, "plan": plan}


@pytest.fixture
def answer(tmp_path):
    counter = iter(range(10_000))

    def write(*args, **kwargs) -> Path:
        p = tmp_path / f"answer_{next(counter)}.json"
        p.write_text(json.dumps(plan_answer(*args, **kwargs)), encoding="utf-8")
        return p

    return write
