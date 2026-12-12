"""Encode frames to video with ffmpeg (external binary; use an LGPL build when shipping)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

PRESETS = {
    "h265-4k": ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-crf", "18", "-tag:v", "hvc1",
                "-vf", "scale=3840:-2"],
    "prores422hq": ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
    "prores4444": ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"],
    "h264-1080": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                  "-vf", "scale=1920:-2"],
}


def ffmpeg_cmd(pattern: str, out: Path, fps: float = 25, preset: str = "h265-4k") -> list[str]:
    """pattern: printf-style frame path, e.g. 'frames/%05d.tif'."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset}; choose from {sorted(PRESETS)}")
    return ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern, *PRESETS[preset], str(out)]


def encode(pattern: str, out: Path, fps: float = 25, preset: str = "h265-4k") -> Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found; install with `brew install ffmpeg`")
    subprocess.run(ffmpeg_cmd(pattern, out, fps, preset), check=True)
    return Path(out)
