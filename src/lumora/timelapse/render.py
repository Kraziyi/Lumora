"""Encode frames to video with ffmpeg (external binary; use an LGPL build when shipping)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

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


def parse_probe(text: str) -> dict[str, Any] | None:
    """Size, frame rate, length, codec and pixel format from what `ffmpeg -i` prints."""
    video = re.search(r"Video: (\w+).*?, (\w+)(?:\(.*?\))?, (\d+)x(\d+).*?([\d.]+) fps", text)
    if not video:
        return None
    codec, pixels, w, h, fps = video.groups()
    out = {"width": int(w), "height": int(h), "fps": float(fps), "codec": codec,
           "pixel_format": pixels}
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if length:
        hours, minutes, seconds = length.groups()
        out["seconds"] = round(int(hours) * 3600 + int(minutes) * 60 + float(seconds), 2)
    return out


def probe(path: Path) -> dict[str, Any] | None:
    """What a finished video file really is, read from the file with ffmpeg."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return parse_probe(r.stderr)
