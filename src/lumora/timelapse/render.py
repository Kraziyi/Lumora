"""Encode frames to video with ffmpeg (external binary; use an LGPL build when shipping)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _bt709(size: str = "") -> list[str]:
    """Options that convert sRGB frames to BT.709 YUV, video range, and tag the file so.

    size: "width:height" for the scale filter; empty keeps the size of the frames.

    Matrix: ffmpeg converts RGB with the BT.601 matrix unless told otherwise, while players
    take HD and 4K video for BT.709, which shifts saturated colours (red by 18 of 255 levels).

    Transfer: tagged as what it is, sRGB (iec61966-2-1). The frames are sRGB encoded and only
    the matrix is applied to them. With a bt709 transfer tag, colour-managed players (macOS)
    decode them with another curve and show mid-greys 11 levels too light; Chromium shows the
    same colours with either tag.

    Tags are given twice, because the ffmpeg version and the encoder decide which one ends up in
    the file: ffmpeg 7 and later take primaries and transfer from the frames (setparams), x264
    in ffmpeg 4 takes them from the options. Without setparams a video from JPEG frames can
    keep the BT.601 tag of the JPEGs.

    Flags: without accurate_rnd (and on ffmpeg 6.1 without full chroma too), JPEG frames get a
    faint tint on greys in 8-bit video. bicubic is the default that setting any flag would
    switch off.
    """
    scale = [size] if size else []
    scale += ["out_color_matrix=bt709", "out_range=tv",
              "flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"]
    tags = {"colorspace": "bt709", "color_primaries": "bt709", "color_trc": "iec61966-2-1"}
    on_frames = ":".join(f"{k}={v}" for k, v in tags.items())
    return ["-vf", f"scale={':'.join(scale)},setparams={on_frames}:range=tv",
            *(arg for k, v in tags.items() for arg in (f"-{k}", v)), "-color_range", "tv"]


PRESETS = {
    "h265-4k": ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-crf", "18", "-tag:v", "hvc1",
                *_bt709("3840:-2")],
    "prores422hq": ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le",
                    *_bt709()],
    "prores4444": ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le",
                   *_bt709()],
    "h264-1080": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                  *_bt709("1920:-2")],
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
