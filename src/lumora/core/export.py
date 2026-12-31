"""What an exported file is made for: colour space, size, output sharpening, who made it
(issues #128, #130, #134). Nothing here is part of an edit; it only shapes the file.

Recipes are named option sets, e.g. a small sRGB JPEG for the web and a 16-bit Adobe RGB TIFF
for print from one call. Built-in ones can be changed, and more added, in `config.toml`:

    [export]
    author = "..."            # written into every export
    copyright = "..."
    contact = "https://..."
    sensitive_keywords = ["..."]  # besides nest, endangered, ...

    [[export.private_areas]]  # exports from here leave the position out
    name = "home"
    lat = 0.0
    lon = 0.0
    radius_km = 2.0

    [export.recipes.web]
    format = "jpg"
    max_side = 2048
    sharpen = "screen"
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ColorSpace = Literal["srgb", "display-p3", "adobe-rgb", "rec2020"]
Medium = Literal["screen", "matte", "glossy"]
MAX_PIXELS = 200_000_000
MAX_JPEG_SIDE = 65_500

# medium -> (radius in output pixels, strength at amount 1). Paper spreads ink, matte most.
_SHARPEN = {"screen": (0.6, 1.2), "glossy": (0.9, 1.4), "matte": (1.2, 1.7)}


class ExportOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color_space: ColorSpace = Field("srgb", description="srgb: web; display-p3: phones, "
                                    "Macs; adobe-rgb: print")
    max_side: int | None = Field(None, ge=16)
    upscale: Literal[1, 2, 4] = Field(1, description="Enlarge")
    sharpen: Medium | None = Field(None, description="For this medium, after resizing")
    sharpen_amount: float = Field(0.5, ge=0, le=1)
    quality: int = Field(95, ge=1, le=100, description="JPEG quality")
    strip_gps: bool | None = Field(None, description="Leave the position out; default: "
                                   "only for sensitive places (nests, private areas)")
    hdr: bool = Field(False, description="JPEG with a gain map: brighter highlights on HDR "
                      "screens, unchanged on others")


class Recipe(ExportOptions):
    format: Literal["jpg", "png", "tif"] = "jpg"


class PrivateArea(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = ""
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    radius_km: float = Field(1.0, gt=0)


class ExportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    author: str = ""
    copyright: str = ""
    contact: str = ""
    private_areas: list[PrivateArea] = []
    sensitive_keywords: list[str] = []
    recipes: dict[str, Recipe] = {}


BUILTIN = {
    "web": Recipe(max_side=2048, sharpen="screen", quality=90),
    "wide": Recipe(color_space="display-p3"),
    "print": Recipe(format="tif", color_space="adobe-rgb", sharpen="glossy"),
}


def load_export_config(folder: Path | str | None = None) -> ExportConfig:
    """`[export]` of the user's config file with that of the photo folder on top."""
    from lumora.core.config import (
        ConfigError,
        merge,
        project_config_path,
        user_config_path,
    )

    data: dict[str, Any] = {"recipes": {k: r.model_dump() for k, r in BUILTIN.items()}}
    paths = [user_config_path()] + ([project_config_path(folder)] if folder is not None else [])
    for path in paths:
        if path.is_file():
            try:
                found = tomllib.loads(path.read_text(encoding="utf-8")).get("export", {})
            except tomllib.TOMLDecodeError as e:
                raise ConfigError(f"{path}: {e}") from e
            data = merge(data, found)
    try:
        return ExportConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(str(e)) from e


# ---- size and sharpness -------------------------------------------------------------------

def _root(y: np.ndarray) -> np.ndarray:
    return np.cbrt(y)


def upscale(img: np.ndarray, factor: int) -> np.ndarray:
    """Enlarge a linear image with Lanczos, without the rims it leaves at hard edges: every
    pixel stays within the range of the source pixels around it."""
    if factor == 1:
        return img
    h, w = img.shape[:2]
    if h * w * factor * factor > MAX_PIXELS:
        raise ValueError(f"{w * factor} x {h * factor} pixels is too large to export (limit "
                         f"{MAX_PIXELS // 1_000_000} MP)")
    src = _root(np.asarray(img, np.float32))  # near-perceptual: rings are even in both tones
    size = (w * factor, h * factor)
    out = cv2.resize(src, size, interpolation=cv2.INTER_LANCZOS4)
    k = np.ones((3, 3), np.uint8)
    lo = cv2.resize(cv2.erode(src, k), size, interpolation=cv2.INTER_NEAREST)
    hi = cv2.resize(cv2.dilate(src, k), size, interpolation=cv2.INTER_NEAREST)
    np.clip(out, lo, hi, out=out)
    return out * out * out


def output_sharpen(img: np.ndarray, medium: Medium, amount: float) -> np.ndarray:
    """Sharpen the lightness of a finished picture for where it will be looked at."""
    from lumora.core.color import luminance

    if amount <= 0:
        return img
    radius, strength = _SHARPEN[medium]
    y = np.maximum(luminance(img), 1e-6)
    p = _root(y)
    d = p - cv2.GaussianBlur(p, (0, 0), radius)
    d = np.sign(d) * np.maximum(np.abs(d) - 0.004, 0)  # leave grain and smooth sky alone
    k = np.ones((3, 3), np.uint8)
    lo, hi = cv2.erode(p, k), cv2.dilate(p, k)
    room = 0.15 * (hi - lo)  # a little past the neighbours, never a visible rim
    q = np.clip(p + 2 * strength * amount * d, np.maximum(lo - room, 0), hi + room)
    return (img * ((q / p) ** 3)[..., None]).astype(np.float32, copy=False)


def finish(img: np.ndarray, opts: ExportOptions) -> np.ndarray:
    """The rendered picture at its final size, sharpened for its medium."""
    out = upscale(img, opts.upscale)
    if opts.sharpen:
        out = output_sharpen(out, opts.sharpen, opts.sharpen_amount)
    return out


# ---- who made it, and where -----------------------------------------------------------------

class Credit(BaseModel):
    """Text written into a file: XMP (what Lightroom, Bridge and photo sites read) plus the
    EXIF artist and copyright fields."""

    model_config = ConfigDict(extra="forbid")

    title: str = ""
    caption: str = ""
    keywords: list[str] = []
    author: str = ""
    copyright: str = ""
    contact: str = ""
    note: str = ""  # e.g. that the file was enlarged

    def __bool__(self) -> bool:
        return any(self.model_dump().values())


def clean_keywords(words: list[str]) -> list[str]:
    """Trimmed, without repeats (case ignored), in the given order."""
    out: dict[str, str] = {}
    for w in words:
        w = " ".join(str(w).split())
        if w:
            out.setdefault(w.casefold(), w)
    return list(out.values())


# Words that mean a place can be harmed by telling where it is.
SENSITIVE = ("nest", "nests", "nesting", "nestling", "nestlings", "breeding", "roost", "den",
             "endangered", "巢", "育雏", "繁殖", "濒危", "国家一级保护")


def _sensitive_word(texts: list[str], words: list[str]) -> str | None:
    for text in texts:
        low = text.casefold()
        tokens = {t.strip(".,;:!?()\"'") for t in low.replace("-", " ").split()}
        for w in words:
            k = w.casefold()
            if k in tokens or ((not k.isascii() or " " in k) and k in low):
                return w
    return None


def _degrees(gps: dict[int, Any]) -> tuple[float, float] | None:
    try:
        out = []
        for ref, tag, neg in ((1, 2, "S"), (3, 4, "W")):
            d, m, s = ([a / b for a, b in gps[tag]] + [0.0, 0.0])[:3]
            v = d + m / 60 + s / 3600
            out.append(-v if str(gps.get(ref, "")).upper().startswith(neg) else v)
        return out[0], out[1]
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    p1, l1, p2, l2 = np.radians([*a, *b])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(min(1.0, h))))


def gps_decision(gps: dict[int, Any], strip: bool | None, texts: list[str],
                 cfg: ExportConfig) -> tuple[bool, str | None]:
    """(leave the position out?, why). An explicit choice wins; otherwise the position stays
    unless the words describe a sensitive place or it lies in one of the private areas."""
    if strip is not None or not gps:
        return bool(strip), None
    word = _sensitive_word(texts, [*SENSITIVE, *cfg.sensitive_keywords])
    if word:
        return True, f"position left out: the photo's words mention '{word}'"
    here = _degrees(gps)
    for area in cfg.private_areas if here else []:
        if _distance_km(here, (area.lat, area.lon)) <= area.radius_km:
            return True, f"position left out: inside the private area '{area.name or 'unnamed'}'"
    return False, None
