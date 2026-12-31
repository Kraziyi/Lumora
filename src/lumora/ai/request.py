"""What a grading model gets to see: a small preview, statistics and the current edit.

Only a downscaled sRGB JPEG re-encoded from the pixel array is ever sent (no original file,
no embedded metadata), plus numbers and a short EXIF summary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np

from lumora.core.params import EditParams

Mode = Literal["auto", "prompt", "refine"]
RequestKind = Literal["edit", "variants"]
PREVIEW_MAX_SIDE = 1024
EXIF_KEYS = ("make", "camera", "lens", "focal_length", "f_number", "exposure_time", "iso",
             "captured_at", "raw", "as_shot_temperature_k", "as_shot_tint", "color_profile",
             "software")


@dataclass
class Turn:
    """One earlier exchange in a prompt session."""

    prompt: str | None
    intent: str
    rationale: str = ""


@dataclass
class GradingRequest:
    mode: Mode
    preview_jpeg: bytes
    current: EditParams
    stats: dict[str, Any]
    prompt: str | None = None
    history: list[Turn] = field(default_factory=list)
    taste: str = ""
    # learned from finished photos (lumora.ai.habits), natural finish only: Habit fields and
    # `now`, the same measure of the current edit
    habits: list[dict[str, Any]] = field(default_factory=list)
    scene_habits: str = ""  # the same for each named kind of scene, until one is chosen
    available_masks: list[str] = field(default_factory=list)
    exif: dict[str, Any] = field(default_factory=dict)
    genre_hint: str | None = None
    guidance: list[str] = field(default_factory=list)  # guide fragment hints (#167)
    previous_plan: dict[str, Any] | None = None  # refine mode: the plan being checked
    # Multi-turn editing (docs/ai-core.md). Defaults keep single-shot requests unchanged.
    request_kind: RequestKind = "edit"
    n_variants: int = 3
    locks: list[str] = field(default_factory=list)  # dotted EditParams paths the AI must keep
    path: list[str] = field(default_factory=list)  # summaries of every step root -> HEAD
    feedback: list[str] = field(default_factory=list)  # ratings, rejected variants, answers
    finish: str = "natural"  # natural | crafted (lumora.ai.plan.Finish)
    light_design: dict[str, Any] | None = None  # crafted: the design earlier turns follow
    base_preview_jpeg: bytes | None = None  # the starting point, for reference


def downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def encode_jpeg(display: np.ndarray, quality: int = 85) -> bytes:
    """sRGB-encoded float [0, 1] RGB -> JPEG bytes (no metadata)."""
    u8 = (np.clip(display, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return enc.tobytes()


def image_stats(display: np.ndarray) -> dict[str, Any]:
    """Numbers that help a model judge exposure and colour without trusting its eyes alone.

    Computed on the sRGB-encoded preview, the same pixels the model sees.
    """
    from lumora.core.color import rgb_to_lab, srgb_to_work
    from lumora.core.image import srgb_to_linear

    d = np.clip(display, 0, 1).astype(np.float32)
    y = 0.2126 * d[..., 0] + 0.7152 * d[..., 1] + 0.0722 * d[..., 2]  # sRGB display luma
    hist, _ = np.histogram(y, bins=16, range=(0, 1))
    lab = rgb_to_lab(srgb_to_work(srgb_to_linear(d)))
    p = np.percentile(y, [1, 5, 50, 95, 99])
    return {
        "luma_percentiles": {k: round(float(v), 3) for k, v in zip(
            ("p1", "p5", "p50", "p95", "p99"), p, strict=True)},
        "clipped_highlights_pct": round(float((d.max(axis=2) >= 0.995).mean() * 100), 2),
        "crushed_shadows_pct": round(float((y <= 0.01).mean() * 100), 2),
        "mean_lab": [round(float(v), 1) for v in lab.reshape(-1, 3).mean(axis=0)],
        "histogram_16": [round(float(v), 4) for v in hist / max(hist.sum(), 1)],
    }


def exif_summary(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Capture settings a model may see (never GPS or serial numbers).

    The as-shot white (`as_shot_temperature_k`, `as_shot_tint`, from RAW metadata) is the
    starting point for absolute `white_balance` values; for JPEG/TIFF the renderer assumes
    5500 K, which is reported the same way so the model always has a reference.
    """
    meta = meta or {}
    out = {k: str(meta[k]) if k == "captured_at" else meta[k] for k in EXIF_KEYS if k in meta}
    for k in ("as_shot_temperature_k", "as_shot_tint"):
        if isinstance(out.get(k), float):
            out[k] = round(out[k], 1 if k.endswith("tint") else 0)
    if "as_shot_temperature_k" not in out:
        out["as_shot_temperature_k"], out["as_shot_tint"] = 5500.0, 0.0
        out["as_shot_white_assumed"] = True
    return out


def build_request(img: np.ndarray, current: EditParams, mode: Mode = "auto",
                  prompt: str | None = None, *, masks: dict[str, np.ndarray] | None = None,
                  meta: dict[str, Any] | None = None, history: list[Turn] | None = None,
                  taste: str = "", genre_hint: str | None = None,
                  previous_plan: dict[str, Any] | None = None,
                  max_side: int = PREVIEW_MAX_SIDE, base: EditParams | None = None,
                  **extra: Any) -> GradingRequest:
    """Render `current` onto a downscaled copy of linear `img` and package it for a model."""
    from lumora.core.io import to_display
    from lumora.single.render import render

    small = downscale(np.asarray(img, np.float32), max_side)
    small_masks = None
    if masks:
        h, w = small.shape[:2]
        small_masks = {k: cv2.resize(np.asarray(v, np.float32), (w, h),
                                     interpolation=cv2.INTER_AREA) for k, v in masks.items()}
    display = to_display(render(small, current, masks=small_masks, meta=meta))
    if base is not None:
        extra["base_preview_jpeg"] = encode_jpeg(
            to_display(render(small, base, masks=small_masks, meta=meta)))
    stats = image_stats(display)
    if small_masks and "face" in small_masks:
        from lumora.core.color import srgb_to_work
        from lumora.core.image import srgb_to_linear
        from lumora.single.portrait_tone import measure_portrait_tone

        portrait = measure_portrait_tone(srgb_to_work(srgb_to_linear(display)), small_masks)
        if portrait is not None:
            stats["portrait"] = portrait
    return GradingRequest(
        mode=mode, preview_jpeg=encode_jpeg(display), current=current,
        stats=stats, prompt=prompt, history=list(history or []), taste=taste,
        available_masks=sorted(masks or {}), exif=exif_summary(meta), genre_hint=genre_hint,
        previous_plan=previous_plan, **extra)
