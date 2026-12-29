"""Star trails: lighten blend of the sky with gap filling, levelling and fading, and a
separately chosen foreground.

Untracked sub-exposures each show the stars as short arcs; the shutter interval between
frames leaves gaps, so a plain lighten blend gives dotted trails. Gap filling measures the
rigid sky motion between consecutive frames (`sky_steps`, registered on the stars) and adds
copies of each frame moved a fraction of the way to the next one. Levelling removes the
per-frame sky offset (a lit cloud, a passing beam, airglow drift) before the blend, so one
bright frame does not lift the whole sky. Fade weights early frames down for a comet look.
The foreground is not blended with lighten (car lights, torches) but taken from the median
of a few frames, the lighten blend, or one chosen frame (light painting).

Every choice (frames to drop, gap steps, fade, foreground source, horizon) is decided by
the `star_trails_plan` AI task (lumora.ai.star_trails) with a rule fallback.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import cv2
import numpy as np

Ground = str | int  # "median" | "lighten" | frame index


def lighten(frames: list[np.ndarray]) -> np.ndarray:
    return np.max(np.stack(frames), axis=0).astype(np.float32)


def comet_trails(frames: list[np.ndarray], decay: float = 0.97) -> list[np.ndarray]:
    """Cumulative trails with fade, one output per input frame (for timelapse)."""
    acc = np.zeros_like(frames[0])
    out = []
    for f in frames:
        acc = np.maximum(acc * decay, f)
        out.append(acc.copy())
    return out


# ---- sky motion ---------------------------------------------------------------------------

def sky_steps(frames: Sequence[np.ndarray], sky_mask: np.ndarray | None = None
              ) -> list[np.ndarray]:
    """Rigid 2x3 warps W_i mapping frame i coordinates to frame i+1 (a star at x in frame i
    is at W_i x in frame i+1), registered on the stars in the sky."""
    from lumora.multi.astro_stack import register_sky

    return [register_sky(frames[i], frames[i + 1], sky_mask)
            for i in range(len(frames) - 1)]


def scale_warp(warp: np.ndarray, factor: float) -> np.ndarray:
    """The same motion in an image `factor` times larger."""
    w = warp.astype(np.float32).copy()
    w[:, 2] *= factor
    return w


def interpolate_warp(warp: np.ndarray, t: float) -> np.ndarray:
    """Fraction `t` of a rigid motion: rotation by t * angle about the same fixed point (the
    celestial pole as seen in the frame), or t * translation for a pure shift."""
    a = float(np.arctan2(warp[1, 0], warp[0, 0]))
    d = warp[:, 2].astype(np.float64)
    at = a * t
    rt = np.array([[np.cos(at), -np.sin(at)], [np.sin(at), np.cos(at)]])
    if abs(a) < 1e-7:
        dt = d * t
    else:
        r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pole = np.linalg.solve(np.eye(2) - r, d)
        dt = pole - rt @ pole
    return np.hstack([rt, dt[:, None]]).astype(np.float32)


def motion_px(warp: np.ndarray, h: int, w: int) -> float:
    """Largest displacement of the frame's corners and centre under `warp`."""
    pts = np.array([[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]], np.float64)
    moved = pts @ warp[:, :2].T + warp[:, 2]
    return float(np.max(np.linalg.norm(moved - pts, axis=1)))


SIDEREAL_DAY_H = 23.9345


def hours_for_angle(degrees: float) -> float:
    """Shooting time for trails of `degrees` around the pole: 15.04 degrees an hour."""
    return degrees / 360 * SIDEREAL_DAY_H


def turned_angle(exif: Sequence[Mapping[str, Any]]) -> dict[str, float] | None:
    """Hours from the first frame's start to the last one's end and how far the sky turned
    meanwhile; None unless every frame has a capture time."""
    when = [e.get("captured_at") for e in exif]
    if len(when) < 2 or any(t is None for t in when):
        return None
    last = max(range(len(when)), key=lambda i: when[i])
    seconds = (when[last] - min(when)).total_seconds()
    seconds += float(exif[last].get("exposure_time") or 0)
    hours = seconds / 3600
    return {"hours": round(hours, 3), "degrees": round(hours / SIDEREAL_DAY_H * 360, 2)}


# ---- blend --------------------------------------------------------------------------------

def _sky_level(f: np.ndarray, sky: np.ndarray) -> np.ndarray:
    return np.median(f[sky], axis=0).astype(np.float32) if sky.any() else np.zeros(3, np.float32)


def star_trails(frames: Sequence[np.ndarray], warps: Sequence[np.ndarray] | None,
                sky_mask: np.ndarray | None, gap_steps: int = 0, level: bool = True,
                fade: float = 0.0, ground: Ground = "median", ground_samples: int = 5,
                on_frame: Callable[[int, np.ndarray], None] | None = None,
                *, device: str | None = None
                ) -> dict[str, np.ndarray]:
    """Blend a sequence into star trails. Returns {'sky', 'ground', 'composite'}.

    frames: a sequence read once in order (plus `ground_samples` frames up front), so it may
    load lazily. warps: `sky_steps` at this resolution; None measures each step on the fly
    (full-resolution registration, one frame ahead) when gap_steps > 0.
    sky_mask: H x W 0..1, 1 = sky; None = all sky. fade: 0 = full trails, 0.8 = the first
    frame's stars at 20 % (comet look). ground: "median" of a few frames, "lighten", or a
    frame index. Device follows LUMORA_DEVICE, then auto.
    on_frame(i, composite) receives the growing trails after each frame.
    """
    n = len(frames)
    if n == 0:
        raise ValueError("no frames")
    if warps is not None and len(warps) != n - 1:
        raise ValueError("need n - 1 sky warps")
    from lumora.accel.device import compute_device

    dev = compute_device(device)
    first = frames[0]
    h, w = first.shape[:2]
    m = np.ones((h, w), np.float32) if sky_mask is None else sky_mask.astype(np.float32)
    picks = sorted({round(i * (n - 1) / max(ground_samples - 1, 1))
                    for i in range(min(ground_samples, n))})
    samples = {i: first if i == 0 else frames[i] for i in picks}
    if dev != "cpu":
        from lumora.accel.startrail import blend

        return blend(frames, samples, warps, m, gap_steps, level, fade, ground, on_frame, dev)

    sky = m > 0.5
    ref_level = np.median(np.stack([_sky_level(f, sky) for f in samples.values()]), axis=0)

    gnd: np.ndarray | None = None
    if isinstance(ground, int) and not isinstance(ground, bool):
        if not 0 <= ground < n:
            raise ValueError(f"ground frame {ground} out of range")
        gnd = samples[ground] if ground in samples else frames[ground]
    elif ground == "median":
        gnd = np.median(np.stack(list(samples.values())), axis=0).astype(np.float32)
    elif ground != "lighten":
        raise ValueError(f"unknown ground source {ground!r}")
    lit_ground = None

    acc = None
    mm = m[..., None]
    def load(i):
        return (samples[i] if i in samples else frames[i]).astype(np.float32)

    nxt = load(0)
    for i in range(n):
        f = nxt
        nxt = load(i + 1) if i < n - 1 else None
        step = None
        if gap_steps > 0 and nxt is not None:
            if warps is not None:
                step = warps[i]
            else:
                from lumora.multi.astro_stack import register_sky

                step = register_sky(f, nxt, m)
        if level:
            f = f - (_sky_level(f, sky) - ref_level)
        if ground == "lighten":
            lit_ground = f if lit_ground is None else np.maximum(lit_ground, f)
        wgt = 1.0 - fade * (1.0 - i / (n - 1)) if n > 1 else 1.0
        layers = [f]
        if step is not None:
            for k in range(1, gap_steps + 1):
                wt = interpolate_warp(step, k / (gap_steps + 1))
                moved = cv2.warpAffine(f, wt, (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
                mv = cv2.warpAffine(m, wt, (w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
                # only sky that stays sky: do not drag the foreground above the horizon
                keep = np.minimum(m, mv)[..., None]
                layers.append(moved * keep + f * (1 - keep))
        for layer in layers:
            v = ref_level + (layer - ref_level) * wgt if wgt != 1.0 else layer
            acc = v if acc is None else np.maximum(acc, v)
        if on_frame is not None:
            g = gnd if gnd is not None else lit_ground
            on_frame(i, (acc * mm + g * (1 - mm)).astype(np.float32))
    g = gnd if gnd is not None else lit_ground
    assert acc is not None and g is not None
    return {"sky": acc.astype(np.float32), "ground": g.astype(np.float32),
            "composite": (acc * mm + g * (1 - mm)).astype(np.float32)}
