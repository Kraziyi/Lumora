"""Numeric metrics and checks for executing tools (issue #73).

After each executing step the AI used to look at a picture to know whether it worked.
Most of those questions have numeric answers that cost ~100 tokens instead of ~1 k: every
executing tool returns a compact `metrics` block and a `checks` list of one-line warnings.
They do not replace looking: every edit is also reviewed closely (lumora.ai.review).

Metrics are measured on a small analysis copy (<= ANALYSIS_SIDE px), never on the full
image, and are deterministic. Every threshold lives in THRESHOLDS.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np

ANALYSIS_SIDE = 512

# metric -> (limit, message). A check fires when the metric is above the limit (below, for
# metrics in LOWER_LIMITS). Messages take the measured value and the limit.
THRESHOLDS: dict[str, tuple[float, str]] = {
    "highlights_clipped_pct": (1.0, "highlights clipped {v:.1f} % (> {t:g} %)"),
    "shadows_clipped_pct": (5.0, "shadows crushed {v:.1f} % (> {t:g} %)"),
    "sky_highlights_clipped_pct": (1.0, "sky highlights clipped {v:.1f} % (> {t:g} %)"),
    "star_elongation": (1.3, "stars elongated {v:.2f} (> {t:g}): look at the stack "
                             "alignment"),
    "fwhm_growth": (1.25, "stars {v:.2f}x wider than in the frames (> {t:g}x): look at the "
                          "stack alignment"),
    "alignment_residual_px": (1.0, "alignment residual {v:.1f} px (> {t:g} px): look at the "
                                   "stack"),
    "ghost_area_pct": (10., "motion covers {v:.1f} % (> {t:g} %): inspect moving subjects"),
    "seam_cost": (.05, "seam difference {v:.3f} (> {t:g}): inspect the join"),
    "rejected_pct": (50.0, "{v:.0f} % of the frames rejected (> {t:g} %)"),
    "feathers_clipped_pct": (1.0, "feathers without detail {v:.1f} % of the bird (> {t:g} %): "
                                  "lower highlights or exposure on 'bird'"),
    "halo": (5.0, "rims along edges {v:.0f} levels (> {t:g}): look at the skyline and the "
                  "subject's outline"),
    "banding_pct": (0.25, "visible steps in {v:.1f} % of the smooth areas (> {t:g} %): look at "
                          "the sky"),
    "noise_gain": (1.8, "smooth areas {v:.1f}x grainier than before (> {t:g}x)"),
    "speckle": (3.0, "noise speckles the mask of a local edit ({v:.0f} levels, > {t:g}), seen "
                     "only at full size: give local edit speckle_local a mask with `smooth` "
                     "0.0006 to 0.002, and look at speckle_at"),
    "tilt_deg": (1.0, "horizon tilted {v:.1f} deg (> {t:g} deg)"),
    "frame_lost_pct": (30.0, "{v:.0f} % of the frame lost to rotate/crop (> {t:g} %)"),
    "mask_uncertain_pct": (5.0, "mask uncertain on {v:.1f} % of the image (> {t:g} %): "
                                "look at its edge"),
    "mask_coverage_pct": (1.0, "mask covers only {v:.1f} % of the image (< {t:g} %)"),
    "contrast_loss_pct": (8.0, "flatter than the camera JPEG: contrast -{v:.0f} % (> {t:g} %): "
                               "look at both"),
    "colour_loss_pct": (10.0, "less colourful than the camera JPEG: -{v:.0f} % (> {t:g} %): "
                              "look at sky and skin"),
    "added_clipped_pct": (1.0, "highlights clipped {v:.1f} % more than the camera JPEG "
                               "(> {t:g} %)"),
    "blown_patch_pct": (0.15, "the edit burnt a patch of {v:.1f} % of the frame to flat white "
                              "(> {t:g} %) where the photo has tone: see blown_patch_at, bring "
                              "the light there down"),
    "greyed_white_pct": (2.0, "white the camera clipped was pulled down to flat grey on "
                              "{v:.1f} % of the frame (> {t:g} %): a JPEG has no detail "
                              "there; keep it white"),
    "darker_by": (0.06, "darker than the camera JPEG: middle tone (of the person, when "
                        "there is one) -{v:.2f} (> {t:g}): fine when the mood asks for it, "
                        "otherwise look at both"),
    "colour_gain_pct": (30.0, "much more colourful than the camera JPEG: +{v:.0f} % (> {t:g} %): "
                              "does it still look natural? edit_strength 0.5 or less warmth "
                              "and saturation"),
    "colour_push_pct": (60.0, "more colourful than the photo by {v:.0f} % (> {t:g} %), like dye "
                              "rather than light: lower the first of pushed_by"),
    "white_cast": (8.0, "white things took on colour ({v:.0f} in CIELAB, > {t:g}): keep boats, "
                        "houses and snow clean, with less grading or a mask on them"),
    "white_scene_cast": (1.5, "the white scene took on a tint ({v:.1f} in CIELAB, > {t:g}), which "
                              "shows when most of the frame is white: neutral unless a warm or "
                              "cold white was asked for"),
    "detail_lost_pct": (30.0, "the features lost {v:.0f} % of their definition against the "
                        "original (> {t:g} %): skin smoothing or dodge and burn runs them "
                        "together; lower it round that feature (skin_refine_regions)"),
    "edges_lost_pct": (25.0, "the skin's own edges (the nose's ridge and wing, the line of "
                       "shade along a cheekbone or the jaw) lost {v:.0f} % of their "
                       "steepness (> {t:g} %): smoothing took the face's form; lower "
                       "skin_refine / pore_refine on the nose (skin_refine_regions) and keep "
                       "skin locals off it"),
    "modelling_lost_pct": (20.0, "the face lost {v:.0f} % of its modelling (light and shade "
                           "shaping it) against the original (> {t:g} %): it reads flat"),
    "added_marks": (0, "the retouch made {v:.0f} dark or light mark(s) on the skin that the "
                       "photo does not have, at portrait.added_at (x, y): look there with "
                       "edit_face_closeups and undo the step that made it (a heal: "
                       "retouch.heal_skip)"),
    "went_black_pct": (8.0, "{v:.0f} % of the picture went black (> {t:g} %) though the camera "
                             "JPEG shows shapes there: lift it locally"),
}
# differences from the camera JPEG that a deliberate look makes on purpose: measured, but no
# warning on a crafted finish (a flat result and real damage still are)
LOOK_CHECKS = {"colour_loss_pct", "darker_by", "colour_gain_pct", "went_black_pct"}
LOWER_LIMITS = {"mask_coverage_pct"}


def _small(img: np.ndarray, side: int = ANALYSIS_SIDE) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return np.asarray(img, np.float32)
    return cv2.resize(np.asarray(img, np.float32), (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA)


def _r(v: float, nd: int = 3) -> float:
    return round(float(v), nd)


def tone_metrics(display: np.ndarray, parent: np.ndarray | None = None) -> dict[str, Any]:
    """Tone of an sRGB display image (0..1, H x W x 3): luminance percentiles, clipped
    highlights/shadows (% of pixels with any channel at the end), mean saturation and,
    with `parent`, the change of each."""
    d = _small(np.clip(display, 0, 1))
    y = 0.2126 * d[..., 0] + 0.7152 * d[..., 1] + 0.0722 * d[..., 2]
    p1, p50, p99 = np.percentile(y, [1, 50, 99])
    hi, lo = d.max(axis=-1), d.min(axis=-1)
    m = {"p1": _r(p1), "p50": _r(p50), "p99": _r(p99),
         "highlights_clipped_pct": _r(100 * np.mean(hi >= 0.999), 2),
         "shadows_clipped_pct": _r(100 * np.mean(hi <= 0.002), 2),
         "saturation": _r(np.mean((hi - lo) / np.maximum(hi, 1e-6)))}
    if parent is not None:
        ref = tone_metrics(parent)
        m["delta"] = {k: _r(m[k] - ref[k]) for k in ("p50", "p99", "highlights_clipped_pct",
                                                     "saturation")}
    return m


PAPER = 0.975  # display luma from where a patch reads as bare paper, also with a light tint
TINT = 0.90  # and its darkest channel: below this it is a colour (a lamp, a sunset), not white
HAD_TONE = 0.95  # below this the photo itself was not white there
PATCH_MOST = 0.05  # of the frame: a larger white area is a look (a white sky), not a hole
AIR = 0.93  # luma round a hole at most: white among nearly white air is that look too


def blown_patch_metrics(display: np.ndarray, start: np.ndarray) -> dict[str, Any]:
    """The largest patch that is flat white in `display` though `start` (the photo before the
    edit, same framing) has tone there: its share of the frame in % and its middle (x, y),
    0..1. The eye sees one white hole long before 1 % of the frame is clipped. White the photo
    had, a scene that is bright but keeps tone, scattered glints, and a sky or scene graded to
    white as a whole do not count; `highlights_clipped_pct` still sees what is clipped."""
    import cv2

    d = _small(np.clip(display, 0, 1))
    s = cv2.resize(np.clip(np.asarray(start, np.float32), 0, 1), (d.shape[1], d.shape[0]),
                   interpolation=cv2.INTER_AREA)
    luma = np.array([0.2126, 0.7152, 0.0722], np.float32)
    white = ((d @ luma >= PAPER) & (d.min(axis=-1) >= TINT)
             & (s @ luma < HAD_TONE)).astype(np.uint8)
    k = max(3, round(0.006 * max(d.shape[:2])) | 1)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, mid = cv2.connectedComponentsWithStats(white)
    y = d @ luma
    for i in sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA]):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area > PATCH_MOST * white.size:
            continue
        away = cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 5)
        r = max(4.0, float(np.sqrt(area / np.pi)))
        if float(np.median(y[(away > 0.5 * r) & (away <= 1.5 * r)])) > AIR:
            continue
        return {"blown_patch_pct": _r(100 * area / white.size, 2),
                "blown_patch_at": [_r((mid[i][0] + 0.5) / d.shape[1]),
                                   _r((mid[i][1] + 0.5) / d.shape[0])]}
    return {"blown_patch_pct": 0.0}


def region_metrics(display: np.ndarray, sky: np.ndarray) -> dict[str, Any]:
    """Sky and ground separately: mean L, colour cast (a*, b*) and noise (robust sigma of
    the high-pass luminance). sky: 0..1 mask at any size."""
    import cv2

    from lumora.core.color import rgb_to_lab, srgb_to_work
    from lumora.core.image import srgb_to_linear

    d = _small(np.clip(display, 0, 1))
    m = cv2.resize(np.asarray(sky, np.float32), (d.shape[1], d.shape[0]),
                   interpolation=cv2.INTER_AREA) > 0.5
    lab = rgb_to_lab(srgb_to_work(srgb_to_linear(d).astype(np.float32)))
    y = lab[..., 0]
    hp = y - cv2.GaussianBlur(y, (0, 0), 1.5)
    out: dict[str, Any] = {}
    for name, sel in (("sky", m), ("ground", ~m)):
        if sel.mean() < 0.02:
            continue
        hi = d.max(axis=-1)[sel]
        e = hp[sel]
        out[name] = {"L": _r(lab[..., 0][sel].mean(), 1), "a": _r(lab[..., 1][sel].mean(), 1),
                     "b": _r(lab[..., 2][sel].mean(), 1),
                     "noise": _r(1.4826 * np.median(np.abs(e - np.median(e))), 2)}
        if name == "sky":
            out["sky_highlights_clipped_pct"] = _r(100 * np.mean(hi >= 0.999), 2)
    return out


def bird_checks(display: np.ndarray, masks: dict[str, np.ndarray], geometry) -> dict[str, Any]:
    """Blown feathers of a rendered state: % of the bird. masks belong to the source frame."""
    import cv2

    from lumora.core.params import GeometryParams
    from lumora.single.lens import apply_geometry

    if "bird" not in masks:
        return {}
    m = _small(masks["bird"], 1024)
    if geometry != GeometryParams():
        rgb = np.repeat(np.ascontiguousarray(m)[..., None], 3, axis=2)
        m = np.ascontiguousarray(apply_geometry(rgb, geometry)[..., 0])
    d = _small(np.clip(display, 0, 1))
    on = cv2.resize(m, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA) > 0.5
    if on.sum() < 50:
        return {}
    return {"feathers_clipped_pct": _r(100 * np.mean(d.max(axis=-1)[on] >= 0.995), 2)}


def star_metrics(img: np.ndarray, frames_ref: np.ndarray | None = None,
                 mask: np.ndarray | None = None) -> dict[str, Any]:
    """Star FWHM and elongation of a (stacked) night image; with `frames_ref` (e.g. the
    reference frame) also how much wider the stars got."""
    import cv2

    from lumora.multi.astro_stack import star_quality

    s = _small(img)
    mk = None
    if mask is not None:
        mk = cv2.resize(np.asarray(mask, np.float32), (s.shape[1], s.shape[0]),
                        interpolation=cv2.INTER_AREA)
    q = star_quality(s, mk)
    m = {"stars": q["stars"], "fwhm_px": q["fwhm_px"], "star_elongation": q["elongation"]}
    if frames_ref is not None and q["fwhm_px"] > 0:
        r = star_quality(_small(frames_ref), mk)
        if r["fwhm_px"] > 0:
            m["fwhm_growth"] = _r(q["fwhm_px"] / r["fwhm_px"])
    return m


def alignment_residual(ref: np.ndarray, frames: list[np.ndarray]) -> float:
    """Largest remaining shift (px, at full size) of aligned frames against `ref`, by phase
    correlation on the luminance of small copies."""
    import cv2

    from lumora.core.color import luminance

    h, w = ref.shape[:2]
    scale = max(h, w) / max(_small(ref).shape[:2])
    a = luminance(_small(ref)).astype(np.float64)
    if np.ptp(a) < 1e-7:
        return 0.0
    worst = 0.0
    for f in frames:
        b = luminance(_small(f)).astype(np.float64)
        if np.ptp(b) < 1e-7:
            continue
        (dx, dy), response = cv2.phaseCorrelate(a, b)
        if response <= 0 or not np.isfinite(dx + dy):
            continue
        worst = max(worst, float(np.hypot(dx, dy)) * scale)
    return _r(worst, 2)


def geometry_metrics(display: np.ndarray, rotate_deg: float = 0.0,
                     crop: tuple[float, float, float, float] | None = None,
                     size: tuple[int, int] | None = None,
                     perspective: tuple[float, float] = (0.0, 0.0),
                     level: dict[str, Any] | None = None) -> dict[str, Any]:
    """Remaining horizon tilt of a (rotated, cropped) result, when a horizon is found with
    some confidence, and the share of the source frame lost to rotate + perspective + crop.
    size: (h, w) of the source before geometry (default: the display's).
    level: `estimate_level` of the photo itself, what framing decides from. The tilt left is
    then what the rotation did not correct, whatever grading did to the lines since."""

    from lumora.single.level import estimate_level

    m: dict[str, Any] = {}
    d = np.asarray(display, np.float32)
    dh, dw = d.shape[:2]
    known = level is not None and not any(perspective)
    lv = level if known else estimate_level(d, max_side=min(ANALYSIS_SIDE, max(dh, dw)))
    if lv["source"] is not None and lv["confidence"] >= 0.3:
        m["tilt_deg"] = _r(abs(lv["rotate_deg"] - (rotate_deg if known else 0.0)), 2)
    h, w = size or display.shape[:2]
    keep = 1.0
    if rotate_deg or any(perspective):
        import cv2

        from lumora.core.params import GeometryParams
        from lumora.single.lens import geometry_matrix, map_points

        geo = GeometryParams(rotate_deg=rotate_deg, perspective_v=perspective[0],
                             perspective_h=perspective[1])
        frame = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
        shown = map_points(np.linalg.inv(geometry_matrix(geo, w, h)), frame)
        keep *= min(1.0, float(cv2.contourArea(shown.astype(np.float32)))
                    / max((w - 1) * (h - 1), 1))
    if crop is not None:
        keep *= max(0.0, min(1.0, crop[2])) * max(0.0, min(1.0, crop[3]))
    if keep < 1.0:
        m["frame_lost_pct"] = _r(100 * (1 - keep), 1)
    return m


def mask_metrics(mask: np.ndarray) -> dict[str, Any]:
    """Coverage, edge length per area, confidence (mean |p - 0.5| * 2) and the share of
    pixels in the uncertain band 0.2..0.8."""
    import cv2

    m = np.clip(_small(np.asarray(mask, np.float32)), 0, 1)
    hard = (m > 0.5).astype(np.uint8)
    cov = float(hard.mean())
    edge = cv2.morphologyEx(hard, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return {"mask_coverage_pct": _r(100 * cov, 1),
            "mask_edge_ratio": _r(edge.sum() / max(hard.sum(), 1)),
            "mask_confidence": _r(np.mean(np.abs(m - 0.5)) * 2),
            "mask_uncertain_pct": _r(100 * np.mean((m > 0.2) & (m < 0.8)), 1)}


def _colourfulness(d: np.ndarray) -> float:
    """Hasler and Suesstrunk colourfulness of an sRGB display image."""
    rg = d[..., 0] - d[..., 1]
    yb = 0.5 * (d[..., 0] + d[..., 1]) - d[..., 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


CAMERA_CLIP = 0.98  # a display value the camera rendering counts as burnt-out white


def camera_metrics(display: np.ndarray, camera: np.ndarray, raw: bool = False,
                   subject: np.ndarray | None = None) -> dict[str, Any]:
    """How an edit compares with the camera's own rendering (both sRGB display, 0..1, any
    size): contrast (spread of display luminance) and colourfulness lost, in %, how much
    darker the middle tone got, highlights clipped beyond what the camera clipped and, for
    a JPEG (`raw` False), how much of the camera's burnt-out white was pulled down to grey.
    Positive = worse than the camera. The other way round, colour gained and the share of
    the picture that lost its shapes to black: edits that start from a good picture more
    often go too far than not far enough (landscape retest, 2026-12-22).

    Real-photo review (2026-12-21): four of five portrait edits ended flatter, greyer or
    darker than the camera JPEG without any check noticing. Round 2 (2026-12-22): a white
    sky the camera clipped is the photo's style, not a fault, and recovering it lowered
    the frame's spread; so contrast, colour and middle tone are compared where the camera
    did not clip, when both images are the same frame. A deliberate moody look may trip
    these; they only ask the AI to look at both.

    `subject` (0..1, the source frame's person mask): round 3 found the background darkening
    the portrait guide asks for flagged as darker than the camera. With a subject covering
    2-90 % of a same-shaped frame, darker_by is the subject's middle tone and
    background_darker_by the rest's (no threshold)."""
    d = _small(np.clip(display, 0, 1), 256)
    c0d = _small(np.clip(camera, 0, 1), 256)
    same = abs(d.shape[0] / d.shape[1] - c0d.shape[0] / c0d.shape[1]) < 0.01
    out: dict[str, Any] = {}
    keep = None
    if same:
        import cv2

        d = cv2.resize(d, (c0d.shape[1], c0d.shape[0]), interpolation=cv2.INTER_AREA)
        burnt = c0d.min(axis=-1) >= CAMERA_CLIP
        hi, hi0 = d.max(axis=-1) >= 0.999, c0d.max(axis=-1) >= 0.999
        out["added_clipped_pct"] = _r(100 * max(0.0, float(hi.mean() - hi0.mean())), 2)
        if not raw:
            yd = 0.2126 * d[..., 0] + 0.7152 * d[..., 1] + 0.0722 * d[..., 2]
            out["greyed_white_pct"] = _r(100 * float((burnt & (yd < 0.9)).mean()), 2)
        if (~burnt).mean() > 0.2:
            keep = ~burnt

    def lum(img: np.ndarray) -> np.ndarray:
        return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    def stats(img: np.ndarray) -> tuple[float, float, float, float]:
        px = img[keep] if keep is not None else img.reshape(-1, 3)
        y = lum(px)
        return float(y.std()), _colourfulness(px[:, None]), float(np.median(y)), \
            float(y.mean())

    c, k, m, mean = stats(d)
    c0, k0, m0, mean0 = stats(c0d)
    y, y0 = lum(d), lum(c0d)
    # pixel by pixel; by shares when the edit was cropped
    if y.shape == y0.shape:
        black = float(((y0 > 0.04) & (y < 0.03) & (y < 0.5 * y0)).mean())
    else:
        black = float((y < 0.025).mean() - (y0 < 0.04).mean())
    # a darker picture has less contrast and colour in numbers without being flat or grey
    dim = min(1.0, max(mean / max(mean0, 1e-6), 0.4))
    k_raw0 = k0
    c0, k0 = c0 * dim, k0 * dim
    if same and subject is not None:
        import cv2

        sub = cv2.resize(np.asarray(subject, np.float32), (c0d.shape[1], c0d.shape[0]),
                         interpolation=cv2.INTER_AREA) > 0.5
        if 0.02 < sub.mean() < 0.9:

            def mid(img: np.ndarray, where: np.ndarray) -> float:
                px = img[where & keep] if keep is not None and (where & keep).sum() > 20 \
                    else img[where]
                return float(np.median(lum(px)))

            m0, m = mid(c0d, sub), mid(d, sub)
            out["background_darker_by"] = _r(mid(c0d, ~sub) - mid(d, ~sub))
    return {"contrast_loss_pct": _r(100 * (1 - c / max(c0, 1e-6)), 1),
            "colour_loss_pct": _r(100 * (1 - k / max(k0, 1e-6)), 1),
            "darker_by": _r(m0 - m),
            # a nearly grey photo gains a lot in % from very little
            "colour_gain_pct": _r(100 * max(0.0, (k - k_raw0) / max(k_raw0, 0.08)), 1),
            "went_black_pct": _r(100 * max(0.0, black), 1), **out}


def _walk(metrics: dict[str, Any]):
    for k, v in metrics.items():
        if isinstance(v, dict) and k != "delta":
            yield from _walk(v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield k, float(v)


def run_check(name: str, value: float) -> str | None:
    """The warning for one metric, or None when it is within its limit."""
    if name not in THRESHOLDS:
        return None
    limit, msg = THRESHOLDS[name]
    past = value < limit if name in LOWER_LIMITS else value > limit
    return msg.format(v=value, t=limit) if past else None


def run_checks(metrics: dict[str, Any], skip: set[str] | frozenset[str] = frozenset()
               ) -> list[str]:
    """One-line warnings for every metric past its threshold (in THRESHOLDS order). With a
    comparison to the camera, clipping is judged by what the edit adds to the camera's."""
    seen = dict(_walk(metrics))
    if "added_clipped_pct" in seen:
        seen.pop("highlights_clipped_pct", None)
    if "colour_gain_pct" in seen and "colour_gain_pct" not in skip \
            and run_check("colour_gain_pct", seen["colour_gain_pct"]):
        seen.pop("colour_push_pct", None)  # the same fault, said once
    found = (run_check(name, seen[name]) for name in THRESHOLDS
             if name in seen and name not in skip)
    return [f for f in found if f]


def measure(skip: set[str] | frozenset[str] = frozenset(), **parts: dict[str, Any]
            ) -> dict[str, Any]:
    """{"metrics": {part: {...}}, "checks": [...]} from named metric groups (empty groups
    are left out); no warnings for the metrics in `skip`."""
    metrics = {k: v for k, v in parts.items() if v}
    return {"metrics": metrics, "checks": run_checks(metrics, skip)}


# Scope observers to a single executing tool. Camera previews and concurrent
# requests must not be measured or retain references to high-resolution frames.
_merge_report: ContextVar[dict | None] = ContextVar("merge_report", default=None)


@contextmanager
def capture_merge():
    report = {}
    token = _merge_report.set(report)
    try:
        yield report
    finally:
        _merge_report.reset(token)


def observe_stack(frames, ref, *, hdr=False, exposures=None):
    report = _merge_report.get()
    if report is None:
        return
    if ref is None:
        from lumora.multi.hdr import _resolve

        exposures, ref = _resolve(frames, exposures, None)
    small = [_small(f) for f in frames]
    ratio = max(frames[ref].shape[:2]) / max(small[ref].shape[:2])
    others = [f for i, f in enumerate(small) if i != ref]
    if others:
        report["alignment_residual_px"] = _r(alignment_residual(small[ref], others) * ratio, 2)
    if hdr:
        from lumora.multi.hdr import ghost_masks

        masks = ghost_masks(small, exposures, ref)
        report["ghost_area_pct"] = _r(100 * (np.maximum.reduce(masks) > .5).mean(), 1)


def seam_metrics(images, corners, masks, seams):
    """Mean absolute linear luminance disagreement along the selected graph cuts."""
    import cv2

    from lumora.core.color import luminance

    total = count = 0
    kernel = np.ones((3, 3), np.uint8)
    edges = [cv2.dilate(s, kernel) for s in seams]
    for i, (x, y) in enumerate(corners):
        for j, (u, v) in enumerate(corners[:i]):
            x0, y0 = max(x, u), max(y, v)
            x1 = min(x + masks[i].shape[1], u + masks[j].shape[1])
            y1 = min(y + masks[i].shape[0], v + masks[j].shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            a = np.s_[y0-y:y1-y, x0-x:x1-x]
            b = np.s_[y0-v:y1-v, x0-u:x1-u]
            band = (edges[i][a] & edges[j][b] & masks[i][a] & masks[j][b]) > 0
            if band.any():
                diff = luminance(images[i][a][band]) - luminance(images[j][b][band])
                total += float(np.abs(diff).sum(dtype=np.float64))
                count += int(band.sum())
    return {"seam_cost": _r(total / count, 4)} if count else {}


def observe_seams(images, corners, masks, seams):
    report = _merge_report.get()
    if report is not None:
        report.update(seam_metrics(images, corners, masks, seams))


def mask_report(masks):
    """Check every mask. Keep the most uncertain examples within the text budget."""
    import json

    rows = {}
    warnings = []
    for name, mask in masks.items():
        metrics = mask_metrics(mask)
        rows[name] = metrics
        warnings.extend(f"{name}: {msg}" for msg in run_checks(metrics))
    shown = {}
    for name in sorted(rows, key=lambda k: -rows[k]["mask_uncertain_pct"]):
        if len(json.dumps({**shown, name: rows[name]})) > 540:
            break
        shown[name] = rows[name]
    result = {"masks": shown}
    if len(shown) < len(rows):
        result["mask_count"] = len(rows)
    return {"metrics": result, "checks": warnings}
