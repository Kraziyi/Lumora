"""Portrait tonal measurements (issue #153): what a retoucher reads off a portrait before
shaping it, as numbers for the AI and the rule checks. Measures only.

    m = measure_portrait_tone(img, masks)   # None without "face" and "skin" masks

- skin_zone p5/p50/p95: skin luminance in Zone System units (zone V = 18 % grey, one zone
  per stop);
- lighting_ratio_ev / key_side: lit vs shadow half of the face (split along the face's own
  axis), in stops, and which image side the key light is on;
- skin_clipped_pct / largest_hotspot_pct_of_face: shine (clipped pixels on the face, not
  counting eyes, brows and teeth);
- skin_unevenness_ev (mid-frequency blotches, what dodge & burn evens) and skin_texture_ev
  (fine detail such as pores, which retouching should keep), both scaled to the face so a
  preview and the full image agree;
- skin_roughness: how many times rougher the roughest skin is than the typical (the local
  level of texture finer than 1 % of the face, 95th percentile over median; about 3.4
  on a bumpy, sunlit real face, under 2.5 once refined), what skin_refine evens;
- skin_regions: per region (forehead, cheekbones, nose, jaw, under_eyes, smile_lines,
  brow_tail = skin by the brows, rest = skin in no region such as the temples) its
  roughness (its roughest tenth against the whole face's; 1 = as the face, above 1.3 rough,
  worth refining) and its share of the face;
- separation_ev: skin vs. the background away from the face;
- skin_colour (issue #136): median CIELAB hue angle, chroma and lightness of the skin and
  which way it leans ("green" or "magenta") when outside the usual skin hue range, as
  evidence for white balance and grading.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from lumora.core.color import luminance
from lumora.core.io import to_display

CLIP = 0.995
SKIN_HUE_RANGE = (35.0, 72.0)  # CIELAB hue angle of skin across skin types, D65
SKIN_SAMPLE_HUES = (340.0, 110.0)  # hues sampled as skin at all (wraps through 0)
SKIN_CLIPPED_WARN_PCT = 0.5
ZONE_RANGE = (4.0, 7.5)


def _zone(y: np.ndarray) -> np.ndarray:
    return 5.0 + np.log2(np.maximum(y, 1e-6) / 0.18)


def _nblur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Blur of x inside mask m only (normalised convolution)."""
    num = cv2.GaussianBlur(x * m, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    den = cv2.GaussianBlur(m, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return num / np.maximum(den, 1e-6)


def _axis(face: np.ndarray) -> tuple[float, float, float, float]:
    """Centroid and unit vector across the face (pointing to the image right)."""
    mo = cv2.moments(face.astype(np.float32))
    cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
    a, b, c = mo["mu20"] / mo["m00"], mo["mu11"] / mo["m00"], mo["mu02"] / mo["m00"]
    theta = 0.5 * np.arctan2(2 * b, a - c)  # major axis (down the face)
    ux, uy = -np.sin(theta), np.cos(theta)  # minor axis: across the face
    if ux < 0:
        ux, uy = -ux, -uy
    return cx, cy, float(ux), float(uy)


def measure_skin(img: np.ndarray, skin: np.ndarray) -> dict[str, Any] | None:
    """Median colour of the skin (mask > 0.5) of linear working-space `img`."""
    from lumora.core.color import rgb_to_lab

    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    m = np.asarray(skin, np.float32)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    sel = m > 0.5
    if sel.sum() < 50:
        return None
    lab = rgb_to_lab(img[sel][None])[0]
    # Only plausible skin: not dark lenses, brows or hair in the mask, nor a burnt backlit
    # rim (real-photo round 2: sunglasses read as "leans magenta"). Middle lightness, some
    # chroma, a hue within a wide band around skin's (green and magenta leans still pass).
    L, ca, cb = lab[:, 0], lab[:, 1], lab[:, 2]
    lo, hi = np.percentile(L, [15, 90])
    hue_all = np.degrees(np.arctan2(cb, ca)) % 360
    ok = (L >= lo) & (L <= hi) & (np.hypot(ca, cb) >= 4) \
        & ((hue_all <= SKIN_SAMPLE_HUES[1]) | (hue_all >= SKIN_SAMPLE_HUES[0]))
    if ok.sum() >= 50:
        lab = lab[ok]
    a, b = float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))
    hue = float(np.degrees(np.arctan2(b, a))) % 360
    lean = None
    if hue > SKIN_HUE_RANGE[1] and hue < 200:
        lean = "green"
    elif hue < SKIN_HUE_RANGE[0] or hue >= 200:
        lean = "magenta"
    return {"hue_deg": round(hue, 1), "chroma": round(float(np.hypot(a, b)), 2),
            "lightness": round(float(np.median(lab[:, 0])), 1),
            "lab_ab": [round(a, 2), round(b, 2)], "lean": lean}


def measure_portrait_tone(img: np.ndarray, masks: dict[str, np.ndarray]
                          ) -> dict[str, Any] | None:
    if not masks or "face" not in masks or "skin" not in masks:
        return None
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]

    def get(k):
        m = masks.get(k)
        if m is None:
            return np.zeros((h, w), np.float32)
        m = np.asarray(m, np.float32)
        return m if m.shape == (h, w) else cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)

    face, skin = get("face") > 0.5, get("skin") > 0.5
    if face.sum() < 50 or skin.sum() < 50:
        return None
    y = luminance(img).astype(np.float32)
    fs = float(np.sqrt(face.sum()))
    zones = _zone(y[skin])
    p5, p50, p95 = np.percentile(zones, [5, 50, 95])

    cx, cy, ux, uy = _axis(face)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lx = (xx - cx) * ux + (yy - cy) * uy
    core = face & skin
    left, right = core & (lx < -0.1 * fs), core & (lx > 0.1 * fs)
    ratio = 0.0
    if left.sum() > 10 and right.sum() > 10:
        ratio = float(np.log2(np.median(y[left]) / max(float(np.median(y[right])), 1e-6)))
    key = "even" if abs(ratio) < 0.25 else ("left" if ratio > 0 else "right")

    features = np.maximum.reduce([get("eyes"), get("brows"), get("teeth")]) > 0.3
    region = face & ~features
    disp = to_display(img)
    clipped = (disp.max(axis=2) >= CLIP) & region
    clipped_pct = 100.0 * float(clipped.sum()) / max(float(region.sum()), 1.0)
    largest = 0
    if clipped.any():
        n, _, stats, _ = cv2.connectedComponentsWithStats(clipped.astype(np.uint8), 8)
        largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    hotspot_pct = 100.0 * largest / max(float(face.sum()), 1.0)

    ly = np.log2(np.maximum(y, 1e-6))
    regions: dict[str, dict[str, float]] = {}
    r = max(1, int(round(0.04 * fs)))
    inner = cv2.erode(skin.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    m = skin.astype(np.float32)
    fine = _nblur(ly, m, max(0.6, 0.02 * fs))
    coarse = _nblur(ly, m, max(1.5, 0.12 * fs))
    if inner.sum() > 20:
        uneven = float((fine - coarse)[inner].std())
        texture = float((ly - fine)[inner].std())
        # how unevenly rough the skin is: the roughest skin's fine-texture level (finer
        # than 1 % of the face) over the typical one (bumpy or rough patches beside smooth
        # skin), what skin_refine evens
        grain = ly - _nblur(ly, m, max(0.6, 0.01 * fs))
        local = np.sqrt(np.maximum(_nblur(grain * grain, m, max(1.0, 0.03 * fs)), 0))[inner]
        typical = max(float(np.median(local)), 1e-6)
        roughness = float(np.percentile(local, 95) / typical)
        # per region, without the lines that belong to the face (lashes, the folds' and
        # the lids' creases, stray hairs) and the skin right by the eyes: they are not
        # rough skin, and counting them would have the lower lids smoothed hardest
        lines = _feature_lines(ly, fs)
        eyes = get("eyes") > 0.3
        if eyes.any():
            k = 2 * max(1, round(0.03 * fs)) + 1
            lines |= cv2.dilate(eyes.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        mm = m * ~lines
        clean = np.sqrt(np.maximum(_nblur(grain * grain * mm, np.maximum(mm, 1e-6),
                                          max(1.0, 0.03 * fs)), 0))
        full = np.where(inner, clean, 0).astype(np.float32)
        area = {name: get(name) > 0.5 for name in SKIN_REGIONS}
        named = np.logical_or.reduce(list(area.values()))
        brows = get("brows") > 0.3
        if brows.any():
            k = 2 * max(1, round(0.06 * fs)) + 1
            near = cv2.dilate(brows.astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
            area["brow_tail"] = near & ~brows & ~named
            named |= area["brow_tail"]
        area["rest"] = ~named  # temples, beside the ears
        # the face's own skin only (the neck and hands are no region), and the roughest
        # tenth of each region against the face's: a median hides a small rough patch
        # (9369's temple read below 1)
        on_face = inner & ~lines & face
        top = max(float(np.percentile(full[on_face], REGION_TOP)), 1e-6) \
            if on_face.sum() > 20 else 1.0
        for name, where in area.items():  # where the skin is rough, for skin_refine_regions
            sel = on_face & where
            if sel.sum() > 20:
                rough = float(np.percentile(full[sel], REGION_TOP)) / top
                regions[name] = {"roughness": round(rough, 2),
                                 "pct_of_face": round(100 * float(sel.sum()) / float(face.sum()),
                                                      1)}
    else:
        uneven = texture = 0.0
        roughness = 1.0

    near = cv2.dilate((face | skin).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                (2 * int(0.3 * fs) + 1,) * 2)) > 0
    bg = ~near
    separation = 0.0
    if bg.sum() > 20:
        separation = float(np.log2(np.median(y[skin]) / max(float(np.median(y[bg])), 1e-6)))

    colour = measure_skin(img, skin.astype(np.float32))
    warnings = []
    if colour and colour["lean"]:
        warnings.append(f"skin leans {colour['lean']} (hue {colour['hue_deg']:.0f} degrees, "
                        f"usual {SKIN_HUE_RANGE[0]:g}-{SKIN_HUE_RANGE[1]:g}): check white "
                        "balance / tint")
    if clipped_pct > SKIN_CLIPPED_WARN_PCT:
        warnings.append(f"{clipped_pct:.1f}% of the face is clipped (shine)")
    if not ZONE_RANGE[0] <= p50 <= ZONE_RANGE[1]:
        warnings.append(f"skin sits at zone {p50:.1f}, outside {ZONE_RANGE[0]:g}-"
                        f"{ZONE_RANGE[1]:g}")
    return {
        "faces_area_pct": round(100.0 * float(face.sum()) / (h * w), 2),
        "skin_zone": {"p5": round(float(p5), 2), "p50": round(float(p50), 2),
                      "p95": round(float(p95), 2)},
        "lighting_ratio_ev": round(abs(ratio), 3),
        "key_side": key,
        "skin_clipped_pct": round(clipped_pct, 2),
        "largest_hotspot_pct_of_face": round(hotspot_pct, 2),
        "skin_unevenness_ev": round(uneven, 4),
        "skin_texture_ev": round(texture, 4),
        "skin_roughness": round(roughness, 4),
        "skin_regions": regions,
        "separation_ev": round(separation, 3),
        "skin_colour": colour,
        "warnings": warnings,
    }


def _feature_lines(ly: np.ndarray, fs: float) -> np.ndarray:
    """Thin or crease-like dark lines (lashes, lid and fold creases, hairs), dilated."""
    from lumora.single.stray_hair import _hessian_line

    out = np.zeros(ly.shape, bool)
    for sig in (max(0.8, 0.0015 * fs), max(1.2, 0.005 * fs)):
        strength, sign = _hessian_line(ly.astype(np.float32), sig)
        out |= (strength > LINE_STRENGTH) & (sign > 0)
    return cv2.dilate(out.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


LINE_STRENGTH = 0.25  # scale-normalised (log2): a lash, a crease
REGION_TOP = 90  # skin_regions: the percentile of local roughness each region reports
SKIN_REGIONS = ("forehead", "cheekbones", "nose", "jaw", "under_eyes", "smile_lines")
FEATURE_REGIONS = ("eyes", "brows", "nose", "lips")
DETAIL_BAND = (0.004, 0.02)  # of the face size: features' edges, creases, fine modelling
MODELLING_BAND = (0.02, 0.1)  # ... the light and shade that shape the face
FADED_ON_PURPOSE = ("smile_lines", "under_eyes")
MARK_BAND = (0.008, 0.05)  # of the face size: a blemish-sized spot
MARK_STEP = 0.12  # log2 more contrast there than the photo has
MARK_OVER = 1.5  # ... and this many times the photo's own
MARK_MAX = 0.12  # of the face size: wider is a change of light, not a mark


EDGE_SIGMA = 0.006  # of the face size: pores blur away, an edge of the face stays
EDGE_TOP = 92  # percentile of the face's steepness: an edge
EDGE_LINE = 0.6  # coherence (0 a blob, 1 a straight line) of the gradients round it
EDGE_AROUND = 0.02  # of the face size: how far round the coherence is taken
EDGE_INSET = 0.04  # ... the face's own outline (against the hair, the backdrop) left out


def _edge_strength(y: np.ndarray, sig: float) -> np.ndarray:
    b = cv2.GaussianBlur(y, (0, 0), sig)
    return np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1,
                                                                       ksize=3)) / 8


def _skin_edges(y: np.ndarray, face: np.ndarray, fs: float, get, masks
                ) -> tuple[np.ndarray, float] | None:
    """The face's line-like steep edges of light on its skin, inside its outline and off
    the eyes, brows and lips: where a smoothing shows first as lost form."""
    sig = max(0.8, EDGE_SIGMA * fs)
    b = cv2.GaussianBlur(y, (0, 0), sig)
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    s_ = max(1.0, EDGE_AROUND * fs)
    jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), s_) for v in (gx * gx, gy * gy, gx * gy))
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-12)
    k = max(3, int(round(EDGE_INSET * fs)) | 1)
    inside = cv2.erode(face.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (k, k))) > 0
    if "skin" in masks:  # on the skin: eyes, brows and lips are checked on their own
        inside &= cv2.erode((get("skin") > 0.5).astype(np.uint8),
                            np.ones((k, k), np.uint8)) > 0
    # ... and off the folds and lower lids: fading them is what smile_lines / under_eye
    # are for, and under-eye glitter is no edge (9477: 28 % of the edges lay there)
    for name in ("eyes", "brows", "lips", "hair", *FADED_ON_PURPOSE):
        if name in masks:
            inside &= cv2.dilate((get(name) > 0.3).astype(np.uint8),
                                 np.ones((k, k), np.uint8)) == 0
    if inside.sum() < 50:
        return None
    mag = np.hypot(gx, gy)
    sel = inside & (mag >= np.percentile(mag[inside], EDGE_TOP)) & (coh > EDGE_LINE)
    return (sel, sig) if sel.sum() >= 20 else None


def portrait_kept(before: np.ndarray, after: np.ndarray, masks: dict[str, np.ndarray],
                  rebuilt: Sequence[tuple[float, float, float]] = ()) -> dict[str, Any]:
    """How much of the features' definition and of the face's modelling `after` keeps
    against `before` (yi 2026-12-28: refined skin ran the features together; roughness
    alone rewards over-smoothing). Per region: the light's contrast in DETAIL_BAND round
    the eyes, brows, nose and lips, and in MODELLING_BAND over the face, after / before;
    the worst loss in percent. {} without a face. `rebuilt` (x, y, radius as a fraction of
    the width) are skin_rebuild areas: made again on purpose, so no added marks there."""
    if not masks or "face" not in masks:
        return {}
    b = np.asarray(before, np.float32)
    h, w = b.shape[:2]

    def get(k):
        m = np.asarray(masks[k], np.float32)
        return m if m.shape == (h, w) else cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    face = get("face") > 0.5
    if face.sum() < 50:
        return {}
    fs = float(np.sqrt(face.sum()))
    y0 = np.log2(np.maximum(luminance(b), 1e-6))
    y1 = np.log2(np.maximum(luminance(np.asarray(after, np.float32)), 1e-6))

    def band(y, lo, hi):
        return (cv2.GaussianBlur(y, (0, 0), max(0.5, lo * fs))
                - cv2.GaussianBlur(y, (0, 0), max(1.0, hi * fs)))
    near = max(1, round(0.04 * fs))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near + 1,) * 2)
    out: dict[str, Any] = {"detail": {}, "modelling": {}}
    d0, d1 = band(y0, *DETAIL_BAND), band(y1, *DETAIL_BAND)
    for name in FEATURE_REGIONS:
        if name not in masks:
            continue
        sel = (cv2.dilate((get(name) > 0.5).astype(np.uint8), kern) > 0) & face
        if sel.sum() > 20 and d0[sel].std() > 1e-4:
            out["detail"][name] = round(float(d1[sel].std() / d0[sel].std()), 3)
    # the skin's own edges (the nose's ridge and wing, a cheekbone's or the jaw's line of
    # shade): line-like, among the face's steepest light; with no nose mask (no face
    # found, masks drawn by hand: 9477) they were not checked, and their loss is what
    # yi saw first (2026-12-29: "the nose's light, shade and edges are gone")
    g = _skin_edges(y0, face, fs, get, masks)
    if g is not None:
        sel, sig = g
        e0, e1 = _edge_strength(y0, sig), _edge_strength(y1, sig)
        if float(e0[sel].mean()) > 1e-4:
            kept = float(e1[sel].mean() / e0[sel].mean())
            out["edges_kept"] = round(kept, 3)
            out["edges_lost_pct"] = round(100 * max(0.0, 1 - kept), 1)
    m0, m1 = band(y0, *MODELLING_BAND), band(y1, *MODELLING_BAND)
    for name in ("face", *SKIN_REGIONS):
        if name not in masks:
            continue
        sel = (get(name) > 0.5) & face
        if sel.sum() > 20 and m0[sel].std() > 1e-4:
            out["modelling"][name] = round(float(m1[sel].std() / m0[sel].std()), 3)
    out["detail_lost_pct"] = round(100 * max([0.0, *(1 - v for v in out["detail"].values())]),
                                   1)
    # folds and dark circles are what smile_lines / under_eye are asked to fade: their
    # regions are listed, but their loss is the edit, not damage
    shaping = [v for k, v in out["modelling"].items() if k not in FADED_ON_PURPOSE]
    out["modelling_lost_pct"] = round(100 * max([0.0, *(1 - v for v in shaping)]), 1)
    # marks the retouch made (yi 2026-12-29, 9362: a dark oval on the nose wing, the
    # original clean there): compact spots of a blemish's size on the skin, much
    # stronger than in the photo; a heal, an even lift and features are not marks
    s0, s1 = band(y0, *MARK_BAND), band(y1, *MARK_BAND)
    skin = face & ((get("skin") > 0.5) if "skin" in masks else True)
    feat = np.zeros((h, w), np.uint8)
    for name in ("eyes", "brows", "lips"):
        if name in masks:
            feat |= (get(name) > 0.3).astype(np.uint8)
    skin &= cv2.dilate(feat, kern) == 0
    # a rebuilt cluster differs from the photo bump by bump: that is the edit (9369, the
    # claw rebuild flagged as a mark on the Mac)
    for x, y, r in rebuilt:
        cv2.circle(skin.view(np.uint8), (round(x * w), round(y * h)),
                   max(1, round(r * w)), 0, -1)
    made = (np.abs(s1 - s0) > MARK_STEP) & (np.abs(s1) > MARK_OVER * np.abs(s0)) & skin
    n, lab, st, cen = cv2.connectedComponentsWithStats(made.astype(np.uint8), 8)
    at = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 3:
            continue
        if max(st[i, 2], st[i, 3]) > MARK_MAX * fs:
            continue  # broad: light, not a mark
        at.append([round(float(cen[i][0]) / w, 4), round(float(cen[i][1]) / h, 4)])
    out["added_marks"] = len(at)
    out["added_at"] = at[:8]
    return out
