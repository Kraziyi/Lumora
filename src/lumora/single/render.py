"""Apply EditParams to a linear image. NumPy/OpenCV with optional torch tiles.

This is the only place tonal/colour parameters touch pixels. Pipeline order (scene-referred
linear light until the display-space steps):

  0. repairs                   healing, ground, motion blur of the subject, the results of
                              an AI's own scripts
  1. lens corrections          distortion, lateral CA, lens vignetting
  2. white balance             absolute temperature/tint relative to as-shot
  3. exposure, base look       base look = camera-profile-like curve for RAW files
  4. noise reduction           before anything that amplifies noise
  5. presence                  dehaze, clarity, texture
     (star separation: with `stars.separate` the image is split into a starless and a star
      layer before clarity/texture; steps 5-10 grade the starless sky, the stars follow
      only the global tone and curve plus their own controls and are added back after 10)
  6. tone                      contrast, highlights, shadows, whites, blacks
  7. tone curve                point curves in display space
  8. colour                    temperature/tint nudge, saturation, vibrance
  9. HSL, colour grading
 10. local adjustments         parametric or named masks, then light shaping (sculpt,
                              rays, glow)
 11. film look / LUT
 12. sharpening
 13. geometry                  straighten, crop, flip
 14. effects                   post-crop vignette, grain

Large photos are rendered in tiles (`tile`, default 1024 px) so memory stays a small
multiple of the image: steps 1-12 run per tile on the tile plus a halo wide enough for
every spatial filter in the edit; whole-image quantities (dehaze airlight/transmission) come
from one analysis pass on a ~1 MP copy; gradients, vignettes and grain use whole-image
coordinates. Steps 13-14 then fill the output tile by tile. The result does not depend on
the tile size (tests/test_tiled_render.py).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from lumora.accel.render_context import RenderContext, context
from lumora.core.color import luminance
from lumora.core.params import EditParams, LocalAdjustment
from lumora.masks.render import grow_px, rasterize
from lumora.single.base import CALM_FIELD, apply_base, resolve_profile
from lumora.single.blend import (
    REGRAIN_HALO,
    apply_gradient_map,
    band_halo,
    band_limit,
    blend,
    regrain,
)
from lumora.single.cleanup import backdrop_halo, even_backdrop, whiten_sclera
from lumora.single.color import apply_color, apply_grading, apply_hsl, apply_white_balance
from lumora.single.defringe import defringe, defringe_halo
from lumora.single.detail import (
    apply_detail,
    apply_presence,
    dehaze,
    reduce_noise,
    sharpen,
    texture_radius,
)
from lumora.single.dodge_burn import apply_dodge_burn, micro_halo
from lumora.single.editorial import apply_editorial, apply_mono, shine_halo
from lumora.single.effects import apply_effects
from lumora.single.feathers import protect_feathers
from lumora.single.features import (
    brighten_eyes,
    soften_smile_lines,
    soften_under_eyes,
    whiten_teeth,
)
from lumora.single.filters import _REGION, AnalysisDone, Region, gaussian, region
from lumora.single.lens import apply_lens, lens_rect, warp_mask_for_lens
from lumora.single.light import apply_light, light_fields
from lumora.single.palette import apply_palette
from lumora.single.pore_refine import apply_pore_refine, pore_halo
from lumora.single.skin_colour import (
    apply_calibration,
    apply_selective_color,
    even_halo,
    even_skin_colour,
    protect_skin,
)
from lumora.single.skin_refine import apply_skin_refine, refine_halo
from lumora.single.stars import separate_stars, star_halo, star_noise
from lumora.single.tone import apply_curve, apply_tone, expose, exposed_white

__all__ = ["render", "render_global_color", "apply_tone", "apply_color"]


def current_white() -> float:
    reg = _REGION.get()
    return 1.0 if reg is None else reg.white


def white_level(img) -> float:
    """Luminance of the whitest part of a source frame: 1 for a photo, more for a merged
    HDR or a linear file that holds detail above white. `img`: an array or a tensor."""
    few = img[::4, ::4] if min(img.shape[:2]) > 64 else img
    few = few if isinstance(few, np.ndarray) else few.cpu().numpy()
    return max(1.0, float(np.percentile(luminance(few), 99.99)))


def late_white(p: EditParams, meta: dict[str, Any] | None, white: float) -> float:
    """Where white is after exposure and base look."""
    if resolve_profile(p.base, meta) != "linear":
        return 1.0
    return exposed_white(white, p.tone.exposure_ev)


def _resolve_mask(adj: LocalAdjustment, base: np.ndarray,
                  named: dict[str, np.ndarray] | None) -> np.ndarray | None:
    try:
        m = rasterize(adj.mask, base, named)
    except KeyError as e:
        warnings.warn(f"local adjustment skipped: {e}", stacklevel=3)
        return None
    if adj.feather_px > 0:
        m = gaussian(m, adj.feather_px)
    if adj.invert:
        m = 1.0 - m
    return np.clip(m * adj.amount, 0, 1)


def _apply_local(img: np.ndarray, adj: LocalAdjustment, key: str = "local",
                 backend=None) -> np.ndarray:
    out = apply_presence(img, adj.presence, key)
    if backend:
        out = backend.grade(out, adj, local=True)
    else:
        out = apply_tone(out, adj.tone, current_white())
        out = apply_curve(out, adj.curve)
        out = apply_color(out, adj.color)
    out = (backend.hsl(out, adj.hsl) if backend and not adj.hsl.is_identity()
           else apply_hsl(out, adj.hsl))
    out = apply_selective_color(out, adj.selective_color)
    return apply_detail(out, adj.detail)


def render_global_color(img: np.ndarray, params: EditParams,
                        meta: dict[str, Any] | None = None) -> np.ndarray:
    """Only the pointwise colour steps (no spatial filters, masks or geometry).

    Used to bake a look into a 3D LUT.
    """
    out = apply_white_balance(img, params.white_balance, meta)
    out = apply_calibration(out, params.calibration)
    white, ev = white_level(img) if img.ndim == 3 else 1.0, params.tone.exposure_ev
    out = expose(out, ev, white)
    # colours of a LUT have no neighbours to be calmed by
    out = apply_base(out, params.base.model_copy(update={"calm": 0.0}), meta,
                     exposed_white(white, ev))
    out = apply_tone(out, params.tone.model_copy(update={"exposure_ev": 0.0}),
                     late_white(params, meta, white))
    out = apply_curve(out, params.curve)
    out = apply_color(out, params.color)
    out = apply_hsl(out, params.hsl)
    out = apply_mono(out, params.mono)
    out = apply_grading(out, params.grading)
    out = apply_palette(out, params.palette)
    out = apply_gradient_map(out, params.gradient_map)
    out = apply_selective_color(out, params.selective_color)
    if params.film.stock or params.film.lut or params.film.look_film:
        from lumora.single.film import apply_film

        out = apply_film(out, params.film.model_copy(update={"halation": 0.0}))
    return np.maximum(out, 0).astype(np.float32, copy=False)


def repair_source(img: np.ndarray, p: EditParams, masks: dict[str, np.ndarray] | None
                  ) -> np.ndarray:
    """What is done to the source frame as a whole, before any correction: healing, cleaning
    the ground, taking the movement out of the subject, then what a script outside made."""
    if p.heal:
        from lumora.single.heal import heal

        img = heal(img, p.heal)
    if p.retouch.skin_rebuild:
        from lumora.single.skin_rebuild import rebuild_skin

        img = rebuild_skin(img, p.retouch.skin_rebuild, masks)
    g = p.ground
    if g.clean or g.debris:
        from lumora.masks.render import named_in, rasterize
        from lumora.single.ground import clean_ground

        missing = [k for k in named_in(g.mask) if k not in (masks or {})]
        if missing:
            warnings.warn(f"ground.clean skipped: no mask {missing[0]!r}", stacklevel=3)
        else:
            img = clean_ground(img, rasterize(g.mask, img, masks), g.clean, g.debris)
    d = p.deblur
    if d.amount and d.length:
        from lumora.single.deblur import deblur

        m = (masks or {}).get(d.mask)
        if m is None:
            warnings.warn(f"deblur skipped: no mask {d.mask!r}", stacklevel=3)
        else:
            img = deblur(img, m, d.length * max(img.shape[:2]), d.angle_deg, d.amount)
    if p.scripted:
        from lumora.single.scripted import apply_scripted

        img = apply_scripted(img, p.scripted, masks)
    return img


DEFAULT_TILE = 1024
ANALYSIS_PIXELS = 1.0e6


def _presence_halo(pr, diag: float) -> float:
    h = 0.0
    if pr.clarity:
        h += 2 * max(2, int(0.015 * diag)) + 2
    if pr.texture:
        fine = max(0.7, 0.0015 * diag)
        h += 2 * texture_radius(diag) + 4 * fine + 2 * (fine // 4) + 2
    return h


def _ceil(px: float) -> int:
    return int(np.ceil(px)) + (2 if px else 0)


def _denoise_px(d) -> float:
    px = 0.0
    if d.noise_luminance:
        px += 2 * (1 + round(3 * d.noise_luminance)) + 2
    if d.noise_color:
        px += 2 * (2 * (2 + round(6 * d.noise_color)) + 6)
    return px


def _sharpen_px(d) -> float:
    if not d.sharpen_amount:
        return 0.0
    return 3 * d.sharpen_radius + 2 + (6 if d.sharpen_masking else 0)


def _noise_halo(p: EditParams, h: int, w: int) -> int:
    return _ceil(_denoise_px(p.detail)) + defringe_halo(p.lens, h, w)


def _late_halo(p: EditParams, h: int, w: int,
               masks: dict[str, np.ndarray] | None = None) -> int:
    """Context needed by star separation, local adjustments, film and sharpening (after
    global presence)."""
    diag = float(np.hypot(h, w))
    px = float(star_halo(p.stars.fwhm_px)) if p.stars.separate else 0.0
    widest = 0.0  # every mask reads the picture from before the first local, so no sum
    for adj in p.local:
        px += _presence_halo(adj.presence, diag)
        px += _denoise_px(adj.detail) + _sharpen_px(adj.detail)
        if adj.band != "all":
            px += band_halo(adj.band_radius, diag)
        if adj.regrain:
            px += REGRAIN_HALO
        around = 3 * adj.feather_px + grow_px(adj.mask, w)
        for comp in getattr(adj.mask, "components", []):
            for st in getattr(comp.shape, "strokes", []) or []:
                sigma = st.feather * max(1.0, st.size * w) * 0.5
                around += 3 * sigma + 2 * (sigma // 4) + 2
        widest = max(widest, around)
    px += widest
    if p.film.softness > 0:
        from lumora.single.film import SOFT, photo_side

        px += int(np.ceil(4 * p.film.softness * SOFT * photo_side(h, w))) + 1
    if p.film.stock and p.film.halation > 0:
        from lumora.single.film import halation_px

        px += 4 * halation_px(h, w) + 8
    px += _sharpen_px(p.detail)
    if p.retouch.skin_color_evening > 0:
        px += even_halo(diag)
    if p.retouch.micro_dodge_burn > 0:
        px += micro_halo(masks, w)
    if p.retouch.skin_refine > 0:
        px += refine_halo(masks, w)
    if p.retouch.pore_refine > 0 or p.retouch.skin_grain > 0:
        px += max(pore_halo(masks, w), refine_halo(masks, w))
    if p.retouch.shine_reduction > 0:
        px += shine_halo(masks, w)
    px += backdrop_halo(p.backdrop, diag)
    if p.backdrop.amount > 0:
        px += grow_px(p.backdrop.mask, w)
    px += sum(grow_px(r.mask, w) for r in p.light.rays
              if r.strength and r.mask is not None)
    return _ceil(px)


def _calms(p: EditParams) -> bool:
    return p.base.profile == "camera" and p.base.calm > 0


def _needs_analysis(p: EditParams) -> bool:
    return (bool(p.presence.dehaze) or any(a.presence.dehaze for a in p.local)
            or p.retouch.skin_color_evening > 0 or p.retouch.micro_dodge_burn > 0
            or p.retouch.skin_refine > 0
            or p.retouch.under_eye > 0 or p.retouch.smile_lines > 0
            or p.backdrop.amount > 0 or not p.light.is_identity() or _calms(p))


def _early(img: np.ndarray, p: EditParams, meta: dict[str, Any] | None) -> np.ndarray:
    """Steps 2-5a: white balance, exposure, base look, noise reduction, dehaze."""
    out = apply_white_balance(img, p.white_balance, meta)
    out = apply_calibration(out, p.calibration)
    out = expose(out, p.tone.exposure_ev, current_white())
    out = apply_base(out, p.base, meta, exposed_white(current_white(), p.tone.exposure_ev))
    if p.detail.noise_luminance or p.detail.noise_color:
        out = reduce_noise(out, p.detail.noise_luminance, p.detail.noise_color)
    if p.presence.dehaze:
        out = dehaze(out, p.presence.dehaze)
    return out


def _star_tone(starless: np.ndarray, stars: np.ndarray, p: EditParams) -> np.ndarray:
    """The star layer after the global tone and curve and its own controls:
    T(starless + stars) - T(starless), so a tone-only edit renders as without separation."""
    tone = p.tone.model_copy(update={"exposure_ev": 0.0})
    white = current_white()
    with_stars = apply_curve(apply_tone(starless + stars, tone, white), p.curve)
    stars = with_stars - apply_curve(apply_tone(starless, tone, white), p.curve)
    sp = p.stars
    if sp.saturation:
        y = luminance(stars)[..., None]
        stars = y + (stars - y) * np.float32(1.0 + sp.saturation)
    gain = (2.0 ** sp.brightness) * (1.0 - sp.reduction)
    if gain != 1.0:
        stars = stars * np.float32(gain)
    return stars.astype(np.float32, copy=False)


def _late(img: np.ndarray, p: EditParams, masks: dict[str, np.ndarray] | None,
          meta: dict[str, Any] | None, seed: int,
          trim: tuple[int, int, int, int] = (0, 0, 0, 0),
          noise: float | None = None, backend=None, sampling=None) -> np.ndarray:
    """Steps 5b-12: clarity/texture, tone ... sharpening. TRIM: context no longer needed
    after clarity/texture, cut away before the cheaper steps run (tiles only). NOISE: the
    star threshold measured on the whole image (tiles only)."""
    stars = None
    if p.stars.separate:
        img, stars = separate_stars(img, p.stars.fwhm_px, noise=noise)
    out = (backend.presence(img, p.presence) if backend else
           apply_presence(img, p.presence.model_copy(update={"dehaze": 0.0})))
    top, bottom, left, right = trim
    if any(trim):
        out = out[top:out.shape[0] - bottom, left:out.shape[1] - right]
        if stars is not None:
            stars = stars[top:stars.shape[0] - bottom, left:stars.shape[1] - right]
        reg = _REGION.get()
        if reg is not None:
            _REGION.set(Region(reg.full_h, reg.full_w, reg.y0 + top, reg.x0 + left,
                               reg.fields, reg.analysis, reg.wanted, sampling, reg.white))
    elif sampling is not None:
        reg = _REGION.get()
        if reg is not None:
            reg.sampling = sampling
    if stars is not None:
        stars = _star_tone(out, stars, p)
    feathers = p.protect.feathers if masks and "bird" in masks else 0.0
    if backend:
        own = backend.grade(out, p.model_copy(update={"color": type(p.color)()})) \
            if feathers else out
        out = backend.grade(out, p)
    else:
        out = apply_tone(out, p.tone.model_copy(update={"exposure_ev": 0.0}), current_white())
        out = own = apply_curve(out, p.curve)
        out = apply_color(out, p.color)
    looks_from = out
    out = (backend.hsl(out, p.hsl) if backend and not p.hsl.is_identity()
           else apply_hsl(out, p.hsl))
    out = apply_mono(out, p.mono)
    if backend and p.grading != type(p.grading)():
        out = backend.grading(backend.upload(out), p.grading).cpu().numpy()
    else:
        out = apply_grading(out, p.grading)
    out = apply_palette(out, p.palette)
    out = apply_gradient_map(out, p.gradient_map)
    out = apply_selective_color(out, p.selective_color)
    out = protect_skin(looks_from, out, masks, p.protect.skin)
    out = even_skin_colour(out, masks, p.retouch.skin_color_evening)
    out = soften_under_eyes(out, masks, p.retouch.under_eye)
    out = soften_smile_lines(out, masks, p.retouch.smile_lines)

    base, reg = out, _REGION.get()
    analysing = reg is not None and reg.analysis
    for i, adj in enumerate(p.local):
        m = _resolve_mask(adj, base, masks)
        # the analysis pass still has to measure the fields of a mask it is too small to see
        if m is None or not (m.any() or analysing):
            continue
        local = _apply_local(out, adj, f"local{i}", backend)
        local = band_limit(out, local, adj.band, adj.band_radius)
        local = regrain(out, local, adj.regrain, salt=1000 + i)
        local = blend(out, local, adj.blend)
        out = out + (local - out) * m[..., None]
    out = apply_skin_refine(out, masks, p.retouch.skin_refine, p.retouch.skin_refine_regions)
    out = apply_pore_refine(out, masks, p.retouch.pore_refine, p.retouch.skin_grain,
                            p.retouch.pore_refine_regions)
    out = apply_dodge_burn(out, masks, p.retouch)
    out = apply_editorial(out, masks, p.retouch)
    out = whiten_sclera(out, masks, p.retouch.sclera_whitening)
    out = whiten_teeth(out, masks, p.retouch.teeth_whitening)
    out = brighten_eyes(out, masks, p.retouch.eye_brighten)
    out = even_backdrop(out, p.backdrop, masks)
    out = apply_light(out, p.light, masks)
    if stars is not None:
        out = out + stars

    if p.film.stock or p.film.lut or p.film.look_film:
        from lumora.single.film import apply_film

        film = backend.film(out, p.film) if backend else apply_film(out, p.film)
        out = protect_skin(out, film, masks, p.protect.skin)
    if feathers:
        out = protect_feathers(own, out, masks, feathers, hue=not p.mono.enabled)
    if backend and p.detail.sharpen_amount and min(out.shape[:2]) > 1:
        out = backend.sharpen(out, p.detail)
    elif p.detail.sharpen_amount:
        out = sharpen(out, p.detail.sharpen_amount, p.detail.sharpen_radius,
                      p.detail.sharpen_masking)
    if p.film.softness > 0:
        from lumora.single.film import soften

        out = soften(out, p.film)
    if p.film.grain > 0:  # last: neither sharpened nor kept off protected skin
        from lumora.single.film import add_grain

        out = add_grain(out, p.film, seed)
    return np.maximum(out, 0).astype(np.float32, copy=False)


def _steps(img: np.ndarray, p: EditParams, masks: dict[str, np.ndarray] | None,
           meta: dict[str, Any] | None, seed: int) -> np.ndarray:
    """Steps 2-12 on a whole lens-corrected image."""
    out = _early(img, p, meta)
    reg = _REGION.get()
    if reg is not None:
        reg.white = late_white(p, meta, reg.white)
    return _late(out, p, masks, meta, seed)


Rect = tuple[int, int, int, int]  # y0, y1, x0, x1


def _kept(p: EditParams, h: int, w: int) -> Rect | None:
    """The part of the frame a crop keeps, or None when all of it is needed: turning reads
    from outside the crop, and star separation measures the noise of the whole frame."""
    if p.geometry.crop is None or p.stars.separate:
        return None
    ch, cw, turned, (y0, x0), _ = _geometry_plan(p, h, w)
    return None if turned is not None else (y0, y0 + ch, x0, x0 + cw)


def _with_halo(only: Rect, size: int, pad: int, h: int, w: int) -> Rect:
    """What the tiles that touch `only` read."""
    y0, y1, x0, x1 = only
    return (max(0, y0 // size * size - pad), min(h, -(-y1 // size) * size + pad),
            max(0, x0 // size * size - pad), min(w, -(-x1 // size) * size + pad))


def _tiled(src: np.ndarray, dst: np.ndarray, fn, pad: int, size: int,
           only: Rect | None = None) -> None:
    """dst = fn over src, tile by tile; fn(src, (y0, y1, x0, x1), (ty, ty1, tx, tx1))
    renders the rect (tile plus halo) and returns (result, row, col) where the result's
    origin is at (row, col) of the whole image; the tile's part is kept. dst may be src:
    a tile row is written back only once the next row has read its halo, so every tile
    sees unprocessed input. Tiles that do not touch `only` are left out."""
    h, w = src.shape[:2]
    inplace = dst is src
    pending: list = []
    for ty in range(0, h, size):
        row = []
        ty1 = min(h, ty + size)
        for tx in range(0, w, size):
            tx1 = min(w, tx + size)
            if only and (ty1 <= only[0] or ty >= only[1] or tx1 <= only[2] or tx >= only[3]):
                continue
            ry0, rx0 = max(0, ty - pad), max(0, tx - pad)
            ry1, rx1 = min(h, ty1 + pad), min(w, tx1 + pad)
            res, oy, ox = fn(src, (ry0, ry1, rx0, rx1), (ty, ty1, tx, tx1))
            core = res[ty - oy:ty1 - oy, tx - ox:tx1 - ox]
            if inplace:
                row.append((ty, ty1, tx, tx1, np.array(core)))
            else:
                dst[ty:ty1, tx:tx1] = core
            del res, core
        for y0, y1, x0, x1, core in pending:
            dst[y0:y1, x0:x1] = core
        pending = row
    for y0, y1, x0, x1, core in pending:
        dst[y0:y1, x0:x1] = core


def _analysis_fields(img: np.ndarray, p: EditParams, masks, meta, seed) -> dict[str, Any]:
    """Whole-image quantities from one pass over a ~1 MP copy."""
    import cv2

    h, w = img.shape[:2]
    s = min(1.0, float(np.sqrt(ANALYSIS_PIXELS / (h * w))))
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                       interpolation=cv2.INTER_AREA) if s < 1 else img
    small = apply_lens(small, p.lens)
    wanted = {"dehaze:global"} if p.presence.dehaze else set()
    wanted |= {f"dehaze:local{i}" for i, a in enumerate(p.local) if a.presence.dehaze}
    if p.retouch.skin_color_evening > 0 and masks and "skin" in masks:
        wanted |= {"skin_even"}
    if p.retouch.micro_dodge_burn > 0 and masks and {"skin", "face"} <= set(masks):
        wanted |= {"micro_db"}
    if p.retouch.skin_refine > 0 and masks and {"skin", "face"} <= set(masks):
        wanted |= {"skin_refine"}
    if p.backdrop.amount > 0:
        wanted |= {"backdrop"}
    if p.retouch.under_eye > 0 and masks and {"under_eyes", "skin", "face"} <= set(masks):
        wanted |= {"under_eye"}
    if p.retouch.smile_lines > 0 and masks and {"smile_lines", "skin", "face"} <= set(masks):
        wanted |= {"smile_lines"}
    wanted |= light_fields(p.light)
    if _calms(p):
        wanted |= {CALM_FIELD}
    reg = Region(*small.shape[:2], analysis=True, wanted=frozenset(wanted),
                 white=white_level(img))
    try:
        with region(reg):
            _steps(small, p, masks, meta, seed)
    except AnalysisDone:
        pass
    return reg.fields


def _geometry_plan(p, h: int, w: int):
    """Output size and, per output pixel, where it comes from in the pre-geometry image:
    (out_h, out_w, matrix A (2 x 3, or 3 x 3 with perspective) with
    src = A @ [x, y, 1] or None, crop offset, flip)."""
    import cv2

    from lumora.single.lens import geometry_matrix

    g = p.geometry
    m_inv = None
    if g.perspective_v or g.perspective_h:
        m_inv = np.linalg.inv(geometry_matrix(g, w, h))
    elif g.rotate_deg:
        m_inv = cv2.invertAffineTransform(geometry_matrix(g, w, h)[:2])
    cy0, cx0, ch, cw = 0, 0, h, w
    if g.crop is not None:
        x, y, cwf, chf = g.crop
        x0, y0 = int(round(np.clip(x, 0, 1) * w)), int(round(np.clip(y, 0, 1) * h))
        x1 = int(round(np.clip(x + cwf, 0, 1) * w))
        y1 = int(round(np.clip(y + chf, 0, 1) * h))
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            cy0, cx0, ch, cw = y0, x0, y1 - y0, x1 - x0
    return ch, cw, m_inv, (cy0, cx0), g.flip_h


def _geometry_rect(pre: np.ndarray, plan, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    import cv2

    ch, cw, m_inv, (cy0, cx0), flip = plan
    if m_inv is None:
        rows = pre[cy0 + y0:cy0 + y1]
        if flip:
            return rows[:, cx0 + cw - x1:cx0 + cw - x0][:, ::-1]
        return rows[:, cx0 + x0:cx0 + x1]
    # output (x, y) -> rotated-frame (xr, yr) -> pre-geometry source via m_inv
    sx = -1.0 if flip else 1.0
    bx = cx0 + (cw - 1 - x0 if flip else x0)
    t = np.array([[sx, 0.0, bx], [0.0, 1.0, cy0 + y0], [0.0, 0.0, 1.0]])
    a = m_inv @ t
    if len(a) == 3:
        return cv2.warpPerspective(pre, a, (x1 - x0, y1 - y0),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT)
    return cv2.warpAffine(pre, a, (x1 - x0, y1 - y0),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def render(img: np.ndarray, params: EditParams,
           masks: dict[str, np.ndarray] | None = None,
           meta: dict[str, Any] | None = None, seed: int = 0,
           tile: int | None = None, *, device: str | RenderContext | None = None,
           shift=None) -> np.ndarray:
    """Render `params` onto linear float32 `img`.

    masks: named masks (e.g. from AI models) computed on the uncorrected source frame, at
           any resolution.
    meta:  Frame.exif; supplies the as-shot white balance for RAW files.
    tile:  processing tile size (default DEFAULT_TILE; 0 requests one tile). Accelerated
           multiscale filters align subtiles to the CPU reference sampling grid.
    shift: optional timelapse translation in pixels before editing.
    device: explicit device, a shared RenderContext or None for LUMORA_DEVICE then auto.
    """
    ctx = context(device)
    backend = ctx.backend
    img = np.asarray(img, np.float32)
    p = params
    shifted = None
    if shift is not None:
        from lumora.timelapse.stabilise import shift_cpu

        if (backend and not p.heal and not p.scripted
                and not p.retouch.skin_rebuild and not p.deblur.amount
                and not p.ground.clean and not p.ground.debris and not _needs_analysis(p)
                and p.lens == type(p.lens)() and (not ctx.auto or p.tone.exposure_ev)):
            import torch

            from lumora.accel.timelapse import shift_tensor

            try:
                shifted = shift_tensor(img, shift, backend)
            except torch.OutOfMemoryError:
                pass
        if shifted is None:
            img = shift_cpu(img, shift)
    if masks and p.retouch.not_face:  # a hand on the face is no face (the model says where)
        from lumora.masks.portrait import without_not_face

        masks = without_not_face(img, masks, p.retouch.not_face)
    if masks and p.retouch.keep_marks:  # kept moles: the skin steps leave them
        from lumora.masks.portrait import without_marks

        masks = without_marks(masks, p.retouch.keep_marks)
    img = repair_source(img, p, masks)
    if masks and p.lens != type(p.lens)():
        masks = {k: warp_mask_for_lens(v, p.lens) for k, v in masks.items()}
    white = white_level(img if shifted is None else shifted)
    white_late = late_white(p, meta, white)
    h, w = img.shape[:2]
    size = DEFAULT_TILE if tile is None else tile
    size = max(h, w) if size <= 0 else size
    fields = _analysis_fields(img, p, masks, meta, seed) if _needs_analysis(p) else {}
    pad1 = _noise_halo(p, h, w)
    late_pad = _late_halo(p, h, w, masks)
    pad2 = _ceil(_presence_halo(p.presence, float(np.hypot(h, w)))) + late_pad
    size = max(size, pad1, pad2)  # a tile at least as large as its halo

    # Resized blurs depend on the sampling rectangle. Match the CPU default grid
    # even when the device needs smaller tiles, so rounding does not move the blur.
    reference = max(DEFAULT_TILE, pad1, pad2)
    if backend and max(h, w) > reference and (
            p.detail.noise_color or p.presence.texture or p.film.halation):
        bounded = reference
        while bounded > size and bounded // 2 >= max(pad1, pad2, 1) and bounded % 2 == 0:
            bounded //= 2
        size = bounded

    # The coarse texture kernel reaches four sigma on the reduced grid. Subtiles
    # need all of those neighbours, clipped to the original reference rectangle.
    work_pad = pad2
    if backend and p.presence.texture and size < reference:
        work_pad = min(size, pad2 + _ceil(0.012 * np.hypot(h, w)))

    def sampling(core, pad):
        if not backend:
            return None
        ty, _, tx, _ = core
        y, x = ty // reference * reference, tx // reference * reference
        return (max(0, y - pad), min(h, y + reference + pad),
                max(0, x - pad), min(w, x + reference + pad))

    def early(src, rect, _core):
        y0, y1, x0, x1 = rect
        sub = (shifted[y0:y1, x0:x1] if shifted is not None
               else lens_rect(src, p.lens, y0, y1, x0, x1))
        with region(Region(h, w, y0, x0, fields, sampling=sampling(_core, pad1),
                           white=white)):
            sub = defringe(sub, p.lens, masks)
            out = backend.early(sub, p, meta) if backend else None
            return (_early(sub, p, meta) if out is None else out), y0, x0

    def late(src, rect, core):
        # after clarity/texture keep only the context the later steps still need
        y0, y1, x0, x1 = rect
        ty, ty1, tx, tx1 = core
        grid = sampling(core, pad2)
        if grid and work_pad > pad2:
            y0, y1 = max(y0, grid[0]), min(y1, grid[1])
            x0, x1 = max(x0, grid[2]), min(x1, grid[3])
        trim = (max(0, ty - y0 - late_pad), max(0, y1 - ty1 - late_pad),
                max(0, tx - x0 - late_pad), max(0, x1 - tx1 - late_pad))
        with region(Region(h, w, y0, x0, fields, sampling=grid, white=white_late)):
            out = _late(src[y0:y1, x0:x1], p, masks, meta, seed, trim=trim, noise=noise,
                        backend=backend, sampling=sampling(core, late_pad))
        return out, y0 + trim[0], x0 + trim[2]

    pre = np.empty((h, w, 3), np.float32)
    kept = _kept(p, h, w)
    _tiled(img, pre, early, pad1, size, kept and _with_halo(kept, size, work_pad, h, w))
    shifted = None
    noise = star_noise(pre, p.stars.fwhm_px) if p.stars.separate else None
    _tiled(pre, pre, late, work_pad, size, kept)

    g, e = p.geometry, p.effects
    turned = bool(g.rotate_deg or g.perspective_v or g.perspective_h)
    if not (turned or g.crop is not None or g.flip_h or e.vignette or e.grain):
        return pre
    plan = _geometry_plan(p, h, w)
    oh, ow = plan[0], plan[1]
    identity_geo = not (turned or g.crop is not None or g.flip_h)
    out = pre if identity_geo else np.empty((oh, ow, 3), np.float32)
    # Re-basing OpenCV affine coordinates changes rounding at tile boundaries.
    # Use a fixed output grid for accelerated rotations regardless of processing tile size.
    if (backend and turned) or g.perspective_v or g.perspective_h:
        size = DEFAULT_TILE
    for ty in range(0, oh, size):
        for tx in range(0, ow, size):
            ty1, tx1 = min(oh, ty + size), min(ow, tx + size)
            part = pre[ty:ty1, tx:tx1] if identity_geo else _geometry_rect(
                pre, plan, ty, ty1, tx, tx1)
            with region(Region(oh, ow, ty, tx)):
                out[ty:ty1, tx:tx1] = (backend.effects(part, e, seed)
                                       if backend and (e.vignette or e.grain)
                                       else apply_effects(part, e, seed=seed))
    return out
