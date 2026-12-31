"""Prompts for vision-language grading models.

The parameter guide is generated from the `EditParams` pydantic definitions, so it always
matches what the renderer accepts.
"""

from __future__ import annotations

import json
import types
import typing
from typing import Any

from pydantic import BaseModel

from lumora.ai.plan import ALLOWED_GLOBAL, ALLOWED_LOCAL, PLAN_VERSION, SEMANTIC_TARGETS, _bounds
from lumora.ai.request import GradingRequest
from lumora.core.params import HSL_BANDS, EditParams, LocalAdjustment

PROMPT_VERSION = "1"


def _type_name(annotation: Any) -> str:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        return " | ".join(_type_name(a) for a in typing.get_args(annotation)).replace(
            "NoneType", "null")
    if origin is not None:
        return str(annotation).replace("typing.", "")
    return getattr(annotation, "__name__", str(annotation))


def _guide(model: type[BaseModel], prefix: str, allowed: set[str] | None = None) -> list[str]:
    lines = []
    for name, f in model.model_fields.items():
        if allowed is not None and name not in allowed:
            continue
        path = f"{prefix}.{name}"
        ann = f.annotation
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            if path.startswith("hsl.") and name != "red":
                continue  # all HSL bands share one description
            sub = "hsl.<band>" if path.startswith("hsl.") else path
            lines += _guide(ann, sub)
            continue
        lo, hi = _bounds(f)
        rng = f" [{lo:g}, {hi:g}]" if lo is not None and hi is not None else ""
        default = f" default {f.default!r}" if f.default is not None else " default null"
        desc = f" - {f.description}" if f.description else ""
        lines.append(f"{path}: {_type_name(ann)}{rng}{default}{desc}")
    return lines


LIBRARY_SHOWN = 12  # versions in the prompt; tools see them all


def parameter_guide() -> str:
    lines = []
    for section, allowed in ALLOWED_GLOBAL.items():
        ann = EditParams.model_fields[section].annotation
        lines += _guide(ann, section, allowed)
    from lumora.single.film import GRAINS, STOCKS

    lines.append("hsl bands: " + ", ".join(HSL_BANDS))
    lines.append("film.stock ids: " + "; ".join(f"{k} = {v['about']}"
                                                for k, v in sorted(STOCKS.items())))
    lines.append("film.grain_film ids: " + "; ".join(
        f"{k} = {v['about']} ({v['basis']})" for k, v in sorted(GRAINS.items())))
    from lumora.filmdata.library import versions

    if own := versions()[:LIBRARY_SHOWN]:
        lines.append("film library, each version one roll as its scan shows it; film.grain_film "
                     "takes those with grain, film.look_film those with look: "
                     + "; ".join(f"{v['id']} = {v['summary']} "
                                 f"(light: {v['light'] or 'not described'}; confidence "
                                 + ", ".join(f"{k} {c:g}" for k, c in v["confidence"].items())
                                 + ")" for v in own))
        lines.append("film.look_cast: near 1 where the light is like the roll's; 0-0.3 on snow, "
                     "mist, white walls and skin, where a film's cast looks fake.")
    lines.append("film.grain and film.halation look the same in the preview as in the export "
                 "seen at that size: grain hardly shows in a small preview, so judge it in an "
                 "enlarged look (1 = the real strength of film.grain_film). "
                 "For a real film look add film.softness 0.6-1 and keep detail.sharpen_amount "
                 "low: crisp digital edges give the grain away as added.")
    lines.append("curve points are [input, output] pairs in display (sRGB-encoded) space, "
                 "0..1, monotone; [] means identity.")
    lines.append("Layer controls of a local edit: blend luminosity = change lightness only "
                 "(curves without saturation shifts), color = change colour only; band low = "
                 "keep only the smooth tone/colour part of the change, high = only texture "
                 "(split at band_radius of the diagonal); regrain re-adds grain removed by "
                 "smoothing. gradient_map.stops are [position 0..1, [r, g, b] sRGB].")
    lines.append("palette: the first choice for a big colour look (violet-gold dusk, teal and "
                 "orange): it follows the photo's own warm and cool light without edges, where "
                 "strong hsl hues leave patches in clouds. Start at amount 0.4; bold is 0.7. "
                 "saturation 0.1-0.3 only when the photo is dull. Violet suits dusk, not a midday "
                 "sky. shade 0.5 when clouds in shadow are orange-brown: only sunlit ones stay "
                 "gold (1 mutes the gold of a dim photo too). White things in blue dusk light are "
                 "blue and turn too: above 0.5 keep boats and glass clean with a "
                 "local edit (color.saturation -0.5).")
    lines.append("selective_color.<family>.<ink>: Photoshop Selective Color (families reds, "
                 "yellows, greens, cyans, blues, magentas, whites, neutrals, blacks; inks "
                 "cyan, magenta, yellow, black; - removes ink). Skin lives in reds and "
                 "yellows. calibration: primary hue/saturation (red_hue + turns skin "
                 "toward yellow). retouch.skin_color_evening needs the 'skin' mask.")
    lines.append("Local adjustment fields (inside local[].adjustments): "
                 + ", ".join(ALLOWED_LOCAL) + " with the same sub-fields as globally.")
    return "\n".join(lines)


def portrait_guide() -> str:
    """Sent only with a photo that has a face."""
    lines: list[str] = []
    lines.append("First tell what the photo was taken with and treat it as such: EXIF "
                 "make, camera and software (a lab scanner such as NORITSU, Frontier or "
                 "Epson is film; an editor or app such as Meitu or Camera Raw means it was "
                 "edited before: retouch lightly), then the grain and the look; a missing "
                 "make says nothing, scans and exports often carry none. Film scan: grain "
                 "and colour are its character; no smoothing, sharpening or noise "
                 "reduction on the face, heal only clear marks you point at with heal "
                 "(they keep the grain); blemish_removal takes grain in the shade for "
                 "spots, check the heals sheet. "
                 "Digital camera: pores and flaws show most, it takes the finest work, region "
                 "by region. Phone: check whether it was already smoothed (waxy, pores gone, "
                 "haloed edges): then no more smoothing, single heals, give back modelling "
                 "with light; where pores and oily glare still read rough, refine as for a "
                 "camera. Skin rough all over: skin_refine evens only what is rougher than "
                 "the face's own texture, so add a local on the skin (noise_luminance about "
                 "0.5, texture about -0.4). Glitter or shimmer under the eyes: keep "
                 "under_eyes low (0.3 or less), refining it leaves grey dots. No face found "
                 "(a mirror, a half face): cut skin, face and under_eyes with segment_object "
                 "under those names, and the face tools run on them. A heavily "
                 "compressed or filtered file has no skin detail left: light and colour "
                 "only.")
    lines.append("Before retouching, write two lists from the close-ups. Remove: what draws "
                 "the eye and is not the person: acne, acne marks, red or dark spots, a "
                 "small mole that reads as a spot, lint, flyaways. Keep: what gives the face "
                 "form and life: the angles of brow, nose and jaw, the shine on cheekbones "
                 "and the nose tip, pores, a defining mole (a beauty mark), freckles and "
                 "folds faded, never erased, a small natural flaw. Heal the first list; keep "
                 "smoothing light on the second (skin_refine_regions). Moles one by one: "
                 "keep_moles true keeps them, retouch.mole_heal [[x, y]] heals the ones "
                 "listed (from detect_blemishes kept_moles); a 'mole' that is something else "
                 "(clipped hair) goes in heal_skip. Remove a defining mole only when the "
                 "photographer asks. After the turn, check the result against both lists.")
    lines.append("Blemishes (acne, red marks, spots) are removed by healing, not smoothing: "
                 "retouch.blemish_removal 0..1 finds and heals them on every face (0.5 "
                 "typical, higher = fainter ones too; moles kept unless keep_moles false). "
                 "heal: [{points: [[x, y]], radius: <=0.03 of the width}] heals what you "
                 "point at (stray hairs as a stroke of several points, lint, a missed "
                 "spot); it replaces your earlier heal list. retouch.stray_hair_removal "
                 "heals flyaways over a plain backdrop and strands across the skin.")
    lines.append("Beat the camera, do not copy it: name the style, then aim at its numbers "
                 "in stats.portrait and check them after the turn. Golden hour / warm light: "
                 "skin_zone 5.5-6.2, separation_ev 0.3-0.6 (local background exposure "
                 "-0.2..-0.4, a touch cooler), skin warm but not orange. Backlit / airy "
                 "high-key: skin_zone 6.0-6.8, lift the face locally (person or skin "
                 "+0.2..+0.5 EV), leave white the camera clipped white, low contrast is the "
                 "style. Window light / moody: skin_zone 5.0-5.8, background 0.5-1.0 EV "
                 "below the face, keep the fall-off. Men / editorial: more contrast, skin "
                 "texture kept, skin_zone 5.0-5.8.")
    lines.append("Skin leaning green (skin_colour.lean): move color.tint_shift toward "
                 "magenta (+0.1..+0.3) until lean is null; give the wall back its cast with "
                 "local background if wanted. Leaning magenta: the reverse.")
    lines.append("After every retouching turn look closely at what changed, find what is "
                 "wrong and fix it, then look again: edit_face_closeups {view: 'heals'} shows "
                 "each heal spot enlarged, before | after, numbered. A bad heal is worse than "
                 "the spot: a disc, a rim, a smear, a paler or flatter patch, hair cut "
                 "through, a heal on an eye corner, lip line, jewellery or fabric (a 'look "
                 "closely' warning names the heals and rebuild areas on an edge of light, "
                 "where discs happen: enlarge exactly those with raised contrast). Put its x, "
                 "y in retouch.heal_skip (keep blemish_removal); point heal at acne still "
                 "left, starting with detect_blemishes' doubtful spots (acne on a shadow's "
                 "edge the rules leave alone; centred at full size, strongest contrast "
                 "first): look at each and heal only real pimples, at its x, y with its "
                 "heal_radius. Do not heal a dense field of bumps one by one (it reads as flat "
                 "patches): mark just the field in retouch.skin_rebuild ({x, y, radius} in "
                 "0..1 of the width, never over an eye, brow, lips or the hairline). Then "
                 "edit_face_closeups at 100 % for "
                 "seams from evening, folds or dodge and burn. A mole kept (kept_moles, "
                 "or one the photographer wants) goes in retouch.keep_marks ([x, y, radius]) "
                 "or the skin steps fade it. Body skin only with "
                 "retouch.blemish_body true.")
    lines.append("Each turn: tone.exposure_ev is the total, not a step (send the parent's "
                 "value plus your change, or use deltas); local adjustments add up over "
                 "turns, so replace one with remove_local + a new one rather than stacking. "
                 "Stop lifting a face once metrics.camera.added_clipped_pct passes 1.")
    lines.append("Face cleanup comes first, it matters more than eyes or colour: heal acne "
                 "and spots (blemish_removal), even red/brown marks (skin_color_evening), "
                 "fade folds (retouch.smile_lines) and uneven light (micro_dodge_burn), "
                 "even rough, bumpy skin (skin_refine works only where skin is rougher than "
                 "the face's own; set skin_refine_regions from stats.portrait.skin_regions, "
                 "light on nose, lower lids, mouth); pores coarse all over (pressing them "
                 "is asked for) go with retouch.pore_refine; the nose's light and edges "
                 "stay; pore_refine_regions apart, skin_refine_regions nose 0.2 keeps "
                 "the tip's highlight; skin_grain 0.3-0.5 so pressed skin does not look "
                 "like plastic. Finals the photographer approved: a phone face coarse "
                 "all over, pore_refine 0.9, skin_refine 1 (nose 0.2), skin_grain 0.5; "
                 "large camera portraits, skin_refine 0.45, pore_refine 0.3 (nose 0.2, "
                 "under_eyes 0.3), skin_grain 0.5, micro_dodge_burn 0.1 (0.5 already "
                 "read smoother than wanted there). Otherwise keep pores and "
                 "features (heed "
                 "metrics.portrait detail/modelling lost). Freckles and folds "
                 "belong to the person: fade, never erase. Levels: portrait_looks "
                 "cleanup_natural / cleanup_commercial / cleanup_refined (high-end); when "
                 "unsure, natural. On softly lit faces keep micro_dodge_burn <= 0.15 and "
                 "skin_color_evening <= 0.2 (they lift and warm the shade). A dense or "
                 "sunlit cluster of bumps or pits (temple, cheek) goes with "
                 "retouch.skin_rebuild alone (no local burn on it too: together they make a "
                 "dark oval); skin_refine only smooths it into a pale patch. "
                 "A hand or finger lying on the face is taken for face: outline the part "
                 "on the face in retouch.not_face (a list of [x, y], close to its edge) so "
                 "the face's retouch leaves it alone. "
                 "Smoothing strengths act per pixel, so a small face takes less: under "
                 "about 400 px across at full size halve them (a 300 px face looked "
                 "airbrushed where a 1000 px one was fine). Lifting shadows on the skin "
                 "flattens the nose: lift the face with exposure and keep shadows small "
                 "(+0.1). After the skin steps, compare the nose tip's highlight with the "
                 "original; if it fell, a small local dodge on it gives it back. Light hair "
                 "over the forehead (a blond fringe) must stay out of the skin mask: if "
                 "the skin steps soften it, cut it out with segment_object. "
                 "Judge the whole face at normal size too.")
    lines.append("Before the first skin step look at edit_face_closeups {view: 'masks'}: red "
                 "is what the skin steps change. Hair, a hand or glasses in red would be "
                 "smoothed: outline them in retouch.not_face, or cut the right skin with "
                 "segment_object (name 'skin'); then look again.")
    lines.append("Features, never all the way: retouch.under_eye softens dark circles "
                 "(0.3-0.6 natural), teeth_whitening takes out yellow, eye_brighten lifts "
                 "the iris; check them on edit_face_closeups.")
    lines.append("Portraits: grade the person and the background apart. Keep global "
                 "colour changes small; put the backdrop's look in local[target "
                 "'background'] and the subject's in local[target 'person'] (also 'hair', "
                 "'clothes'); never let a backdrop look shift skin.")
    lines.append("protect.skin 0..1 keeps HSL/grading/film looks off the skin; "
                 "stats.portrait.skin_colour.lean says when skin leans green or magenta "
                 "(fix white balance tint first).")
    lines.append("retouch.micro_dodge_burn evens skin blotches (light only, pores kept); "
                 "retouch.dodge_burn: [{region: forehead|brows|eyes|under_eyes|nose|"
                 "cheekbones|lips|jaw|face|skin, ev: -0.5..0.5, side: both|left|right}] "
                 "sculpts with light; dodge only on the side the key light comes from "
                 "(stats.portrait.key_side), never reshape. Portrait stats: skin_zone, "
                 "lighting_ratio_ev, skin_unevenness_ev, skin_roughness, separation_ev.")
    lines.append("retouch.shine_reduction tames oily hotspots; retouch.skin_highlight_rolloff "
                 "softens bright skin; mono.enabled with per-hue weights (red/orange lift "
                 "skin) makes B&W. Keep skin presence.clarity >= -0.3, texture >= -0.5.")
    lines.append("retouch.sclera_whitening takes redness out of the eyes' whites; "
                 "backdrop {mask: MaskSpec (e.g. a colour range of the backdrop), amount} "
                 "evens a studio backdrop (wrinkles, uneven light), grain kept. Clothes: a "
                 "local edit with band low smooths creases.")
    return "\n".join(lines)


def _round(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 3)
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x) for x in v]
    return v


def _local_summary(i: int, la: LocalAdjustment) -> dict[str, Any]:
    """One current local adjustment, with its index (for remove_local) and mask geometry."""
    d = la.model_dump(exclude_defaults=True, exclude={"mask"})
    if isinstance(la.mask, BaseModel):
        mask: Any = [_round(c.shape.model_dump()) for c in la.mask.components]
    else:
        mask = la.mask
    return {"index": i, "mask": mask, **_round(d)}


SYSTEM_PROMPT = f"""You are the grading model of Lumora, a photo editor for landscape, astro and \
timelapse photography. You look at a photo and decide how to edit it. You never edit pixels: \
you answer with an edit plan that Lumora validates and renders with deterministic tools.

How to work:
1. Analyse the scene: genre, subjects, light, time of day, weather, mood, and technical issues \
you can see (colour casts, clipped highlights, crushed shadows, haze, noise, tilted horizon).
2. Decide on a look that suits the scene and the photographer's request and taste notes. \
Respect the scene: a night sky stays a night sky; snow stays white; stars stay neutral.
3. Express the look as parameter values. Prefer a few purposeful changes over many tiny ones. \
Use local adjustments when sky and foreground need different treatment.
4. Use the statistics as well as your eyes: percentiles are sRGB luma in [0, 1], mean_lab is \
CIELAB (a*>0 magenta/red, b*>0 yellow).

Things to know about the rendering:
- The starting point is the picture as the camera rendered it, contrast and exposure \
included (a merged or linear file without a camera look starts neutral and flat instead). \
Improve on it; do not rebuild it. The photographer exposed on purpose: dusk, night and \
silhouettes stay dark, and going darker with deep blacks is often the stronger picture.
- Going too far is the usual failure from a good start. Decide first what the start lacks; \
if that is little, make few and small changes. The camera's colours are close to right: a \
warm sky needs no more warmth or saturation (a sunset that turns into one flat orange has \
lost its yellow, pink and grey). Depth comes from light: darker and calmer around the \
subject, contrast where the eye should go. Compare the result with the start (image_1), and \
if the start is better, go back towards it.
- White without detail (the sun, the moon, a burnt-out sky) stays white under lower exposure \
and highlights. Do not try to give it detail; shape the glow around it with colour and a \
local mask.
- White balance: "Capture" gives the as-shot white (as_shot_temperature_k, as_shot_tint). \
white_balance.temperature_k is absolute (null = as shot), so start from the as-shot value \
(e.g. 4300 K as shot -> 4800 K is warmer). For a creative tint on top, or inside a local \
adjustment, use color.temperature_shift / tint_shift instead.
- Night skies: when you push nebula or Milky Way colour (saturation, HSL, colour grading, \
local colour), set stars.separate true so the grade works on a starless sky and the stars \
keep their own colour and size; stars.brightness, stars.saturation and stars.reduction then \
act on the stars only.
- Night skies: H-alpha nebulae should read as a natural deep red, not magenta. Prefer local \
masks over global saturation. Saturation rolls off softly near the gamut edge; a plan whose \
raised saturation adds clipped colours (> 0.1 % more) or gamut-edge pixels (> 1 % more) has \
its saturation scaled back, and the answer lists it under "clamped": revise from there. \
Stacked HSL hue shifts (global plus local) are capped per band at 20 degrees, or at the \
strongest single shift if larger.
- Targets "sky"/"foreground"/"ground" without a named mask are only a soft gradient at \
scene.horizon_y: fine for a gentle sky darkening, wrong across mountains, trees or a bright \
horizon. For a tighter sky selection give a MaskSpec that intersects the gradient with a \
luminance range, e.g. {{"components": [{{"shape": {{"type": "linear", "x0": 0.5, "y0": 0.0, \
"x1": 0.5, "y1": 0.55}}}}, {{"shape": {{"type": "luminance", "lo": 0.45, "hi": 1.0, \
"feather": 0.1}}, "op": "intersect"}}]}}.

Answer with one JSON object and nothing else, following this shape:
{{
  "version": "{PLAN_VERSION}",
  "scene": {{"genre": str, "subjects": [str], "time_of_day": str|null, "lighting": str|null,
            "weather": str|null, "mood": str|null, "issues": [str],
            "horizon_y": number|null (0 top .. 1 bottom), "description": str}},
  "intent": str (the look, one sentence),
  "adjustments": {{<section>: {{<field>: value}}}} (only fields you change; absolute values),
  "deltas": {{<section>: {{<field>: number}}}} (optional; added to the current values),
  "local": [{{"target": str, or "mask": MaskSpec, "adjustments": {{...}}, "invert": bool,
             "feather_px": number, "amount": 0..1, "blend": "normal" | "luminosity" | \
"color" | "soft_light" | "overlay" | "multiply" | "screen", "band": "all" | "low" | "high", \
"band_radius": 0..0.03, "regrain": 0..1, "reason": str}}],
  "remove_local": [int] (indices of current local adjustments to delete),
  "rationale": str (why, briefly),
  "confidence": 0..1
}}

Values in "adjustments" are absolute: they replace the current value of that field. Fields \
you leave out keep their current value. To undo a change, set the field back to its default.
Values in "deltas" are relative: they are added to the current value (then clamped to the \
range). Read "Current parameters" first: a photo may already carry an exposure, and the \
preview shows it. To make the picture you see brighter or darker, use deltas, e.g. \
{{"tone": {{"exposure_ev": -0.3}}}} for a third of a stop darker. \
Do not give the same field in both.

Semantic local targets: {", ".join(SEMANTIC_TARGETS)}. A target works when it is listed in \
available_masks; "sky", "foreground" and "ground" also work without a mask if you give \
scene.horizon_y. Otherwise use a parametric MaskSpec, for example
{{"components": [{{"shape": {{"type": "linear", "x0": 0.5, "y0": 0.0, "x1": 0.5, "y1": 0.5}}}}]}}
(linear: 1 at (x0, y0) fading to 0 at (x1, y1); also "radial" cx, cy, rx, ry, feather; \
"luminance" lo, hi, feather; "color" samples [[r, g, b]], tolerance; "named" name (one of \
available_masks); "depth" lo, hi, feather (needs "depth": 0 near, 1 far); "channel" \
channel, minus, lo, hi (red/green/blue/luminance 0..1, lab_a/lab_b /100; e.g. red minus blue \
picks red blotches); coordinates are 0..1 from the top-left). A MaskSpec may add "grow" \
(+-0.05 of the width), "levels" [black, white, gamma] and "smooth" (0.0006 of the width: \
always for a "color" or "channel" range in a dark or noisy area, or noise speckles the mask). \
Portrait masks (face, skin, eyes, \
brows, under_eyes, nose, lips, teeth, cheekbones, jaw, forehead) exist only when the photo \
has a face: keep portrait edits natural, light and colour only. For any other area (a lake, \
a ridge, one building) call the tool segment_object with points on it first; its name is \
then a target.

Editable parameters (path: type [range] default - meaning):
{{guide}}
"""


def system_prompt() -> str:
    return SYSTEM_PROMPT.replace("{guide}", parameter_guide())


BIRD_GUIDE = """This photo shows a bird; targets bird, bird_head, bird_eye, background are cut out.
- Feathers keep their own colour (protect.feathers holds hues within 10 degrees). White birds: \
lower highlights on 'bird' until the feathers show structure; black ones: lift shadows a \
little, not to grey.
- Sharpen the whole 'bird' (detail.sharpen_amount 0.4-0.8, radius 0.7-1.2), not only the eye; \
denoise 'background' (noise_luminance 0.5-0.9), hardly the bird (<= 0.2: barbs are fine).
- bird_eye: exposure_ev +0.2..0.4, keep the catchlight; more looks painted.
- background: calmer (a little less saturation, contrast, clarity), never another hue.
- deblur.amount only when edges of the bird are doubled along one direction."""


NATURAL_GUIDE = """Finish: natural. Keep the photo's own look and light: it should pass for a \
better exposure of the same moment. Repair, balance, a few local touches."""

CRAFTED_GUIDE = """Finish: crafted. The photographer wants an elaborate, authored picture and \
the light rebuilt. This replaces the advice above about few and small changes; being darker or \
of another colour than the camera is fine here, damage is not.
1. Decide `light_design` first and put it in the plan: {"light": where the light in the photo \
comes from and what it touches, "first_look": the one place the eye goes first, "quiet": what \
steps back, "depth": how near, middle and far separate, "colour": light against shade}.
2. Build it in stages (base, light, colour, finish), so each can be judged:
- base: hold the whole frame down first (often -0.3 to -0.8 EV) so that light has room.
- light: 4-8 local edits do most of the work. Open the first look by 0.4-1 EV with soft radial \
masks along what is already lit; burn corners, empty sky and bright distractions by 0.3-0.8 EV. \
light.sculpt 0.3-0.6 gives slopes, clouds and walls volume. light.rays only where beams are \
already hinted at: [{x, y: the source, may lie outside 0..1; strength 0.2-0.5, length, \
threshold, warmth, aim_deg: 0 right, 90 down; spread_deg, mask}]; light.glow 0.15-0.35 around \
the source; light.haze 0.2-0.4 parts near from \
far, by day only (at night it is fog over black); call compute_masks with models first, or \
distance is guessed from height and a tall near tower fogs too.
- colour: warm the light, cool the shade, two or three families in all. Finished work of this \
kind is less saturated than it seems: mute what is not the subject instead of raising vibrance.
- finish: local clarity and sharpening on the first look, softness elsewhere.
What such pictures measure: median luma 0.23-0.4, darkest 5 % at 0.06-0.1 (deep, not empty \
black), brightest 5 % at 0.65-0.85, the brightest small area about 2.3 times the mean.
Follow the light that is there; never light a side it cannot reach. A radial mask across a \
skyline lights the sky behind too: intersect it with the object's mask (segment_object), a \
luminance or a colour range; when a cut-out object or the land is opened up, subtract 'sky' and \
intersect a luminance range that ends below the sky's brightness (or "grow": -0.004), or a bright \
rim lights up along the skyline. Open shade by its lighter things only (luminance lo above the \
shade around them): shadows raised everywhere go flat. Warm only what the \
light hits: warming a shaded wall or cloud makes mud. Darkening drains colour: give burnt shade \
its cool back (temperature_shift -0.2, tint_shift +0.1) before it goes grey or green. Keep rays \
off what stands nearer than the beam (mask). Lifted night foregrounds: take the colour out of \
the blacks (saturation -0.8 there). Milky Way: hold the sky \
down and nearly neutral, more at the top; lift the mask "milky_way" (star clouds without the dust \
lanes) by 0.7-1.1 EV in a single exposure, 1.5 at most in a stack, with a little clarity and its \
own warmth (temperature_shift 0.3-0.5, tint_shift 0.1, saturation 0.3). Do not use \
stars.separate for this: the stars have to brighten with the clouds they lie in, or the band \
turns to white smoke. Few stars, no colour or a torn band in the close look: take the lift back. \
Warm the glow at the horizon; leave land black that holds only noise. After each turn look \
closely (prepare_review), name what is \
wrong and repair it."""


HABIT_ORDER = (" Set light and contrast first: they deepen colours by themselves. Warmer, cooler, "
               "greener and more magenta mean a cast beyond that; where none is given, do not "
               "touch the white balance for it. A cast of only the light or dark areas belongs in "
               "grading.highlights or grading.shadows.")


def habits_text(rows: list[dict[str, Any]]) -> str:
    from lumora.ai.habits import Habit, describe

    return describe([Habit(**{k: v for k, v in r.items() if k != "now"}) for r in rows],
                    {r["name"]: r["now"] for r in rows})


def finish_text(req: GradingRequest) -> str:
    if req.finish != "crafted":
        return NATURAL_GUIDE
    if req.light_design:
        return (CRAFTED_GUIDE + "\nThe light_design this edit follows (keep it unless asked): "
                + json.dumps(req.light_design, ensure_ascii=False))
    return CRAFTED_GUIDE


def user_text(req: GradingRequest) -> str:
    cur = req.current.model_dump(exclude_defaults=True, exclude={"local", "version", "base"})
    lens = cur.get("lens", {})
    if isinstance(lens.get("profile"), dict):  # its coefficients say nothing to a model
        lens["profile"] = lens["profile"].get("name") or "applied"
    parts: list[str] = []
    if req.mode == "auto":
        parts.append("Task: propose a base grade for this photo. The preview shows it with the "
                     "current parameters (the starting point, before any edit).")
    elif req.mode == "prompt":
        parts.append("Task: change the current edit as the photographer asks. Keep what they "
                     "did not ask to change. The preview shows the current edit.")
        parts.append(f"Photographer's request: {req.prompt}")
    else:
        parts.append("Task: the preview shows the result of the plan below. Check it critically "
                     "(over-processing, colour casts, clipped or muddy tones, halos, a look that "
                     "misses the intent) and answer with a corrected plan. If it is already good, "
                     "answer with the same intent and an empty adjustments object.")
        parts.append("Plan being checked: " + json.dumps(req.previous_plan, ensure_ascii=False))
        if req.prompt:
            parts.append(f"Photographer's request: {req.prompt}")
    parts.append(finish_text(req))
    if req.genre_hint:
        parts.append(f"Genre hint from the photographer: {req.genre_hint}")
    if req.guidance:
        parts.append("Guide for this kind of shot (advice, the photographer's request wins):\n"
                     + "\n".join(f"- {g}" for g in req.guidance))
    if req.history:
        parts.append("Earlier requests in this session:\n" + "\n".join(
            f"- {t.prompt or '(auto)'} -> {t.intent}" for t in req.history[-8:]))
    if req.taste.strip():
        parts.append("Photographer's taste notes:\n" + req.taste.strip()[-2000:])
    if req.habits:
        parts.append(habits_text(req.habits) + "\nGo that way as far as this photo allows, "
                     "mostly with global changes; stop where detail or mood would suffer, and "
                     "leave it when this is another kind of photo. The request and the taste "
                     "notes win." + HABIT_ORDER)
    if req.scene_habits:
        parts.append(req.scene_habits + "\nWhen this photo is clearly one of these kinds, put "
                     "that name in scene.genre and go that way, before any general habit above, "
                     "as far as the photo allows. When none fits, ignore the list." + HABIT_ORDER)
    parts.append("Current parameters (non-default only): " + json.dumps(cur, default=str))
    parts.append("Current local adjustments: " + json.dumps(
        [_local_summary(i, la) for i, la in enumerate(req.current.local)], default=str))
    if req.current.local:
        parts.append("Your `local` is added to these. To change one, put its index in "
                     "remove_local and send the whole new version, or it applies twice. Values "
                     "are totals, not steps from the current ones.")
    parts.append("available_masks: " + json.dumps(req.available_masks))
    if "face" in req.available_masks:
        parts.append("Portrait controls:\n" + portrait_guide())
    if "bird" in req.available_masks:
        parts.append(BIRD_GUIDE)
    if req.exif:
        parts.append("Capture: " + json.dumps(req.exif, default=str))
    parts.append("Statistics of the preview: " + json.dumps(req.stats))
    return "\n\n".join(parts)
