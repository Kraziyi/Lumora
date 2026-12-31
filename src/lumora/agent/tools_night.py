"""Cleaning up one night-sky image: Milky Way, stars, background, emission nebulae."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import (
    PreviewOpts,
    _decide,
    _from_request,
    _sky_mask_arg,
    _with_preview,
)
from lumora.core.names import Renamed

# ---- Milky Way ---------------------------------------------------------------------------

class PrepareMilkyWayInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    input_path: str
    prompt: str | None = None
    mask_path: str | None = Field(None, description="Sky mask image (white = sky), e.g. "
                                  "join_sky's <out>_matte.png; default: detected")


@tool("prepare_milky_way", "Start an AI decision on how to clean up a Milky Way / night-sky "
      "image before grading. Returns spec_id, gradient strength, star count/size, the "
      "photo stretched and the sky background that gradient removal "
      "would subtract. Decide, then call process_milky_way with the request and plan.",
      PrepareMilkyWayInput, category="astro",
      decision=Decision("Dome and gradient removal (degree, strength), star reduction, "
                        "horizon and the prompt for the grading step.", "milky_way",
                        "remove gradient above 10 %; remove 70 % of a dome above 25 %; "
                        "reduce stars 0.3 when dense; nothing without a sky"))
def prepare_milky_way_tool(inp: PrepareMilkyWayInput) -> dict[str, Any]:
    """Prepare a Milky Way decision: stretched photo with detected sky in red + the background
    to be subtracted, gradient strength (% of sky brightness), horizon dome strength
    `glow_pct`, `sky_source` (auto / all_sky / none), star count / density / FWHM."""
    from lumora.ai import external
    from lumora.ai.milky_way import MILKY_WAY_TASK, build_milky_way_request
    from lumora.ai.request import requests_root
    from lumora.core.frames import load_frames

    img = load_frames([inp.input_path], half_size=True)[0].data
    req = build_milky_way_request(img, inp.prompt,
                                  mask=_sky_mask_arg(inp.mask_path, img.shape[:2]))
    d = external.prepare(MILKY_WAY_TASK, req, requests_root([inp.input_path]), context={
        "input_path": str(Path(inp.input_path).resolve()), "mask_path": inp.mask_path})
    return external.describe(d, include_spec=inp.include_spec)


class ProcessMilkyWayInput(BaseModel):
    input_path: str | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    mask_path: str | None = Field(None, description="Sky mask image (white = sky), e.g. "
                                  "join_sky's <out>_matte.png; default: detected")
    save_layers: bool = False
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("process_milky_way", "Clean up a Milky Way / night-sky image, sky only: remove a "
      "light-pollution dome near the horizon and the sky gradient (light pollution, airglow) "
      "and optionally reduce stars: all alike, or only the faint ones with the plan's "
      "keep_bright_stars (then `star_reduction` reports star size and counts). "
      "Use the optional soft_star_glow plan block for diffusion around bright stars. "
      "The sky comes from the plan's horizon or is detected; "
      "foreground outside the feathered mask is left bit-exact, and with no sky found nothing "
      "is corrected and `warnings` says so. Plan from a prepare_milky_way request, given "
      "directly, from a built-in provider, or the rule fallback. Returns `sky` (source, "
      "sky_pct, corrected_pct), `foreground` (mean change %, chroma shift), `warnings`, a "
      "stretched preview, the state record and `next`: the prepare_edit call that grades the "
      "result with the plan's grading prompt. save_layers also writes <out>_background, "
      "<out>_stars and <out>_mask.png.",
      ProcessMilkyWayInput, category="astro",
      decision=Decision("Dome and gradient removal (degree, strength), star reduction, "
                        "horizon and the prompt for the grading step.", "milky_way",
                        "rule plan"))
def process_milky_way_tool(inp: ProcessMilkyWayInput) -> dict[str, Any]:
    """Sky only (#77): sky from the plan's horizon or detected (stars + brightness, per
    column); removes the local dome first (anisotropic model, smoothed treeline, cubic
    natural-sky fit by height, subtracted in the dome's own colour), then the overall gradient
    (robust polynomial), optional star reduction: all stars equally, or with
    `keep_bright_stars` > 0 (0..0.2 of detected stars, typically 0.01) the brightest stay as
    they are with a smooth falloff and the rest dim by `star_reduction`, only within each
    star's footprint (scaled by brightness and measured FWHM); sky between stars is
    bit-identical (part of #95). Optional `soft_star_glow` diffuses compact stars ranked by
    flux. Set `glow_strength`, `small_star_fade`, `bright_fraction`, `taper` and
    `flux_preserving` in the plan. Default off. The feather goes only into the ground, scaled
    by sky fraction; ground beyond it is bit-identical; with no sky found nothing changes and
    `warnings` says so. Returns `sky`, `foreground` (mean change %, chroma shift),
    `star_reduction`, `warnings`, optional background/star/mask layers, and `next`:
    `prepare_edit` with the plan's prompt."""
    from lumora.ai.milky_way import MILKY_WAY_TASK, build_milky_way_request, execute_milky_way
    from lumora.ai.task import TaskError
    from lumora.core.frames import load_frames
    from lumora.core.io import write_output

    mask_path = inp.mask_path
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            src = inp.input_path or ctx["input_path"]
            mask_path = mask_path or ctx.get("mask_path")
            img = load_frames([src])[0].data
        else:
            if not inp.input_path:
                raise ValueError("give input_path or a prepared request")
            src = inp.input_path
            img = load_frames([src])[0].data
            req = build_milky_way_request(img, mask=_sky_mask_arg(mask_path, img.shape[:2]))
            plan, by = _decide(MILKY_WAY_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    layers = execute_milky_way(img, plan, _sky_mask_arg(mask_path, img.shape[:2]))
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(layers["result"], out, linear=inp.linear, source=src)),
        "decided_by": by, "plan": plan.model_dump(), **layers["report"]}
    if inp.save_layers:
        from lumora.core.frames import save_mask

        result["mask_path"] = str(save_mask(layers["mask"], out.with_name(
            f"{out.stem}_mask.png")))
        for name in ("background", "stars"):
            p = out.with_name(f"{out.stem}_{name}{out.suffix}")
            result[f"{name}_path"] = str(write_output(layers[name], p, linear=inp.linear,
                                                      source=src))
    import numpy as np

    from lumora.ai.checks import mask_metrics, region_metrics
    from lumora.core.io import to_display

    groups: dict[str, Any] = {}
    if layers["mask"] is not None and float(np.max(layers["mask"])) > 0:
        groups = {"regions": region_metrics(to_display(layers["result"]), layers["mask"]),
                  "mask": mask_metrics(layers["mask"])}
    result = _with_preview(result, "process_milky_way", layers["result"], out, inp.preview,
                           {"input_path": str(src)}, {"save_layers": inp.save_layers},
                           stretch_default=True, metrics=groups)
    result["next"] = {"tool": "prepare_edit", "input_path": result["output_path"],
                      "prompt": plan.grading_prompt}
    return result


# ---- star separation ------------------------------------------------------------------------

class SeparateStarsInput(BaseModel):
    input_path: str
    output_path: str = Field(..., description="Starless layer")
    stars_path: str | None = Field(None, description="Star layer (default <out>_stars)")
    fwhm_px: float = Field(3.0, ge=1, le=12, description="Typical star size in pixels")
    linear: bool = True


@tool("separate_stars", "Split a night sky into stars and the rest. "
      "Classical white top-hat, no model; starless + stars == input. Use it to look at "
      "or export the layers; to grade the nebula without touching the stars, set "
      "`stars.separate` in the edit instead (prepare_edit/submit_edit), which also gives the "
      "stars their own brightness, saturation and reduction. Returns both paths and the "
      "share of the light in the star layer.", SeparateStarsInput, category="astro")
def separate_stars_tool(inp: SeparateStarsInput) -> dict[str, Any]:
    """Star separation (#65): classic white top-hat (no model) splits a night image into
    starless + stars, starless + stars == input; for viewing or exporting layers. To grade
    nebulae without touching stars, set `stars.separate` in the edit (`prepare_edit` /
    `submit_edit`): colour, HSL, grading and local adjustments then act on the starless layer,
    stars follow global tone and curve with their own `brightness`, `saturation`, `reduction`,
    and are added back. Returns both layer paths and the stars' share of light."""
    from lumora.core.frames import load_frames
    from lumora.core.io import write_output
    from lumora.single.stars import separate_stars

    img = load_frames([inp.input_path])[0].data
    starless, stars = separate_stars(img, inp.fwhm_px)
    out = Path(inp.output_path)
    sp = Path(inp.stars_path) if inp.stars_path else out.with_name(
        f"{out.stem}_stars{out.suffix}")
    total = float(img.sum()) or 1.0
    return {"output_path": str(write_output(starless, out, linear=inp.linear,
                                            source=inp.input_path)),
            "stars_path": str(write_output(stars, sp, linear=inp.linear,
                                           source=inp.input_path)),
            "star_flux_pct": round(100.0 * float(stars.sum()) / total, 3)}


# ---- background extraction --------------------------------------------------------------

class PrepareBackgroundInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    input_path: str
    prompt: str | None = None
    mask_path: str | None = Field(None, description="Sky mask image (white = sky), e.g. "
                                  "process_milky_way's <out>_mask.png; default: detected")


@tool("prepare_background", "Start an AI decision on removing the background (light-"
      "pollution domes, gradients, vignetting) from a stacked, stitched or composited "
      "night sky. Returns spec_id, the residual gradient and vignetting estimate, the "
      "image stretched with the sky tinted and the background that "
      "would be subtracted. Decide, then call remove_background with the request and plan.",
      PrepareBackgroundInput, category="astro",
      decision=Decision("Whether and how strongly to remove the background, vignetting to "
                        "divide out, areas never sampled (Milky Way core), smoothness, "
                        "horizon.", "background",
                        "remove above 10 % residual; no vignetting division; nothing "
                        "without a sky"))
def prepare_background_tool(inp: PrepareBackgroundInput) -> dict[str, Any]:
    """Prepare a background extraction decision (#64) for any linear night image
    (`stack_astro`, `stitch_panorama`, `composite_meteors` outputs): stretched image with
    sampled sky in red + the surface to subtract, `residual_pct`, `vignette_estimate_pct`, sky
    fraction, empty-border fraction (panoramas); optional sky `mask_path`."""
    from lumora.ai import external
    from lumora.ai.background import BACKGROUND_TASK, build_background_request
    from lumora.ai.request import requests_root
    from lumora.core.frames import load_frames

    img = load_frames([inp.input_path], half_size=True)[0].data
    req = build_background_request(img, inp.prompt,
                                   _sky_mask_arg(inp.mask_path, img.shape[:2]))
    d = external.prepare(BACKGROUND_TASK, req, requests_root([inp.input_path]), context={
        "input_path": str(Path(inp.input_path).resolve()),
        "mask_path": str(Path(inp.mask_path).resolve()) if inp.mask_path else None})
    return external.describe(d, include_spec=inp.include_spec)


class RemoveBackgroundInput(BaseModel):
    input_path: str | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    mask_path: str | None = Field(None, description="Sky mask image (white = sky); "
                                  "default: the prepared request's, else detected")
    save_layers: bool = False
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("remove_background", "Remove light pollution and vignetting. Domes and gradients in "
      "the sky of any linear night image (a stack_astro, stitch_panorama or "
      "composite_meteors output): a smooth surface through star-clipped grid samples "
      "(following a dome into a corner; exclusion polygons keep the Milky Way core out), "
      "subtracted, and a cos^4 vignetting term divided out. The foreground and empty "
      "borders come back bit-exact. Plan from a prepare_background request, given directly, "
      "from a built-in provider or the rule fallback. Returns residual_gradient_pct "
      "before/after, the vignetting divided out and warnings. save_layers also writes "
      "<out>_background and <out>_mask.png.",
      RemoveBackgroundInput, category="astro",
      decision=Decision("Whether and how strongly to remove the background, vignetting to "
                        "divide out, areas never sampled, smoothness, horizon.",
                        "background", "rule plan"))
def remove_background_tool(inp: RemoveBackgroundInput) -> dict[str, Any]:
    """Sky only: the sky is cut into a grid; each cell takes a star-rejected median (empty
    borders, ground and excluded polygons are not sampled); cells clearly above their
    neighbours (small nebulae, bright clouds) are replaced from neighbours; lightly smoothed,
    linearly extrapolated to the corners and bicubically upscaled, so it follows a dome into a
    corner. Vignetting is a separate multiplicative term (cos⁴ radial, robust lower-envelope
    fit per radius; corner domes are not vignetting), divided before subtracting. Ground beyond
    the feather and empty borders are bit-identical. Returns `residual_gradient_pct`
    before/after, `vignette_pct` removed, `warnings`; `save_layers` writes `<out>_background`
    and `<out>_mask.png`."""
    from lumora.ai.background import BACKGROUND_TASK, build_background_request, execute_background
    from lumora.ai.task import TaskError
    from lumora.core.frames import load_frames
    from lumora.core.io import write_output

    mask_path = inp.mask_path
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            src = inp.input_path or ctx["input_path"]
            mask_path = mask_path or ctx.get("mask_path")
            img = load_frames([src])[0].data
        else:
            if not inp.input_path:
                raise ValueError("give input_path or a prepared request")
            src = inp.input_path
            img = load_frames([src])[0].data
            req = build_background_request(img, mask=_sky_mask_arg(mask_path, img.shape[:2]))
            plan, by = _decide(BACKGROUND_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    layers = execute_background(img, plan, _sky_mask_arg(mask_path, img.shape[:2]))
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(layers["result"], out, linear=inp.linear, source=src)),
        "decided_by": by, "plan": plan.model_dump(), **layers["report"]}
    if inp.save_layers:
        from lumora.core.frames import save_mask

        result["mask_path"] = str(save_mask(layers["mask"], out.with_name(
            f"{out.stem}_mask.png")))
        p = out.with_name(f"{out.stem}_background{out.suffix}")
        result["background_path"] = str(write_output(layers["background"], p,
                                                     linear=inp.linear, source=src))
    return _with_preview(result, "remove_background", layers["result"], out, inp.preview,
                         {"input_path": str(src)}, {"save_layers": inp.save_layers},
                         stretch_default=True)


# ---- emission nebulae (H-alpha) ------------------------------------------------------------

class EmissionGuide(Renamed):
    OLD_NAMES = {"guide": "guide_source"}

    guide_source: Literal["none", "file", "survey"] = Field(
        "none", description="Where H-alpha may be boosted: none (the whole sky), file (a "
        "0..1 weight image aligned with the photo) or survey (a HEALPix NESTED Galactic "
        "H-alpha map reprojected with a plate solution; only its shape is used)")
    guide_path: str | None = Field(None, description="guide_source=file: weight image (PNG/TIFF)")
    survey_path: str | None = Field(
        None, description="guide_source=survey: .npy or .fits HEALPix map, e.g. NASA LAMBDA "
        "lambda_halpha_fwhm06_0512.fits (Finkbeiner 2003); downloaded by the user")
    plate: dict[str, float] | None = Field(
        None, description="guide_source=survey: ra_deg, dec_deg, deg_per_px, rotation_deg, cx, cy, "
        "optional k1, norm_px, parity")
    horizon: list[list[float]] | None = Field(
        None, description="Horizon polyline [[x, y], ...] in 0..1; nothing below changes")
    mask_path: str | None = Field(None, description="Sky mask PNG (e.g. process_milky_way's "
                                                    "<out>_mask.png); nothing outside changes")
    exclude_low: float = Field(0.0, ge=0.0, le=0.9, description="Leave this fraction of the "
                               "image height above the horizon alone (lit low cloud, dome)")


class PrepareEmissionInput(EmissionGuide):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    input_path: str
    prompt: str | None = None


def _emission_inputs(g: EmissionGuide, shape: tuple[int, int]):
    """(guide weight | None, guide source, sky mask | None) for an image of `shape`."""
    from lumora.core.frames import read_mask

    guide = None
    if g.guide_source == "file":
        if not g.guide_path:
            raise ValueError("guide_source=file needs guide_path")
        guide = read_mask(Path(g.guide_path), shape)
    elif g.guide_source == "survey":
        if not (g.survey_path and g.plate):
            raise ValueError("guide_source=survey needs survey_path and plate")
        from lumora.single.emission import load_survey, survey_guide

        guide = survey_guide(load_survey(g.survey_path), g.plate, shape)
    sky = None
    if g.mask_path:
        sky = read_mask(Path(g.mask_path), shape)
    elif g.horizon:
        from lumora.ai.astro import horizon_to_mask

        h, w = shape
        sky = horizon_to_mask(g.horizon, h, w, feather_px=max(1.0, max(h, w) / 400))
    return guide, g.guide_source, sky


@tool("prepare_emission_nebulae", "Start an AI decision on whether and how strongly to bring "
      "out faint H-alpha emission nebulae (optional step, off by default). Returns "
      "spec_id, the red-excess SNR inside the guide, the photo "
      "stretched and the denoised red-excess map. Decide, then call enhance_emission_nebulae "
      "with the request and plan.", PrepareEmissionInput, category="astro",
      decision=Decision("H-alpha strength (0 = off .. 8).", "emission_nebulae",
                        "off without a guide or below SNR 3, else 4"))
def prepare_emission_tool(inp: PrepareEmissionInput) -> dict[str, Any]:
    """Prepare an H-alpha decision (optional, off by default): stretched photo + denoised
    red-excess map (inside the guide only), its `snr`, guide source (none / file / survey),
    continuum fit R = aG + bB + c."""
    from lumora.ai import external
    from lumora.ai.emission import EMISSION_TASK, build_emission_request
    from lumora.ai.request import requests_root
    from lumora.core.frames import load_frames

    img = load_frames([inp.input_path], half_size=True)[0].data
    guide, source, sky = _emission_inputs(inp, img.shape[:2])
    req = build_emission_request(img, guide, source, sky, inp.exclude_low, inp.prompt)
    ctx = {"input_path": str(Path(inp.input_path).resolve()),
           **inp.model_dump(exclude={"input_path", "prompt"})}
    d = external.prepare(EMISSION_TASK, req, requests_root([inp.input_path]), context=ctx)
    return external.describe(d, include_spec=inp.include_spec)


class EnhanceEmissionInput(EmissionGuide):
    input_path: str | None = None
    output_path: str
    strength: float | None = Field(None, ge=0.0, le=8.0, description="Set by the user: wins "
                                   "over any plan (0 = off)")
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    g_ratio: float = Field(0.10, ge=0.0, le=0.5, description="Green added per unit of red "
                           "(hue: deep red, not magenta)")
    b_ratio: float = Field(0.12, ge=0.0, le=0.5, description="Blue added per unit of red")
    save_layers: bool = False
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("enhance_emission_nebulae", "Optional H-alpha step. Linear sky data, after "
      "process_milky_way and before grading or meteor compositing: boosts the photo's own "
      "red excess over the continuum where the guide says emission exists (no survey pixel "
      "is ever written into the image), inside the sky. Strength from the user (`strength`, "
      "locked), a prepare_emission_nebulae request and plan, a built-in provider, or the "
      "rule (off without a guide). Returns strength, snr, clip_pct per channel, hue_deg of "
      "the boosted region and warnings (past 6.5 or above the SNR the result looks "
      "airbrushed). save_layers also writes <out>_added.", EnhanceEmissionInput,
      category="astro",
      decision=Decision("H-alpha strength (0 = off .. 8).", "emission_nebulae",
                        "off without a guide or below SNR 3, else 4"))
def enhance_emission_tool(inp: EnhanceEmissionInput) -> dict[str, Any]:
    """Boost only the photo's own red excess (#84): continuum fitted on a ~1/4-size starless
    proxy by noise-whitened total least squares (warm nebulae, light pollution and residual
    domes go to 0), denoise radius grows with strength, weighted by the guide, sky mask
    (`mask_path` or `horizon`) and a height gate (`exclude_low`); added to R with a little G/B
    (deep red, not magenta/orange). The guide only says where: survey data (e.g. Finkbeiner
    2003, user-downloaded, HEALPix NESTED galactic, `.npy` or `.fits`) is reprojected with a
    plate solution (`plate`) into a 0..1 weight and never written into pixels. Use after
    `process_milky_way`, before grading and meteor compositing. Returns strength, `snr`,
    `clip_pct` per channel, hue of the boost, `warnings` (strength > 6.5 or beyond the SNR
    looks painted); optional added layer."""
    from lumora.ai.emission import EMISSION_TASK, EmissionPlan, build_emission_request
    from lumora.ai.task import TaskError
    from lumora.core.frames import load_frames
    from lumora.core.io import write_output
    from lumora.single.emission import enhance_emission

    g: EmissionGuide = inp
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            src = inp.input_path or ctx["input_path"]
            g = EmissionGuide.model_validate({k: ctx[k] for k in EmissionGuide.model_fields
                                              if k in ctx})
            img = load_frames([src])[0].data
            guide, source, sky = _emission_inputs(g, img.shape[:2])
        else:
            if not inp.input_path:
                raise ValueError("give input_path or a prepared request")
            src = inp.input_path
            img = load_frames([src])[0].data
            guide, source, sky = _emission_inputs(g, img.shape[:2])
            if inp.strength is not None:
                plan, by = EmissionPlan(strength=inp.strength, reason="user"), "user"
            else:
                req = build_emission_request(img, guide, source, sky, g.exclude_low)
                plan, by = _decide(EMISSION_TASK, req, inp.plan, inp.provider,
                                   inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    if inp.request and inp.strength is not None:  # a user's strength is locked
        plan, by = EmissionPlan(strength=inp.strength, reason="user"), "user"
    out_img, added, rep = enhance_emission(img, plan.strength, guide, sky, inp.g_ratio,
                                           inp.b_ratio, g.exclude_low)
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(out_img, out, linear=inp.linear, source=src)),
        "decided_by": by, "plan": plan.model_dump(), "guide": source, **rep}
    if inp.save_layers:
        p = out.with_name(f"{out.stem}_added{out.suffix}")
        result["added_path"] = str(write_output(added, p, linear=inp.linear, source=src))
    return _with_preview(result, "enhance_emission_nebulae", out_img, out, inp.preview,
                         {"input_path": str(src), "guide": source},
                         {"g_ratio": inp.g_ratio, "b_ratio": inp.b_ratio,
                          "exclude_low": g.exclude_low}, stretch_default=True)
