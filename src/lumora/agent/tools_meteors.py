"""Meteors: detect, review and composite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_astro import _frame_mask_field
from lumora.agent.tools_common import (
    LENS_FIELD,
    LensInput,
    PreviewOpts,
    _decide,
    _from_request,
    _lens,
    _with_preview,
)
from lumora.multi.frame_checks import FrameMask
from lumora.multi.meteor_filters import CompositeFilters


class MeteorCandidateInput(BaseModel):
    id: str
    crop_path: str | None = None
    length_px: float
    frames_present: int = 1
    straightness: float = 1.0
    width_px: float = 2.0
    peak_brightness: float = 0.5
    brightness_profile: list[float] = []
    radiant_offset_deg: float | None = None
    direction_ok: bool | None = None


class ReviewMeteorsInput(BaseModel):
    candidates: list[MeteorCandidateInput] = Field(description="From detect_meteors")
    shower: str | None = Field(None, description="Name of the shower, e.g. Geminids")
    provider: str | None = None


@tool("review_meteors", "Classify detected streaks as meteor / plane / satellite / noise with "
      "the configured AI model (rule-based fallback). Returns one verdict per candidate.",
      ReviewMeteorsInput, category="astro",
      decision=Decision("Which detected streaks are meteors.", "meteor_review",
                        "length/straightness/frames rules"))
def review_meteors_tool(inp: ReviewMeteorsInput) -> dict[str, Any]:
    """Judge candidates with a built-in model (no request folder)"""
    from pathlib import Path

    from lumora.ai.meteor import MeteorReviewRequest, review_meteors
    from lumora.ai.providers import build_chain
    from lumora.multi.meteor_filters import MeteorCandidate

    cands = []
    for c in inp.candidates:
        data = c.model_dump(exclude={"crop_path"})
        crop = Path(c.crop_path).read_bytes() if c.crop_path else b""
        cands.append(MeteorCandidate(crop_jpeg=crop, **data))
    review, results = review_meteors(MeteorReviewRequest(candidates=cands, shower=inp.shower),
                                     build_chain(inp.provider, task="meteor_review"))
    return {"verdicts": [v.model_dump() for v in review.verdicts],
            "providers": sorted({r.provider for r in results})}


class DetectMeteorsInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str]
    shower: str | None = Field(None, description="Shower name or IMO code (geminids, GEM); "
                               "default: the one active at the capture time")
    max_side: int | None = Field(
        None, description="Detect on frames downscaled to this size; default (null) is full "
                          "resolution, which finds faint, short meteors a downscale loses")
    sensitivity: float = Field(5.0, description=(
        "Least brightness over the noise; lower finds fainter streaks and more false ones"))
    background_path: str | None = Field(
        None, description="Background image (e.g. the stack) to detect against; needed for "
                          "a single frame, optional otherwise")
    horizon_margin: float = Field(0.03, ge=0.0, le=0.2,
                                  description="Widen the sky mask by this fraction of the "
                                              "height for detection only")
    device: str | None = Field(None, description="auto / cpu / cuda / mps; defaults to "
                               "LUMORA_DEVICE or auto (CUDA if available, otherwise CPU)")
    plate_solve: bool = Field(False, description="Plate-solve a sky-only stack (ASTAP or "
                              "astrometry.net, installed by the user) to place the radiant "
                              "and measure each streak's radiant_offset_deg")
    solver: str | None = Field(None, description="astap or astrometry; default: the first "
                               "installed")
    wcs_path: str | None = Field(None, description="A .wcs file from your own plate solve "
                                 "of this frame (instead of plate_solve)")
    fov_deg: float | None = Field(None, gt=0, description="Field width hint for the solver")
    capture_time: str | None = Field(None, description="UTC capture time (ISO 8601) when "
                                     "EXIF has none; picks the shower and its radiant drift")
    frame_masks: list[FrameMask] | None = _frame_mask_field()


@tool("detect_meteors", "Find streaks (meteors, planes, satellites, noise) in a night-sky "
      "sequence of any length (a single frame needs background_path) and prepare a review: "
      "returns candidates, measurements, spec_id and up to two numbered crop sheets. "
      "Numeric hints replace obvious aircraft and satellite crops. See `detection` (noise, "
      "candidates per pass). Detection runs at full resolution, tile by tile. Label each "
      "candidate, then call prepare_meteor_composite (or composite_meteors) with this "
      "request and your review.", DetectMeteorsInput, category="astro",
      decision=Decision("What each streak is: meteor, plane, satellite or noise.",
                        "meteor_review", "length/straightness/frames/blink rules"))
def detect_meteors_tool(inp: DetectMeteorsInput) -> dict[str, Any]:
    """Find streaks in a sequence (each frame minus the median of its neighbours, long straight
    components); measure length / width / straightness / light curve / frames present; write a
    `meteor_review` request (stretched crops on numbered sheets). Full resolution in tiles by
    default, keeping only a few frames of luminance in memory; a second matched-filter pass
    finds faint thin meteors a few sigma above noise. Any sequence length (2+ frames use
    neighbours, a single frame needs `background_path`, e.g. a stack); the sky mask is relaxed
    by `horizon_margin` (default 3 % of height) so meteors at the horizon reach review.
    `detection` reports resolution, per-frame noise, candidates per pass and the `device`. The
    `device` argument overrides `LUMORA_DEVICE`; auto selects CUDA for frame medians when
    available and CPU otherwise. MPS can be requested explicitly. Optional radiant (#79):
    `plate_solve: true` sends a downscaled, sky-only, metadata-free 16-bit FITS stack to the
    user's own ASTAP or astrometry.net `solve-field` (subprocess), or pass `wcs_path`; the
    shower catalogue (IMO major showers, `shower` or chosen by capture date, with daily drift)
    places the radiant, and each candidate gets `radiant_offset_deg` and `direction_ok`.
    Without a solve, the intersection of streak lines (≥ 3 agreeing) is used, with a note in
    `radiant.warnings`. Each candidate also has `snr` and `taper` (ends dimmer than the middle:
    satellites ~0, meteors ≥ 0.3). `frame_masks` (as in `stack_astro`): streaks centred in a
    frame's mask are listed in `masked_out` and never composited."""
    from lumora.ai import external
    from lumora.ai.meteor import MAX_PER_REQUEST, METEOR_REVIEW, MeteorReviewRequest
    from lumora.ai.request import requests_root
    from lumora.core.frames import save_mask
    from lumora.multi.meteors import detect_in_files, meteor_device, to_candidates

    device = meteor_device(inp.device)  # validate before reading any frame
    det = detect_in_files(inp.files, max_side=inp.max_side, sensitivity=inp.sensitivity,
                          background_path=inp.background_path,
                          horizon_margin=inp.horizon_margin, device=device)
    frames, thumbs, mask, report, scale = (det.frames, det.thumbs, det.sky_mask, det.report,
                                           det.scale)
    h, w = det.shape
    streaks = det.streaks
    masked_out: list[str] = []
    if inp.frame_masks:
        from lumora.multi.frame_checks import frame_masks

        th, tw = thumbs[0].shape[:2]
        hidden = frame_masks(inp.frame_masks, len(frames), (th, tw))

        def is_hidden(s) -> bool:
            m = hidden.get(s.frame)
            if m is None:
                return False
            cx, cy = s.center  # detection pixels -> thumbnail pixels
            return bool(m[min(th - 1, int(cy / scale / h * th)),
                          min(tw - 1, int(cx / scale / w * tw))])

        masked_out = [s.id for s in streaks if is_hidden(s)]
        streaks = [s for s in streaks if s.id not in set(masked_out)]
    total = len(streaks)
    streaks = sorted(streaks, key=lambda s: -(s.peak * s.length_px))[:MAX_PER_REQUEST]
    streaks.sort(key=lambda s: (s.frame, s.x0))
    req = MeteorReviewRequest(candidates=to_candidates(streaks, frames), shower=inp.shower)
    radiant = None
    if inp.plate_solve or inp.wcs_path:
        radiant = _shower_radiant(inp, thumbs, mask, streaks, scale, (h, w))
        for c, fit in zip(req.candidates, radiant.pop("fits"), strict=True):
            if fit is not None:
                c.radiant_offset_deg, c.direction_ok = fit.offset_deg, fit.direction_ok
        req.shower = req.shower or radiant.get("shower")
    full_streaks = [s.scaled(1 / scale).to_dict() for s in streaks]
    d = external.prepare(METEOR_REVIEW, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "streaks": full_streaks,
        "sky_mask": "sky_mask.png"})
    save_mask(mask, d / "sky_mask.png")
    info = external.describe(d, include_spec=inp.include_spec)
    info["candidates"] = [{**{k: s[k] for k in ("id", "frame", "length_px", "frames_present",
                                                 "straightness")},
                           "radiant_offset_deg": c.radiant_offset_deg,
                           "direction_ok": c.direction_ok}
                          for s, c in zip(full_streaks, req.candidates, strict=True)]
    info["detected"] = total
    if inp.frame_masks:
        info["masked_out"] = masked_out
    info["detection"] = {**report, "scale": round(scale, 5)}
    info["radiant"] = radiant
    return info


def _shower_radiant(inp: DetectMeteorsInput, thumbs, mask, streaks, scale: float,
                    full_shape: tuple[int, int]) -> dict[str, Any]:
    """Place the shower radiant (plate solution or WCS file; else where the streak lines
    meet) and measure each streak against it. Returns the report plus 'fits'."""
    from datetime import datetime

    import numpy as np

    from lumora.core.exif import read_exif
    from lumora.core.wcs import Wcs
    from lumora.engines.platesolve import pick_solver, solve_image
    from lumora.multi.radiant import (
        active_showers,
        find_shower,
        line_radiant,
        offset_px,
        radiant_at,
        radiant_offset,
    )

    warnings: list[str] = []
    when = None
    if inp.capture_time:
        when = datetime.fromisoformat(inp.capture_time)
    else:
        when = read_exif(Path(inp.files[0])).get("captured_at")
        if when is not None:
            warnings.append("capture time from EXIF (camera clock, time zone unknown)")
    shower = find_shower(inp.shower) if inp.shower else None
    if shower is None and when is not None:
        active = active_showers(when)
        shower = active[0] if active else None
    if shower is None:
        warnings.append("no shower: give `shower` or a capture time inside a shower's "
                        "activity")
    dw = round(full_shape[1] * scale)  # detection width: streaks are in these pixels
    wcs, source = None, None
    try:
        if inp.wcs_path:
            w = Wcs.read(inp.wcs_path)
            wcs, source = w.scaled(dw / w.width), "wcs_file"
        else:
            solver = pick_solver(inp.solver)
            wcs, err = solve_image(np.median(np.stack(thumbs), axis=0), solver, mask,
                                   inp.fov_deg)
            if wcs is not None:
                wcs, source = wcs.scaled(dw / wcs.width), "plate_solve"
            if err:
                warnings.append(err)
    except (OSError, ValueError) as e:
        warnings.append(f"WCS unusable: {e}")
    segs = [(s.x0, s.y0, s.x1, s.y1) for s in streaks]
    out: dict[str, Any] = {"shower": shower.code if shower else None, "source": None,
                           "warnings": warnings}
    if wcs is not None and shower is not None:
        ra, dec = radiant_at(shower, when)
        x, y, front = wcs.world_to_pixel(ra, dec)
        out.update(source=source, ra=round(ra, 3), dec=round(dec, 3),
                   in_front=bool(front))
        if front:
            out.update(x=round(float(x) / scale, 1), y=round(float(y) / scale, 1))
        out["fits"] = [radiant_offset(wcs, s, (ra, dec)) for s in segs]
        return out
    pt = line_radiant(segs)
    if pt is None:
        warnings.append("radiant unknown: fewer than 3 streaks point back to one place")
        out["fits"] = [None] * len(segs)
        return out
    warnings.append("using the radiant where the streak lines meet (image plane, less "
                    "exact than a plate solution)")
    out.update(source="lines", x=round(pt[0] / scale, 1), y=round(pt[1] / scale, 1))
    out["fits"] = [offset_px(s, pt) for s in segs]
    return out


def _review_and_streaks(review_request: str, review: dict[str, Any] | None):
    """Validated (or rule) meteor review plus the detection context of a review request."""
    from lumora.ai import external
    from lumora.multi.meteors import Streak

    task, req, ctx = external.load(review_request)
    if review is None:
        verdicts, by = task.fallback(req), "rule"
    else:
        _, _, verdicts, ctx = external.submit(review_request, review)
        by = None
    streaks = [Streak(**s) for s in ctx["streaks"]]
    ctx = {**ctx, "measured": list(req.candidates)}
    return verdicts, by, streaks, ctx


def _filters_field():
    return Field(None, description="Your filter values (locked: a plan cannot change them): "
                 "shower_only, radiant_tolerance_deg, min_length_px, min_snr, max_count, "
                 "exclude_labels")


class PrepareCompositeInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    review_request: str
    review: dict[str, Any] | None = Field(None, description="The answer for review_request")
    base_path: str = Field(description="The picture the meteors go onto")
    prompt: str | None = None
    filters: CompositeFilters | None = _filters_field()
    lens: LensInput | None = Field(None, description=LENS_FIELD)


@tool("prepare_meteor_composite", "After reviewing a detect_meteors request: validate the "
      "review and prepare the composite decision. Returns spec_id, the reviewed "
      "candidates and an overview of the base image with every streak numbered. Decide, "
      "then call composite_meteors with this request and plan.", PrepareCompositeInput,
      category="astro",
      decision=Decision("Which meteors to composite, blend mode, brightness and sky "
                        "registration.",
                        "meteor_composite", "all meteors reviewed with confidence >= "
                                                 "0.5, lighten, brightness 1; wide-angle "
                                                 "registration when the rigid one misses "
                                                 "the corners by 1 px"))
def prepare_meteor_composite_tool(inp: PrepareCompositeInput) -> dict[str, Any]:
    """Validate the AI's review (or apply the rule), draw all numbered candidates on the base
    image, measure how far a rigid registration misses in the corners, prepare the composite
    decision; each candidate has `snr`, `flux`, `radiant_offset_deg`, `direction_ok`. User
    `filters` are stored in the request and shown to the model as locked."""
    from lumora.ai import external
    from lumora.ai.meteor_composite import COMPOSITE_TASK, build_composite_request
    from lumora.core.raw import load

    verdicts, by, streaks, ctx = _review_and_streaks(inp.review_request, inp.review)
    base = load(Path(inp.base_path)).data
    user = inp.filters.model_dump(exclude_none=True) if inp.filters else {}
    req = build_composite_request(base, streaks, verdicts, inp.prompt, ctx["measured"], user,
                                  **_composite_sky(inp.review_request, ctx, base, inp.lens))
    d = external.prepare(COMPOSITE_TASK, req, Path(inp.review_request).parent, context={
        "review_request": str(Path(inp.review_request).resolve()),
        "base_path": str(Path(inp.base_path).resolve()), "review_by": by or "external",
        "filters": user, "lens": inp.lens.model_dump() if inp.lens else None})
    return external.describe(d, include_spec=inp.include_spec)


def _composite_sky(review_request: str, det: dict[str, Any], base, spec: LensInput | None
                   ) -> dict[str, Any]:
    """What registering meteor frames to the base needs: the frames (loaded on demand), the
    sky mask and the lens."""
    from lumora.core.exif import read_exif
    from lumora.core.frames import LazyFrames, read_mask

    return {"frames": LazyFrames(det["files"]),
            "sky_mask": read_mask(Path(review_request) / det["sky_mask"], base.shape[:2]),
            "lens": _lens(spec, read_exif(Path(det["files"][0])), base.shape[:2])}


class CompositeMeteorsInput(BaseModel):
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    review_request: str | None = None
    review: dict[str, Any] | None = Field(None, description="The answer for review_request")
    base_path: str | None = Field(None, description="The picture the meteors go onto")
    provider: str | None = None
    decided_by: str = "external-agent"
    meteor_gains: dict[str, float] | None = Field(
        None, description="Per-meteor brightness the photographer set by hand (id -> gain, "
                          "0..4, 1 = as captured). Only from the user, never from a plan; "
                          "it replaces the plan's global brightness for that meteor.")
    filters: CompositeFilters | None = _filters_field()
    include_ids: list[str] = Field([], description="Candidates to composite whatever the "
                                   "plan and filters say")
    exclude_ids: list[str] = Field([], description="Candidates never to composite")
    lens: LensInput | None = Field(None, description=LENS_FIELD)
    linear: bool = True
    layers_path: str | None = Field(None, description="Also write a layered 16-bit .psd: the "
                                    "base and every meteor on its own layer")
    preview: PreviewOpts | None = PreviewOpts()


@tool("composite_meteors", "Blend the chosen meteors onto a base image (usually the "
      "stack_astro result), each registered to it on the stars, from its own frame's "
      "pixels at the brightness it was captured with (frames normalised to the base "
      "exposure). Plan from a "
      "prepare_meteor_composite request, or from review_request (+ review, else rules) and "
      "base_path with a direct plan, a built-in provider or the rule fallback. Returns "
      "per-meteor photometry: measured flux, flux in the output and whether the ratio "
      "between meteors was kept. Filters (shower members only, minimum length and snr, "
      "labels, brightest N) narrow the plan's choice; your filter values are locked, and "
      "every dropped meteor is listed with its reason. `registration`: star offsets in px "
      "when the plan registers through the lens (wide).",
      CompositeMeteorsInput, category="astro",
      decision=Decision("Which meteors to composite, blend mode, brightness and sky "
                        "registration.", "meteor_composite", "rule plan"))
def composite_meteors_tool(inp: CompositeMeteorsInput) -> dict[str, Any]:
    """Register selected meteors onto the base (usually the `stack_astro` result) by stars and
    add only the meteor itself (the frame minus its neighbours' median, original pixels inside
    the measured streak; nothing drawn), not that frame's sky or stars. Each frame is scaled to
    the base exposure by sky brightness, keeping meteors' relative brightness; the plan sets
    one global brightness; per-meteor `meteor_gains` are user-only and unaffected by it.
    Returns per-meteor measured and output flux. Wide-angle frames can go through the lens
    (`registration: wide`, as in `stack_astro`), scaled by the local change of area so each
    meteor keeps its total light. Filters (#62): `filters: {shower_only, radiant_tolerance_deg
    (default 10), min_length_px, min_snr, max_count (brightest N by flux), exclude_labels}`
    filter the plan's selection; user values are locked (`locked_filters`); `include_ids` /
    `exclude_ids` force keep / drop. Every dropped meteor has a reason in `dropped`
    (`off_radiant`, `wrong_direction`, `too_short`, `too_faint`, `label`, `max_count`,
    `user_excluded`); with an unknown radiant `shower_only` does nothing and says so. Nothing
    is filtered by default."""
    from lumora.ai import external
    from lumora.ai.meteor_composite import COMPOSITE_TASK, build_composite_request, select_meteors
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output
    from lumora.core.raw import load
    from lumora.multi.meteor_filters import effective_filters
    from lumora.multi.meteors import composite_meteors_report

    user = inp.filters
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            review_request, base_path = ctx["review_request"], ctx["base_path"]
            _, _, streaks, det = _review_and_streaks(review_request, None)
            base = load(Path(base_path)).data
            req = external.load(inp.request)[1]
            if user is None and ctx.get("filters"):
                user = CompositeFilters.model_validate(ctx["filters"])
            spec = inp.lens or (LensInput(**ctx["lens"]) if ctx.get("lens") else None)
            sky = _composite_sky(review_request, det, base, spec)
        else:
            if not (inp.review_request and inp.base_path):
                raise ValueError("give a prepared request, or review_request and base_path")
            review_request, base_path = inp.review_request, inp.base_path
            verdicts, _, streaks, det = _review_and_streaks(review_request, inp.review)
            base = load(Path(base_path)).data
            sky = _composite_sky(review_request, det, base, inp.lens)
            req = build_composite_request(
                base, streaks, verdicts, measured=det["measured"],
                locked_filters=user.model_dump(exclude_none=True) if user else None, **sky)
            plan, by = _decide(COMPOSITE_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    filters, locked = effective_filters(plan.filters, user)
    include, dropped, warnings = select_meteors(plan.include, req.candidates, filters,
                                                inp.include_ids, inp.exclude_ids)
    rows: list[dict[str, Any]] = []
    cuts: list[Any] = []

    def keep(name, top, left, pixels, m):
        from lumora.core.psd import PsdLayer

        cuts.append(PsdLayer(name, pixels, m, top, left, group="Meteors"))

    if inp.layers_path and Path(inp.layers_path).suffix.lower() != ".psd":
        return {"rejected": True, "reason": "layers_path must end in .psd"}
    try:
        out, report = composite_meteors_report(
            base, sky["frames"], streaks, sky["sky_mask"], include=include, blend=plan.blend,
            brightness=plan.brightness, overrides=inp.meteor_gains,
            on_layer=keep if inp.layers_path else None,
            registration=plan.registration, lens=sky["lens"], registered=rows)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
    path = write_output(out, Path(inp.output_path), linear=inp.linear, source=base_path)
    result = {"output_path": str(path), "decided_by": by, "plan": plan.model_dump(),
              "included": include, "dropped": dropped, "filters": filters,
              "locked_filters": locked, "warnings": warnings,
              "meteor_gains": dict(inp.meteor_gains or {}),
              "meteors": [m.to_dict() for m in report]}
    if rows:
        from lumora.multi.skywarp import summary

        result["registration"] = summary(rows)
    if inp.layers_path:
        from lumora.core.psd import PsdLayer, write_layered_psd

        dst = Path(inp.layers_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            result["layers_path"] = str(write_layered_psd(
                [PsdLayer("Base", base), *cuts], dst, out, source=base_path))
        except (RuntimeError, ValueError) as e:
            warnings.append(f"no layered file: {e}")
    return _with_preview(result, "composite_meteors", out, path, inp.preview,
                         {"review_request": str(review_request),
                          "base_path": str(base_path)},
                         {"meteor_gains": dict(inp.meteor_gains or {}),
                          "filters": user.model_dump(exclude_none=True) if user else {},
                          "include_ids": inp.include_ids, "exclude_ids": inp.exclude_ids},
                         stretch_default=True)
