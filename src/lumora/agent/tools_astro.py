"""Night-sky sequences: stacking, sky alignment across cameras, star trails."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import (
    LENS_FIELD,
    CalibrationInput,
    LensInput,
    PrepareFramesInput,
    PreviewOpts,
    _calibration,
    _calibration_context,
    _calibration_field,
    _calibration_report,
    _decide,
    _from_request,
    _lens,
    _small_sequence,
    _with_preview,
)
from lumora.multi.frame_checks import FrameMask


def _frame_mask_field():
    return Field(None, description="Parts of single frames to leave out (a car light in one "
                 "frame): [{frame, polygons: [[[x, y], ...]] in 0..1, or mask_path}]")


class PrepareAstroInput(PrepareFramesInput):
    lens: LensInput | None = Field(None, description=LENS_FIELD)
    frame_masks: list[FrameMask] | None = _frame_mask_field()
    calibration: CalibrationInput | None = _calibration_field()


@tool("prepare_astro_stack", "Start an AI decision on how to stack night-sky sub-exposures. "
      "Returns spec_id, per-frame star count/FWHM/elongation/background and self-checks "
      "(registration: how far a rigid warp misses in the corners, exposure_ev, "
      "ground_shift_px for a moved tripod, ground_ev/glare_pct for car lights), "
      "a contact sheet of stretched frames and the reference frame with "
      "the detected sky tinted. Decide, then call stack_astro with the request and plan.",
      PrepareAstroInput, category="astro",
      decision=Decision("Frames to reject, reference, rejection method, sky/ground split, "
                        "horizon and sky registration.", "astro_stack",
                        "reject outlier frames; sigma clip; automatic sky mask; "
                        "wide-angle registration when the rigid one misses the corners by 1 px"))
def prepare_astro_stack_tool(inp: PrepareAstroInput) -> dict[str, Any]:
    """Prepare an astro-stack decision: stretched contact sheet, reference frame + auto sky
    mask, per-frame stars / FWHM / elongation / background / noise, how many pixels a rigid
    registration misses in the centre, edges and corners (`registration`, on the frames that
    moved most), and checks (#83): `exposure_ev` (sky vs sequence median), `ground_shift_px`
    (tripod bumped), `ground_ev` / `glare_pct` (car lights, headlamps). `frame_masks` mask
    parts of single frames; the request lists which frames have masks."""
    from lumora.ai import external
    from lumora.ai.astro import ASTRO_TASK, build_astro_request
    from lumora.ai.request import requests_root
    from lumora.core.calibrate import CalibrationError
    from lumora.core.frames import load_frames
    from lumora.core.raw import is_raw
    from lumora.multi.frame_checks import frame_masks

    try:
        frames = load_frames(inp.files, half_size=True, calibration=_calibration(inp.calibration))
    except CalibrationError as e:
        return {"rejected": True, "reason": str(e)}
    masked = sorted(frame_masks(inp.frame_masks, len(frames), frames[0].shape[:2]))
    req = build_astro_request([f.data for f in frames], inp.prompt, masked=masked,
                              lens=_lens(inp.lens, frames[0].exif, frames[0].shape),
                              px_scale=2.0 if is_raw(inp.files[0]) else 1.0)
    d = external.prepare(ASTRO_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files],
        "frame_masks": [m.model_dump(mode="json") for m in inp.frame_masks or []],
        "lens": inp.lens.model_dump() if inp.lens else None,
        **_calibration_context(inp.calibration)})
    return external.describe(d, include_spec=inp.include_spec)


class StackAstroInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    lens: LensInput | None = Field(None, description=LENS_FIELD)
    save_layers: bool = False
    sky_only: bool = Field(False, description="Register everything on the stars, whatever the "
                           "plan says: the land comes from its own picture (join_sky)")
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()
    # None: LUMORA_DEVICE, else the GPU when there is one ("auto"); "cpu" = exact CPU path
    device: str | None = None
    frame_masks: list[FrameMask] | None = _frame_mask_field()
    calibration: CalibrationInput | None = _calibration_field()


@tool("stack_astro", "Stack night-sky sub-exposures: register the sky on stars, reject "
      "outliers (planes, satellites, noise), stack the foreground separately and blend. "
      "Plan from a prepare_astro_stack request, given directly, from a built-in provider, "
      "or the rule fallback (which also rejects exposure outliers, a moved tripod and car "
      "lights, with a reason per frame in plan.exclude_reasons). frame_masks leave parts of "
      "single frames out. Wide lenses, whose corners a rigid warp misses, are registered "
      "through the lens (`registration`: star offsets in px). save_layers also writes "
      "<out>_sky, <out>_ground and <out>_matte.png "
      "(soft sky mask for sky-only steps). Runs on the "
      "GPU when there is one (device: auto/cpu/cuda/mps, default LUMORA_DEVICE or auto).",
      StackAstroInput, category="astro",
      decision=Decision("Frames to reject, reference, rejection method, sky/ground split, "
                        "horizon and sky registration.", "astro_stack", "rule plan"))
def stack_astro_tool(inp: StackAstroInput) -> dict[str, Any]:
    """Sky registered on stars (phase correlation + ECC, sky only) + sigma-clipped stack,
    ground stacked untracked, feathered blend; wide lenses (#78): one rotation and shift cannot
    align the corners, so with `registration: wide` in the plan the rotation is found on the
    star sphere through the lens (`lens`, default from EXIF, crop factor included) plus a
    smooth field of local shifts (refraction, distortion; needs `lumora[astro]`), and
    `registration` returns the worst star offsets before and after; optional separate
    sky/ground layers and the soft sky mask (`matte_path`, usable as `mask_path` of sky-only
    steps). Frames are held as float16 and computed in float32 strips, so memory does not grow
    with frame count. Uses the GPU by default when there is one (`device`: auto/cpu/cuda/mps,
    default `LUMORA_DEVICE`, else auto) and returns the `device` used. `frame_masks: [{frame,
    polygons: [[[x, y], ...]] (0..1) or mask_path}]` removes an area from one frame only: each
    overlap pattern is re-stacked without the masked frames and pasted back, identical to
    stacking without that frame inside the area and unchanged outside; at most 8 patterns; the
    reference cannot be masked. Masks use that frame's pixel coordinates; draw them a little
    larger in the sky."""
    from lumora.accel.device import compute_device
    from lumora.ai.astro import ASTRO_TASK, build_astro_request, execute_astro
    from lumora.ai.task import TaskError
    from lumora.core.calibrate import CalibrationError
    from lumora.core.exif import read_exif
    from lumora.core.frames import load_compact, save_mask
    from lumora.core.io import write_output
    from lumora.multi.frame_checks import frame_masks

    device = compute_device(inp.device)  # fail before loading any frame
    specs = inp.frame_masks
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            cal = _calibration(inp.calibration, ctx)
            frames, paths = load_compact(inp.files or ctx["files"], calibration=cal)
            if specs is None:
                specs = [FrameMask.model_validate(m) for m in ctx.get("frame_masks", [])]
            masks = frame_masks(specs, len(frames), frames[0].shape[:2])
            spec = inp.lens or (LensInput(**ctx["lens"]) if ctx.get("lens") else None)
            lens = _lens(spec, read_exif(paths[0]), frames[0].shape[:2])
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            # float16 in memory, float32 math (owner decision 2026-12-15)
            cal = _calibration(inp.calibration)
            frames, paths = load_compact(inp.files, calibration=cal)
            masks = frame_masks(specs, len(frames), frames[0].shape[:2])
            lens = _lens(inp.lens, read_exif(paths[0]), frames[0].shape[:2])
            req = build_astro_request(frames, masked=sorted(masks), sky_only=inp.sky_only,
                                      lens=lens)
            plan, by = _decide(ASTRO_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except (TaskError, CalibrationError) as e:
        return {"rejected": True, "reason": str(e)}
    if inp.sky_only:
        plan = plan.model_copy(update={"separate_ground": False})
    rows: list[dict[str, Any]] = []
    layers = execute_astro(frames, plan, masks, device=device, sky_only=inp.sky_only,
                           lens=lens, report=rows)
    out = Path(inp.output_path)
    src = paths[0]
    result = {"output_path": str(write_output(layers["composite"], out, linear=inp.linear,
                                              source=src)),
              "decided_by": by, "plan": plan.model_dump(), "device": device}
    _calibration_report(result, cal)
    if "skyline" in layers:
        result["skyline"] = layers["skyline"]
    if rows:
        from lumora.multi.skywarp import summary

        result["registration"] = summary(rows)
    if inp.save_layers:
        for name in ("sky", "ground"):
            p = out.with_name(f"{out.stem}_{name}{out.suffix}")
            result[f"{name}_path"] = str(write_output(layers[name], p, linear=inp.linear,
                                                      source=src))
        if "matte" in layers:
            result["matte_path"] = str(save_mask(layers["matte"], out.with_name(
                f"{out.stem}_matte.png")))
    import numpy as np

    from lumora.ai.checks import star_metrics

    ref = np.asarray(frames[min(max(plan.reference, 0), len(frames) - 1)], np.float32)
    merge = {"frames": len(frames),
             "rejected_pct": round(100.0 * len(set(plan.exclude)) / max(len(frames), 1), 1)}
    return _with_preview(result, "stack_astro", layers["composite"], out, inp.preview,
                         {"files": [str(p) for p in paths]},
                         {"save_layers": inp.save_layers}, stretch_default=True,
                         metrics={"stars": star_metrics(layers["composite"], ref),
                                  "merge": merge})


# ---- sky alignment across cameras --------------------------------------------------------

class SkyFrameSpec(LensInput):
    path: str


class AlignSkyInput(BaseModel):
    frames: list[SkyFrameSpec] = Field(min_length=1, description=(
        "One entry per sky, the first is the reference"))
    output_path: str = Field(description="JSON file to write the alignment to")
    reference: int | None = Field(None, description="Index of the reference frame; "
                                  "default: the widest lens")
    fit_k1: bool = Field(True, description="Also fit the lens distortion of each frame")
    max_side: int = Field(2400, ge=400, description="Stars are found on a copy this size")


@tool("align_sky", "Match night skies of different cameras or lenses. Rectilinear "
      "or fisheye, tracked or not: one shared sky by star patterns. Writes "
      "a JSON alignment: per frame the refined lens (projection, focal length in pixels, "
      "distortion) and the rotation into the reference frame's camera, with matched star "
      "counts and residuals. Frames that share no stars with the rest are reported "
      "unsolved. Measurement only: the lens projection and focal length are inputs.",
      AlignSkyInput, category="astro")
def align_sky_tool(inp: AlignSkyInput) -> dict[str, Any]:
    """Align frames of different cameras and lenses (rectilinear or fisheye, tracked or not)
    onto one sky by star patterns: per frame the refined lens (projection, focal length in
    pixels, distortion k1) and the rotation into the reference camera, written as JSON; frames
    sharing no stars with the rest are marked unsolved. Measures only; projection and focal
    length are inputs."""
    import json

    import cv2

    from lumora.core.raw import load
    from lumora.multi.skymap import align_sky, find_stars

    stars, lenses, files = [], [], []
    for spec in inp.frames:
        frame = load(Path(spec.path))
        h, w = frame.shape
        lens = _lens(spec, frame.exif, frame.shape)
        if lens is None:
            raise ValueError(f"{spec.path}: no focal length in EXIF; give focal_mm")
        s = min(1.0, inp.max_side / max(h, w))
        img = frame.data if s == 1.0 else cv2.resize(
            frame.data, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        xy = find_stars(img)
        xy[:, :2] = (xy[:, :2] + 0.5) / s - 0.5  # back to full-size pixel centres
        stars.append(xy)
        lenses.append(lens)
        files.append(str(Path(spec.path).resolve()))
    al = align_sky(stars, lenses, inp.reference, fit_k1=inp.fit_k1)
    doc = {"files": files, **al.to_json()}
    out = Path(inp.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    return {"output_path": str(out), "reference": al.reference,
            "solved": sum(f.solved for f in al.frames), "frames": [
                {"file": files[f.index], "solved": f.solved,
                 "solved_against": f.solved_against, "matched_stars": f.matched_stars,
                 "rms_px": None if f.rms_px is None else round(f.rms_px, 3),
                 "focal_px": round(f.lens.focal_px, 2), "k1": round(f.lens.k1, 5),
                 "pointing": f.pointing(), "note": f.note} for f in al.frames]}


# ---- star trails -------------------------------------------------------------------------

@tool("prepare_star_trails", "Start an AI decision on how to blend a night sequence into "
      "star trails. Returns spec_id, per-frame sky background/stars/streaks, sky motion "
      "against star arc length (dotted trails), a contact sheet and a "
      "plain lighten blend with the detected sky tinted. Decide, then call "
      "stack_star_trails with the request and plan.", PrepareFramesInput, category="astro",
      decision=Decision("Frames to drop, gap filling, levelling, fade (comet look), "
                        "foreground source and horizon.", "star_trails",
                        "drop bright-sky frames; fill gaps when arcs do not join; level; "
                        "median foreground"))
def prepare_star_trails_tool(inp: PrepareFramesInput) -> dict[str, Any]:
    """Prepare a star-trails decision: numbered contact sheet + a straight lighten of the whole
    sequence (sky tinted), per-frame sky background / stars / streaks, star motion between
    frames vs arc length per frame (gaps), hours and degrees captured."""
    from lumora.ai import external
    from lumora.ai.request import requests_root
    from lumora.ai.star_trails import STAR_TRAILS_TASK, build_star_trails_request

    small, meta = _small_sequence(inp.files, max_side=1024)
    req = build_star_trails_request(small, inp.prompt, full_size=_full_size(inp.files[0]),
                                    exif=[m.exif for m in meta])
    d = external.prepare(STAR_TRAILS_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files]})
    return external.describe(d, include_spec=inp.include_spec)


def _full_size(path: str) -> tuple[int, int]:
    from lumora.core.raw import load

    return load(Path(path)).data.shape[:2]


class StackStarTrailsInput(BaseModel):
    device: str | None = None
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    linear: bool = True
    target_degrees: float | None = Field(
        None, gt=0, le=360, description="Wanted trail angle: reports the shooting time it needs")
    sequence_dir: str | None = Field(None, description=(
        "Also write the growing trails here, one picture per frame, for a video"))
    sequence_format: str = Field("tif", description="tif or jpg, for sequence_dir")
    extend_to_degrees: float | None = Field(
        None, gt=0, le=360, description="Only when the person asks for longer trails than were "
        "photographed: also write <output>_extended_<n>deg, labelled as extended")
    preview: PreviewOpts | None = PreviewOpts()


@tool("stack_star_trails", "Blend a night sequence into star trails: sky lighten with gap "
      "filling (copies moved along the measured sky rotation), per-frame sky levelling and "
      "optional fade, foreground from the median / lighten / one frame. Reads each frame "
      "once. Plan from a prepare_star_trails request, given directly, a built-in provider, "
      "or the rule fallback. sequence_dir also writes the growing trails as numbered frames "
      "(.tif linear for grading with render_timelapse, or .jpg). extend_to_degrees also "
      "draws the trails on to a longer angle, as a second file; tell the person that this one "
      "is extended.", StackStarTrailsInput,
      category="astro",
      decision=Decision("Frames to drop, gap filling, levelling, fade (comet look), "
                        "foreground source and horizon.", "star_trails", "rule plan"))
def stack_star_trails_tool(inp: StackStarTrailsInput) -> dict[str, Any]:
    """Sky lighten stack: fills gaps with the rotation measured from stars, removes per-frame
    sky brightness changes, optional fade; ground from median / lighten / one chosen frame
    (light painting); each frame read once; optional growing-trails sequence for timelapse;
    `turned` = hours and degrees captured, `target_degrees` adds the shooting time a wanted
    angle needs."""
    from lumora.accel.device import compute_device
    from lumora.ai.star_trails import (
        STAR_TRAILS_TASK,
        build_star_trails_request,
        execute_star_trails,
    )
    from lumora.ai.task import TaskError
    from lumora.core.frames import StreamFrames
    from lumora.core.io import write_output
    from lumora.multi.startrail import hours_for_angle, turned_angle

    device = compute_device(inp.device)
    if inp.sequence_format not in ("tif", "jpg"):
        return {"rejected": True, "reason": "sequence_format must be tif or jpg"}
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            files = inp.files or ctx["files"]
            small, meta = _small_sequence(files, max_side=1024)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            files = inp.files
            small, meta = _small_sequence(files, max_side=1024)
            req = build_star_trails_request(small, full_size=_full_size(files[0]),
                                            exif=[m.exif for m in meta])
            plan, by = _decide(STAR_TRAILS_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    on_frame = None
    seq_dir = Path(inp.sequence_dir) if inp.sequence_dir else None
    if seq_dir is not None:
        seq_dir.mkdir(parents=True, exist_ok=True)
        fmt = inp.sequence_format

        def on_frame(i, img):
            write_output(img, seq_dir / f"{i:05d}.{fmt}", linear=fmt == "tif",
                         source=files[i] if i < len(files) else None)

    layers = execute_star_trails(StreamFrames(files), plan, small=small, on_frame=on_frame,
                                 device=device)
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(layers["composite"], out, linear=inp.linear,
                                        source=files[0])),
        "decided_by": by, "plan": plan.model_dump(), "device": device}
    turned = turned_angle([m.exif for i, m in enumerate(meta) if i not in set(plan.exclude)])
    if turned or inp.target_degrees:
        result["turned"] = turned or {}
    if inp.target_degrees:
        result["turned"]["hours_for_target"] = round(hours_for_angle(inp.target_degrees), 2)
    if seq_dir is not None:
        result["sequence_dir"] = str(seq_dir)
    if inp.extend_to_degrees is not None:
        result["extended"] = _extended_trails(inp, files, plan, by, layers)
    return _with_preview(result, "stack_star_trails", layers["composite"], out, inp.preview,
                         {"files": [str(f) for f in files]},
                         {"sequence_format": inp.sequence_format}, stretch_default=True)


def _extended_trails(inp: StackStarTrailsInput, files: list[str], plan, by: str, layers
                     ) -> dict[str, Any]:
    """The second picture of stack_star_trails, longer than photographed, or why not."""
    from lumora.core.exif import read_exif
    from lumora.core.export import Credit
    from lumora.core.frames import StreamFrames
    from lumora.core.io import write_output
    from lumora.multi.sky_turn import SkyTurnError
    from lumora.multi.trail_extend import capture_seconds, extend_star_trails, focal_guesses

    kept = [f for i, f in enumerate(files) if i not in set(plan.exclude)]
    exif = [read_exif(Path(f)) for f in kept]
    ground = layers["ground"]
    try:
        img, report = extend_star_trails(
            StreamFrames(kept), capture_seconds(exif), inp.extend_to_degrees,
            layers["sky_mask"], ground,
            focal_guesses(exif[0].get("focal_length"), max(ground.shape[:2])),
            exif[-1].get("exposure_time") or 0.0)
    except SkyTurnError as e:
        return {"rejected": True, "reason": str(e)}
    out = Path(inp.output_path)
    out = out.with_name(f"{out.stem}_extended_{inp.extend_to_degrees:g}deg{out.suffix}")
    path = write_output(img, out, linear=inp.linear, source=files[0],
                        credit=Credit(note=report["label"]))
    return _with_preview({"output_path": str(path), **report, "decided_by": by},
                         "stack_star_trails", img, out, inp.preview,
                         {"files": [str(f) for f in files]},
                         {"extend_to_degrees": inp.extend_to_degrees, "label": report["label"],
                          "plan": plan.model_dump()}, stretch_default=True)
