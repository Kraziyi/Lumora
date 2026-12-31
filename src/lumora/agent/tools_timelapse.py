"""Timelapse: plan and render a sequence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import (
    PreviewOpts,
    _decide,
    _from_request,
    _sequence_ev,
    _small_sequence,
    _state,
)


class PrepareTimelapseInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str]
    exposures_ev: list[float] | None = Field(None, description=(
        "Exposure per frame; null = from EXIF"))
    prompt: str | None = None


@tool("prepare_timelapse", "Start an AI plan for a timelapse sequence. Returns spec_id, "
      "measurements (exposure steps, EV range, camera jitter, brightness curves), a "
      "contact sheet of sampled frames and a brightness/exposure chart. Decide, "
      "then call plan_timelapse with the request and plan.", PrepareTimelapseInput,
      category="timelapse",
      decision=Decision("Keyframes and range prompts, how much of the day-to-night change "
                        "to keep, deflicker window, stabilisation.", "timelapse",
                        "even keyframes; keep half of a holy-grail ramp; stabilise on "
                        "jitter"))
def prepare_timelapse_tool(inp: PrepareTimelapseInput) -> dict[str, Any]:
    """Prepare a timelapse decision: sampled contact sheet + brightness/exposure curves,
    exposure jumps (`rounded_exposure_steps`: noted in EXIF but not in the pixels), jumps of
    the automatic white balance, EV range, camera shake."""
    from lumora.ai import external
    from lumora.ai.request import requests_root
    from lumora.ai.timelapse import TIMELAPSE_TASK, build_timelapse_request
    from lumora.timelapse.exposure import as_shot_whites

    small, meta = _small_sequence(inp.files)
    ev = _sequence_ev(meta, inp.exposures_ev)
    req = build_timelapse_request(small, ev, inp.prompt,
                                  whites=as_shot_whites([m.exif for m in meta]))
    d = external.prepare(TIMELAPSE_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "ev": ev})
    return external.describe(d, include_spec=inp.include_spec)


class PlanTimelapseInput(BaseModel):
    request: str
    plan: dict[str, Any]


@tool("plan_timelapse", "Submit the plan for a prepare_timelapse request. Lumora validates "
      "and stores it, and returns the keyframe files with their grading prompts: grade each "
      "with prepare_edit/submit_edit (prompt null = base grade), then call render_timelapse "
      "with the same request.", PlanTimelapseInput, category="timelapse")
def plan_timelapse_tool(inp: PlanTimelapseInput) -> dict[str, Any]:
    """Validate and save the plan; return keyframe files and their grading prompts (grade them
    with `prepare_edit` / `submit_edit`)"""
    from lumora.ai import external
    from lumora.ai.task import TaskError
    from lumora.ai.timelapse import keyframe_prompts

    try:
        _, _, plan, ctx = external.submit(inp.request, inp.plan)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    files = ctx["files"]
    return {"plan": plan.model_dump(), "keyframes": [
        {"index": k, "file": files[k], "prompt": p} for k, p in keyframe_prompts(plan).items()]}


class RenderTimelapseInput(BaseModel):
    device: str | None = None
    output_dir: str
    files: list[str] | None = None
    request: str | None = None
    plan: dict[str, Any] | None = None
    exposures_ev: list[float] | None = Field(None, description=(
        "Exposure per frame; null = from EXIF"))
    provider: str | None = None
    decided_by: str = "external-agent"
    format: str = Field("tif", description="Of the frames: tif (16-bit) or jpg")
    max_side: int | None = None
    video_path: str | None = Field(None, description="Also encode a video here (needs ffmpeg)")
    preset: str = Field("h265-4k", description="Of the video")
    fps: float = Field(25, description="Frames per second of the video")
    preview: PreviewOpts | None = PreviewOpts()


@tool("render_timelapse", "Render every frame of a timelapse: keyframe grades from each "
      "keyframe's edit history interpolated in between, exposure smoothing (deflicker / "
      "holy grail) and optional stabilisation, written as numbered .tif (16-bit) or .jpg "
      "frames; video_path also encodes them with ffmpeg. Plan from a prepare_timelapse "
      "request (its stored answer, or plan), given directly, a built-in provider, or the "
      "rule fallback.", RenderTimelapseInput, category="timelapse",
      decision=Decision("Keyframes, brightness ramp, deflicker window, stabilisation.",
                        "timelapse", "rule plan"))
def render_timelapse_tool(inp: RenderTimelapseInput) -> dict[str, Any]:
    """Interpolate keyframe grades across frames + exposure smoothing (deflicker / holy grail)
    + stabilisation; numbered frames, optional ffmpeg encode. Returns `exposure`: largest
    brightness jump and flicker before/after, burnt-out share, `warnings` with frame numbers, a
    chart and the curves (`exposure_check.jpg` / `.json` in the output folder); and `video`:
    size, fps, length and codec read from the finished file. See [Even
    light](#even-light-in-a-timelapse). `device` selects the shared render and brightness
    backend. Auto uses OpenCV translations; an explicit GPU also moves stabilisation warps to
    that device."""
    import json

    import numpy as np

    from lumora.accel.render_context import RenderContext
    from lumora.ai import external
    from lumora.ai.session import EditSession
    from lumora.ai.task import TaskError
    from lumora.ai.timelapse import (
        TIMELAPSE_TASK,
        TimelapsePlan,
        build_timelapse_request,
        check_chart_jpeg,
    )
    from lumora.core.frames import downscale
    from lumora.core.io import to_display, write_output
    from lumora.core.raw import load
    from lumora.single.render import render
    from lumora.timelapse import exposure as ex
    from lumora.timelapse.deflicker import frame_brightness
    from lumora.timelapse.holygrail import exposure_gains
    from lumora.timelapse.keyframes import Keyframe, propagate
    from lumora.timelapse.stabilise import corrections, estimate_shifts

    ctx_render = RenderContext(inp.device)
    if inp.format not in ("tif", "jpg"):
        return {"rejected": True, "reason": "format must be tif or jpg"}
    try:
        if inp.request:
            answer = Path(inp.request) / "answer.json"
            if inp.plan is None and answer.exists():
                _, _, ctx = external.load(inp.request)
                plan = TimelapsePlan.model_validate_json(answer.read_text(encoding="utf-8"))
                by = inp.decided_by
            else:
                plan, by, ctx = _from_request(inp.request, inp.plan)
                by = by or inp.decided_by
            files, ev = inp.files or ctx["files"], inp.exposures_ev or ctx.get("ev")
            small, meta = _small_sequence(files)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            files = inp.files
            small, meta = _small_sequence(files)
            ev = _sequence_ev(meta, inp.exposures_ev)
            req = build_timelapse_request(small, ev, device=ctx_render,
                                          whites=ex.as_shot_whites([m.exif for m in meta]))
            plan, by = _decide(TIMELAPSE_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    n = len(files)
    area = ex.reference_mask(small[0].shape[:2], plan.reference_area) \
        if plan.reference_area else None
    bright = ex.steady_brightness(small, area) if plan.ignore_passing_lights \
        else frame_brightness(small, area, device=ctx_render)
    gains = exposure_gains(bright, None if ev is None else ex.checked_ev(bright, ev)[0],
                           plan.deflicker_window, plan.keep_brightness_change,
                           ex.highlight_level(small) if plan.limit_corrections else None)
    edits = {k: EditSession.open(Path(files[k])).current() for k in plan.keyframes}
    if plan.smooth_white_balance:
        whites = ex.as_shot_whites([m.exif for m in meta])
        edits = {k: ex.with_white(p, whites[k]) for k, p in edits.items()}
    params = propagate([Keyframe(k, p) for k, p in edits.items()], n)
    shifts = None
    if plan.stabilise:
        shifts = corrections(estimate_shifts(small), plan.deflicker_window)
    out_dir = Path(inp.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(set(plan.keyframes))
    key_views: list = []
    looks: list = []
    burnt, black, brightest = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, f in enumerate(files):
        fr = load(Path(f))
        img = downscale(fr.data, inp.max_side) if inp.max_side else fr.data
        shift = shifts[i] * (img.shape[1] / small[i].shape[1]) if shifts is not None else None
        p = params[i]
        p = p.model_copy(update={"tone": p.tone.model_copy(
            update={"exposure_ev": p.tone.exposure_ev + float(gains[i])})})
        rendered = render(img, p, meta=fr.exif, device=ctx_render, shift=shift)
        write_output(rendered, out_dir / f"{i:05d}.{inp.format}", linear=False, source=f)
        look = downscale(rendered, 512)
        looks.append(downscale(look, 256))  # long sequences: keep little per frame
        shown = to_display(look)
        burnt[i], black[i] = ex.burnt_share(shown, 0.996), ex.black_share(shown)
        brightest[i] = np.percentile(shown.max(axis=2), 99.9)
        if inp.preview is not None and i in keys:
            key_views.append(downscale(rendered, inp.preview.max_side))
    result: dict[str, Any] = {"frames": n, "output_dir": str(out_dir), "decided_by": by,
                              "device": ctx_render.device if ctx_render.backend else "cpu",
                              "plan": json.loads(plan.model_dump_json())}
    before = ex.steady_brightness(small, area)
    after = ex.steady_brightness(looks, None if area is None else ex.reference_mask(
        looks[0].shape[:2], plan.reference_area))
    check = ex.exposure_check(before, after, np.array([ex.burnt_share(s) for s in small]),
                              burnt, black, brightest)
    chart, data = out_dir / "exposure_check.jpg", out_dir / "exposure_check.json"
    chart.write_bytes(check_chart_jpeg(before, after))
    data.write_text(json.dumps({
        "before_log2": before.round(4).tolist(), "after_log2": after.round(4).tolist(),
        "gain_ev": np.round(gains, 4).tolist(), "burnt_out": burnt.round(5).tolist(),
        "black": black.round(5).tolist()}), encoding="utf-8")
    result["exposure"] = {**check, "chart_path": str(chart), "data_path": str(data)}
    if key_views:
        from lumora.core.frames import contact_sheet

        cols = int(np.ceil(np.sqrt(len(key_views))))
        jpg, _ = contact_sheet(key_views, [f"key {k}" for k in keys],
                               tile=max(64, inp.preview.max_side // cols))
        pv = out_dir / "preview.jpg"
        pv.write_bytes(jpg)
        result["preview_path"] = str(pv)
        result["images"] = [str(pv)]
    result["state"] = _state("render_timelapse",
                             {"files": [str(f) for f in files], "exposures_ev": ev},
                             {"format": inp.format, "max_side": inp.max_side}, by,
                             result["plan"], {"output_dir": str(out_dir)})
    if inp.video_path:
        from lumora.timelapse.render import encode, probe

        try:
            result["video_path"] = str(encode(str(out_dir / f"%05d.{inp.format}"),
                                              Path(inp.video_path), inp.fps, inp.preset))
            result["video"] = probe(Path(result["video_path"]))
        except (RuntimeError, ValueError, OSError) as e:
            result["video_error"] = str(e)
    return result
