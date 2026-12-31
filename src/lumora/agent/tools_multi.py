"""Merges of one view: bracketed HDR, focus stacks and panoramas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import (
    CalibrationInput,
    PrepareFramesInput,
    PreviewOpts,
    _calibration,
    _calibration_context,
    _calibration_field,
    _calibration_report,
    _decide,
    _from_request,
    _with_preview,
)


class PrepareHDRInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str]
    exposures: list[float] | None = Field(None, description="Seconds per frame; null = from EXIF")
    calibration: CalibrationInput | None = _calibration_field()
    prompt: str | None = None


@tool("prepare_hdr", "Start an AI decision on how to merge a bracketed exposure set. "
      "Returns spec_id, per-frame measurements, and thumbnails (one "
      "per frame plus a motion map). Decide, then call merge_hdr with the request and plan.",
      PrepareHDRInput, category="multi",
      decision=Decision("Merge mode, reference frame, deghosting and frames to exclude.",
                        "hdr", "radiance if EXIF exposures, middle exposure as "
                                     "reference, deghost when motion is found"))
def prepare_hdr_tool(inp: PrepareHDRInput) -> dict[str, Any]:
    """Prepare an HDR decision: per-frame thumbnails + motion map, exposure, clipped/crushed
    and motion fractions."""
    from lumora.ai import external
    from lumora.ai.hdr import HDR_TASK, build_hdr_request
    from lumora.ai.request import requests_root
    from lumora.core.calibrate import CalibrationError
    from lumora.core.frames import exif_exposures, load_frames

    try:
        frames = load_frames(inp.files, half_size=True, calibration=_calibration(inp.calibration))
    except CalibrationError as e:
        return {"rejected": True, "reason": str(e)}
    exposures = inp.exposures or exif_exposures(frames)
    req = build_hdr_request([f.data for f in frames], exposures, inp.prompt)
    d = external.prepare(HDR_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "exposures": exposures,
        **_calibration_context(inp.calibration)})
    return external.describe(d, include_spec=inp.include_spec)


class MergeHDRInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    exposures: list[float] | None = Field(None, description="Seconds per frame; null = from EXIF")
    calibration: CalibrationInput | None = _calibration_field()
    provider: str | None = None
    decided_by: str = "external-agent"
    align: bool = Field(True, description="Align hand-held frames first")
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("merge_hdr", "Merge a bracketed exposure set into one image. Plan from a prepare_hdr "
      "request, given directly, from a built-in provider, or the rule fallback when none. "
      "Writes a linear float TIFF (.tif, keeps highlight headroom for grading; "
      "linear=false: 16-bit sRGB) or a .jpg preview.", MergeHDRInput, category="multi",
      decision=Decision("Merge mode, reference frame, deghosting and frames to exclude.",
                        "hdr", "rule plan"))
def merge_hdr_tool(inp: MergeHDRInput) -> dict[str, Any]:
    """Merge a bracket per plan (radiance merge or exposure fusion, deghosting), linear TIFF or
    preview."""
    from lumora.ai.hdr import HDR_TASK, build_hdr_request, execute_hdr
    from lumora.ai.task import TaskError
    from lumora.core.calibrate import CalibrationError
    from lumora.core.frames import exif_exposures, load_frames
    from lumora.core.io import write_output

    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            files = inp.files or ctx["files"]
            exposures = inp.exposures or ctx.get("exposures")
            cal = _calibration(inp.calibration, ctx)
            frames = load_frames(files, calibration=cal)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            cal = _calibration(inp.calibration)
            frames = load_frames(inp.files, calibration=cal)
            exposures = inp.exposures or exif_exposures(frames)
            req = build_hdr_request([f.data for f in frames], exposures)
            plan, by = _decide(HDR_TASK, req, inp.plan, inp.provider, inp.decided_by)
    except (TaskError, CalibrationError) as e:
        return {"rejected": True, "reason": str(e)}
    from lumora.multi.observe import capture_merge

    with capture_merge() as quality:
        out = execute_hdr([f.data for f in frames], exposures, plan, align=inp.align)
    quality["rejected_pct"] = round(100 * len(plan.exclude) / len(frames), 1)
    path = write_output(out, Path(inp.output_path), linear=inp.linear, source=frames[0].path)
    result = {"output_path": str(path), "decided_by": by, "plan": plan.model_dump()}
    _calibration_report(result, cal)
    return _with_preview(result, "merge_hdr", out, path, inp.preview,
                         {"files": [str(f.path) for f in frames], "exposures": exposures},
                         {"align": inp.align}, metrics={"merge": quality})


class AreaMask(BaseModel):
    path: str = Field(..., description="Mask image, white = the area, shaped like the photos")
    invert: bool = Field(False, description="Use the black part (a sky mask as a ground mask)")


class TakeArea(AreaMask):
    frame: int = Field(..., ge=0, description="Frame (index in files) to take the area from; "
                                              "the mask is drawn on that frame")


class FocusAreasInput(BaseModel):
    align: AreaMask | None = Field(None, description="Measure alignment only here: what stands "
                                                     "still in every frame, e.g. the ground")
    exposure: AreaMask | None = Field(None, description="Match exposure here: lit the same in "
                                                        "every frame (no lamp light)")
    take: list[TakeArea] = Field([], description="Areas copied whole from one frame, e.g. a "
                                                 "person, or the sky; later ones win")

    def resolved(self) -> dict[str, Any]:
        """JSON with absolute paths, for request folders and state records."""
        out = self.model_dump()
        for m in (out["align"], out["exposure"], *out["take"]):
            if m:
                m["path"] = str(Path(m["path"]).resolve())
        return out


class PrepareFocusInput(PrepareFramesInput):
    areas: FocusAreasInput | None = Field(None, description="What must be sharp, or must not")
    calibration: CalibrationInput | None = _calibration_field()


@tool("prepare_focus", "Start an AI decision on how to focus-stack frames shot at different "
      "focus distances. Returns spec_id, per-frame coverage/sharpness/magnification/"
      "alignment, and thumbnails (frames plus a focus map). Decide, then "
      "call stack_focus with the request and plan (it keeps the areas given here).",
      PrepareFocusInput, category="multi",
      decision=Decision("Reference frame, frames to exclude, whether to align.", "focus",
                        "drop frames soft everywhere or misaligned; most magnified frame "
                        "as reference"))
def prepare_focus_tool(inp: PrepareFocusInput) -> dict[str, Any]:
    """Prepare a focus-stack decision: thumbnails + focus map (which frame each pixel comes
    from), coverage, sharpness, magnification (breathing), alignment quality; optional `areas`
    (see below) stored in the request and reused; a frame that supplies a whole area cannot be
    dropped."""
    from lumora.ai import external
    from lumora.ai.focus import FOCUS_TASK, build_focus_request, load_areas
    from lumora.ai.request import requests_root
    from lumora.core.calibrate import CalibrationError
    from lumora.core.frames import load_frames
    from lumora.multi.focus import FocusAreaError

    context: dict[str, Any] = {"files": [str(Path(f).resolve()) for f in inp.files],
                               **_calibration_context(inp.calibration)}
    areas = None
    try:
        frames = load_frames(inp.files, half_size=True, calibration=_calibration(inp.calibration))
        if inp.areas:
            context["areas"] = inp.areas.resolved()
            areas = load_areas(context["areas"], frames[0].shape, len(frames))
        req = build_focus_request([f.data for f in frames], inp.prompt, areas=areas)
    except (FocusAreaError, CalibrationError) as e:
        return {"rejected": True, "reason": str(e)}
    d = external.prepare(FOCUS_TASK, req, requests_root(inp.files), context=context)
    return external.describe(d, include_spec=inp.include_spec)


class StackFocusInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    align: bool = Field(True, description="Align the frames first (focus breathing, movement)")
    areas: FocusAreasInput | None = Field(None, description="What must be sharp, or must not")
    calibration: CalibrationInput | None = _calibration_field()
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("stack_focus", "Focus-stack frames into one image sharp front to back (affine "
      "alignment for focus breathing, pyramid blending). Plan from a prepare_focus request, "
      "given directly, from a built-in provider, or the rule fallback. align=false skips "
      "alignment regardless of the plan. areas (masks) is for frames whose sky, light or "
      "subject differ, e.g. at night: align on the ground only, match exposure, take a person "
      "or the sky whole from one frame. A poor fit on the align area is rejected.",
      StackFocusInput, category="multi",
      decision=Decision("Reference frame, frames to exclude, whether to align.", "focus",
                        "rule plan"))
def stack_focus_tool(inp: StackFocusInput) -> dict[str, Any]:
    """Affine alignment (focus breathing) + sharpness map + pyramid blend, no hard seams or
    halos. Night stacks with different sky, light or people per frame use `areas`; if the
    alignment area does not align, the result is `rejected` and nothing is written."""
    from lumora.ai.focus import (
        FOCUS_TASK,
        build_focus_request,
        execute_focus,
        execute_focus_areas,
        load_areas,
    )
    from lumora.ai.task import TaskError
    from lumora.core.calibrate import CalibrationError
    from lumora.core.frames import load_frames
    from lumora.core.io import write_output
    from lumora.multi.focus import FocusAreaError

    spec = inp.areas.resolved() if inp.areas else None
    areas, report = None, None
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            cal = _calibration(inp.calibration, ctx)
            frames = load_frames(inp.files or ctx["files"], calibration=cal)
            spec = spec or ctx.get("areas")
            areas = load_areas(spec, frames[0].shape, len(frames)) if spec else None
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            cal = _calibration(inp.calibration)
            frames = load_frames(inp.files, calibration=cal)
            areas = load_areas(spec, frames[0].shape, len(frames)) if spec else None
            req = build_focus_request([f.data for f in frames], areas=areas)
            plan, by = _decide(FOCUS_TASK, req, inp.plan, inp.provider, inp.decided_by)
        from lumora.multi.observe import capture_merge

        with capture_merge() as quality:
            data = [f.data for f in frames]
            if areas:
                out, report = execute_focus_areas(data, plan, areas, inp.align)
            else:
                out = execute_focus(data, plan, align=inp.align)
        quality["rejected_pct"] = round(100 * len(plan.exclude) / len(frames), 1)
    except (TaskError, FocusAreaError, CalibrationError) as e:
        return {"rejected": True, "reason": str(e)}
    path = write_output(out, Path(inp.output_path), linear=inp.linear, source=frames[0].path)
    result = {"output_path": str(path), "decided_by": by, "plan": plan.model_dump()}
    params: dict[str, Any] = {"align": inp.align}
    if report:
        result |= {"alignment": report["frames"], "warnings": report["warnings"]}
        params["areas"] = spec
    _calibration_report(result, cal)
    return _with_preview(result, "stack_focus", out, path, inp.preview,
                         {"files": [str(f.path) for f in frames]}, params,
                         metrics={"merge": quality})


# ---- panorama ----------------------------------------------------------------------------

@tool("prepare_panorama", "Start an AI decision on how to stitch a panorama. Estimates the "
      "cameras (which frames connect, field of view) and returns spec_id, a numbered "
      "contact sheet and a quick stitch in each candidate projection "
      "with the automatic crop outlined. Decide, then call stitch_panorama with the request "
      "and plan.", PrepareFramesInput, category="multi",
      decision=Decision("Projection, frames to drop, wave correction, blend, exposure "
                        "compensation and crop.", "panorama",
                        "plane up to 75 degrees, cylindrical for a wide row, else "
                        "spherical; automatic crop"))
def prepare_panorama_tool(inp: PrepareFramesInput) -> dict[str, Any]:
    """Prepare a panorama decision: estimated cameras (which frames connect, total field of
    view, pairwise confidence), a numbered contact sheet and a quick stitch per candidate
    projection (green box = auto crop)"""
    from lumora.ai import external
    from lumora.ai.panorama import PANORAMA_TASK, build_panorama_request
    from lumora.ai.request import requests_root
    from lumora.core.frames import downscale, load_frames

    frames = [downscale(f.data, 1600) for f in load_frames(inp.files, half_size=True)]
    try:
        req, model = build_panorama_request(frames, inp.prompt)
    except RuntimeError as e:
        return {"rejected": True, "reason": str(e)}
    d = external.prepare(PANORAMA_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files], "model": model.to_json()})
    return external.describe(d, include_spec=inp.include_spec)


class StitchPanoramaInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = None
    provider: str | None = None
    decided_by: str = "external-agent"
    scale: float = Field(1.0, description="Size of the result, 1 = full resolution")
    save_mask: bool = Field(False, description="Also write where the panorama has pixels")
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("stitch_panorama", "Stitch a panorama in linear float: rotation-only camera model "
      "(SIFT, bundle adjustment, wave correction), chosen projection, linear gain "
      "compensation, graph-cut seams, multi-band or feather blend, crop. Plan from a "
      "prepare_panorama request (its camera estimate is reused), given directly, a "
      "built-in provider, or the rule fallback. scale < 1 renders smaller; save_mask also "
      "writes <out>_mask.png (coverage).", StitchPanoramaInput, category="multi",
      decision=Decision("Projection, frames to drop, wave correction, blend, exposure "
                        "compensation and crop.", "panorama", "rule plan"))
def stitch_panorama_tool(inp: StitchPanoramaInput) -> dict[str, Any]:
    """Linear float stitch: rotation-only camera model (SIFT, bundle adjustment, wave
    correction), chosen projection, linear gain compensation, graph-cut seams, multi-band or
    feather blend, crop; `skyline: true` in the plan keeps seams from running along the skyline
    and matches ground and sky brightness apart when they differ (`ground_gains`); optional
    downscaled output and coverage mask."""
    from lumora.ai.panorama import PANORAMA_TASK, build_panorama_request, execute_panorama
    from lumora.ai.task import TaskError
    from lumora.core.frames import load_frames, save_mask
    from lumora.core.io import write_output
    from lumora.multi.panorama import PanoModel

    if not 0.05 <= inp.scale <= 1.0:
        return {"rejected": True, "reason": "scale must be within 0.05..1"}
    model = None
    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            files = inp.files or ctx["files"]
            if ctx.get("model") and not inp.files:
                model = PanoModel.from_json(ctx["model"])
            frames = [f.data for f in load_frames(files)]
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            files = inp.files
            frames = [f.data for f in load_frames(files)]
            req, model = build_panorama_request(frames)
            plan, by = _decide(PANORAMA_TASK, req, inp.plan, inp.provider, inp.decided_by)
        from lumora.multi.observe import capture_merge

        with capture_merge() as quality:
            res = execute_panorama(frames, plan, model, scale=inp.scale)
        quality["rejected_pct"] = round(100 * (1 - len(res["kept"]) / len(frames)), 1)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}
    except RuntimeError as e:  # frames do not connect
        return {"rejected": True, "reason": str(e)}
    out = Path(inp.output_path)
    result: dict[str, Any] = {
        "output_path": str(write_output(res["panorama"], out, linear=inp.linear,
                                        source=files[0])),
        "decided_by": by, "plan": plan.model_dump(), "kept": res["kept"],
        "crop": res["crop"], "gains": res["gains"],
        **({"ground_gains": res["ground_gains"]} if res["ground_gains"] else {}),
        "size": list(res["panorama"].shape[:2])}
    if inp.save_mask:
        result["mask_path"] = str(save_mask(res["mask"], out.with_name(f"{out.stem}_mask.png")))
    return _with_preview(result, "stitch_panorama", res["panorama"], out, inp.preview,
                         {"files": [str(f) for f in files]}, {"scale": inp.scale},
                         metrics={"merge": quality})
