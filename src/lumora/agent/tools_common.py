"""Input models and helpers that several tool modules share: previews and state records, how a
plan is decided (`_decide`, `_from_request`), calibration frames, lenses and masks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lumora.agent.registry import _RULE_DECISION, REGISTRY


class NoInput(BaseModel):
    pass


class ImageInput(BaseModel):
    input_path: str


# ---- intermediate previews and state records ---------------------------------------------
# Every executing tool can write a small sRGB preview next to its output and returns a
# `state` record, so a person (or the AI) sees the intermediate result before the next
# prompt, and a session can store the step (see docs/ai-core.md).
class PreviewOpts(BaseModel):
    max_side: int = 1600
    stretch: bool | None = None  # None: the tool's default (night-sky tools stretch)


def _preview(img, out: Path, opts: PreviewOpts | None, stretch_default: bool = False
             ) -> str | None:
    """Write `<out stem>_preview.jpg` (sRGB, metadata-free) for viewing only."""
    if opts is None:
        return None
    from lumora.core.frames import stretch, thumbnail_jpeg

    view = stretch(img) if (stretch_default if opts.stretch is None else opts.stretch) else img
    p = out.with_name(f"{out.stem}_preview.jpg")
    p.write_bytes(thumbnail_jpeg(view, opts.max_side))
    return str(p)


def _state(tool_name: str, inputs: dict[str, Any], params: dict[str, Any], decided_by: str,
           plan: dict[str, Any] | None, outputs: dict[str, str]) -> dict[str, Any]:
    return {"tool": tool_name, "inputs": inputs, "params": params, "decided_by": decided_by,
            "plan": plan, "outputs": outputs}


def _measure(img, **groups: dict[str, Any]) -> dict[str, Any]:
    """{"metrics", "checks"} for an executing tool's result (lumora.ai.checks): tone of the
    result plus the tool's own groups (stars, regions, mask, merge)."""
    from lumora.ai.checks import _small, measure, tone_metrics
    from lumora.core.io import to_display

    return measure(tone=tone_metrics(to_display(_small(img))), **groups)


def _with_preview(result: dict[str, Any], tool_name: str, img, out: Path,
                  opts: PreviewOpts | None, inputs: dict[str, Any], params: dict[str, Any],
                  stretch_default: bool = False,
                  metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    result.update(_measure(img, **(metrics or {})))
    rc = _rule_confidence(result)
    if rc.get("warnings"):
        rc["warnings"] = list(result.get("warnings", [])) + rc["warnings"]
    result.update(rc)
    pv = _preview(img, out, opts, stretch_default)
    outputs = {k: v for k, v in result.items() if k.endswith("_path") and isinstance(v, str)}
    if pv:
        result["preview_path"] = pv
        result["images"] = [pv]
    result["state"] = _state(tool_name, inputs, params, result.get("decided_by", "rule"),
                             result.get("plan"), outputs)
    # The output image starts its own edit session with this merge as the root: grading
    # turns on it continue from here, and the log shows how its pixels were made.
    from lumora.ai.session import record_tool_result

    result["session_node"] = record_tool_result(out, result["state"]).id
    return result


# ---- decisions and results ----------------------------------------------------------------
# Every executing tool returns `metrics` (tone of the result, plus stars, regions, mask or
# merge numbers where it has them) and `checks`, one-line warnings past the thresholds in
# lumora.ai.checks: the AI looks at the preview only when `checks` is not empty.
# Pattern shared by every multi-image tool: `prepare_<x>` writes a request folder for an
# external AI (thumbnails + measurements + answer schema); `<x>` executes with a plan that
# comes from that request, from the caller directly, from a built-in provider, or from the
# task's rule fallback. Rejected plans come back as {"rejected": True, "reason": ...}.

def _decide(task, req, plan: dict[str, Any] | None, provider: str | None,
            decided_by: str) -> tuple[Any, str]:
    import json

    from lumora.ai.task import run_task

    _RULE_DECISION.set(None)
    if plan is not None:
        return task.parse(req, json.dumps(plan)), decided_by
    if provider is not None:
        from lumora.ai.providers import build_chain

        res = run_task(task, req, build_chain(provider, task=task.name))
        return res.output, res.provider
    out = task.fallback(req)
    _RULE_DECISION.set({"task": task.name, "confidence": task.confidence(req, out)})
    return out, "rule"


def _prepare_tool_for(task_name: str) -> str | None:
    for t in REGISTRY.values():
        if t.name.startswith("prepare_") and t.decision and t.decision.task == task_name:
            return t.name
    return None


def _rule_confidence(result: dict[str, Any]) -> dict[str, Any]:
    """`confidence` of a rule decision made by this call, and what to do when it is low
    (issue #74): every mode continues with the rule result and adds a warning; review
    also names the prepare_* call that asks the AI for this step."""
    from lumora.ai.task import CONFIDENCE_THRESHOLD

    d = _RULE_DECISION.get()
    _RULE_DECISION.set(None)
    if not d or d["confidence"] is None or result.get("decided_by") != "rule":
        return {}
    out: dict[str, Any] = {"confidence": round(float(d["confidence"]), 2)}
    if d["confidence"] >= CONFIDENCE_THRESHOLD:
        return out
    from lumora.ai.config import ai_mode

    out["warnings"] = [f"{d['task']}: rule decision with low confidence "
                       f"{d['confidence']:.2f} (< {CONFIDENCE_THRESHOLD:g}); continued "
                       "with it"]
    if ai_mode() == "review":
        out["review"] = {"task": d["task"], "tool": _prepare_tool_for(d["task"]),
                         "reason": "low-confidence rule decision: ask the AI for this step"}
    return out


def _from_request(request: str, plan: dict[str, Any] | None) -> tuple[Any, Any, dict]:
    """Load a prepared request; validate `plan` against it if given (None: rule)."""
    from lumora.ai import external

    task, req, ctx = external.load(request)
    if plan is None:
        return task.fallback(req), "rule", ctx
    _, _, out, ctx = external.submit(request, plan)
    return out, None, ctx


class CalibrationInput(BaseModel):
    darks: list[str] = Field([], description="RAWs with the lens cap on, exposure time and ISO "
                             "of the photos")
    flats: list[str] = Field([], description="RAWs of an evenly lit surface, lens, aperture and "
                             "focal length of the photos")


def _calibration_field():
    return Field(None, description="Dark and flat frames for these RAW photos")


def _calibration(inp: CalibrationInput | None, ctx: dict[str, Any] | None = None):
    """The frames given now, or those a prepared request remembers."""
    from lumora.core.calibrate import Calibration

    spec = inp.model_dump() if inp else (ctx or {}).get("calibration")
    return Calibration(**spec) if spec else None


def _calibration_context(inp: CalibrationInput | None) -> dict[str, Any]:
    if not inp:
        return {}
    return {"calibration": {k: [str(Path(f).resolve()) for f in v]
                            for k, v in inp.model_dump().items()}}


def _calibration_report(result: dict[str, Any], cal: Any) -> None:
    if cal:
        result["calibration"] = cal.report()
        if cal.warnings():
            result["warnings"] = [*(result.get("warnings") or []), *cal.warnings()]


class PrepareFramesInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    files: list[str]
    prompt: str | None = None


class LensInput(BaseModel):
    """A lens as the photographer knows it; anything left out comes from EXIF."""

    projection: Literal["rectilinear", "equidistant", "equisolid", "stereographic"] | None = \
        Field(None, description="Lens projection; default: equidistant when the EXIF lens "
                                "name says fisheye, else rectilinear")
    focal_mm: float | None = Field(None, gt=0, description="Default: EXIF focal length")
    sensor_width_mm: float | None = Field(None, gt=0, description="Sensor size along the long "
                                          "side of the image (default: from EXIF, else 36, "
                                          "full frame)")
    k1: float = Field(0.0, description="Starting lens distortion, e.g. the k1 an earlier "
                      "align_sky run measured for this lens (a lens profile, as in PTGui)")
    image_circle_deg: float | None = Field(None, gt=0, le=180, description="Circular "
                                           "fisheye: largest off-axis angle with image "
                                           "(90 for a 180 degree circle)")


def _lens(spec: LensInput | None, exif: dict[str, Any], shape: tuple[int, int]):
    """skymap.Lens for an image of `shape` from the given values, then EXIF; None when the
    focal length is unknown."""
    from lumora.multi.skymap import Lens

    spec = spec or LensInput()
    focal, sensor = spec.focal_mm or exif.get("focal_length"), spec.sensor_width_mm
    if not focal:
        return None
    if sensor is None:  # EXIF gives the crop factor as a second focal length
        real, full = exif.get("focal_length"), exif.get("focal_length_35mm")
        sensor = 36.0 * real / full if real and full else 36.0
    projection = spec.projection or (
        "equidistant" if "fish" in str(exif.get("lens", "")).lower() else "rectilinear")
    h, w = shape
    return Lens.from_focal_mm(float(focal), w, h, projection, sensor
                              ).with_(k1=spec.k1, max_angle_deg=spec.image_circle_deg)

LENS_FIELD = "The frames' lens, for wide-angle sky registration (default: from EXIF)"


def _sky_mask_arg(path: str | None, shape: tuple[int, int]):
    if path is None:
        return None
    from lumora.core.frames import read_mask

    return read_mask(Path(path), shape)


def _sequence_ev(frames, given: list[float] | None) -> list[float] | None:
    if given is not None:
        return given
    evs = [f.exposure_value() for f in frames]
    return [float(e) for e in evs] if all(e is not None for e in evs) else None


def _small_sequence(files: list[str], max_side: int = 512):
    """Downscaled frames plus metadata-only Frame objects (pixels dropped) for EXIF."""
    from lumora.core.frames import downscale
    from lumora.core.image import Frame
    from lumora.core.raw import load

    small, meta = [], []
    for f in files:
        fr = load(Path(f), half_size=True)
        small.append(downscale(fr.data, max_side))
        meta.append(Frame(data=small[-1], path=fr.path, exif=fr.exif))
    return small, meta
