"""Blending several frames of one view (#129)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import (
    PrepareFramesInput,
    PreviewOpts,
    _decide,
    _from_request,
    _with_preview,
)

_DECISION = ("Which frame or combination (mean, max, median, the light of some frames with the "
             "detail of all) each area comes from.", "frame_blend")
COMPACT_FROM = 9  # frames; longer series are held as half floats
_RULE = ("same light: the mean of all frames; else land from the frame nearest middle grey, sky "
         "from the brightest one that does not clip it")


def _load(files: list[str], half_size: bool = False):
    """(linear pixels per file, seconds after the first, exposure times)."""
    from lumora.core.raw import load

    data, times, exposures = [], [], []
    for name in files:
        f = load(Path(name), half_size=half_size)
        if data and f.data.shape != data[0].shape:
            raise ValueError(f"frames differ in size: {data[0].shape[:2]} and {f.shape}")
        data.append(f.data.astype(np.float16) if len(files) >= COMPACT_FROM else f.data)
        times.append(f.exif.get("captured_at"))
        exposures.append(f.exposure_seconds)
    seconds = [round((t - times[0]).total_seconds(), 1) for t in times] if all(times) else None
    return data, seconds, exposures


@tool("prepare_frame_blend", "Start an AI decision on blending frames of one tripod view: a sky "
      "from another moment, flowing water, light trails, removing passers-by, less noise in a "
      "burst whose light changes. Returns spec_id, "
      "the numbered frames and their brightness. Decide, then call blend_frames.",
      PrepareFramesInput, category="multi", decision=Decision(*_DECISION, _RULE))
def prepare_frame_blend_tool(inp: PrepareFramesInput) -> dict[str, Any]:
    """Prepare a blend of several frames of one tripod view (#129): the numbered frames,
    capture times, brightness of sky and ground, areas that can be named."""
    from lumora.ai import external
    from lumora.ai.frame_blend import FRAME_BLEND_TASK, build_frame_blend_request
    from lumora.ai.request import requests_root

    try:
        frames, seconds, exposures = _load(inp.files, half_size=True)
        req = build_frame_blend_request(frames, inp.prompt, seconds, exposures)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
    d = external.prepare(FRAME_BLEND_TASK, req, requests_root(inp.files), context={
        "files": [str(Path(f).resolve()) for f in inp.files]})
    return external.describe(d, include_spec=inp.include_spec)


class BlendFramesInput(BaseModel):
    files: list[str] | None = None
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = Field(None, description=(
        '{"base": 0, "areas": [{"area": "sky" | "all" | polygon, "source": frame | "mean" | '
        '"max" | "median" | {"light": [frames]}}]}'))
    provider: str | None = None
    decided_by: str = "external-agent"
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("blend_frames", "Blend moments of one view: long-exposure water, trails, another sky, or "
      "the light of chosen frames with the detail of the whole burst (light painting). "
      "Frames are aligned to the base; one that shows another view is refused. Plan from "
      "prepare_frame_blend, given directly, from a built-in provider, or the rule.",
      BlendFramesInput, category="multi", decision=Decision(*_DECISION, _RULE))
def blend_frames_tool(inp: BlendFramesInput) -> dict[str, Any]:
    """Blend per plan: `mean` = one long exposure (water, clouds), `max` = trails, `median` =
    moving people vanish, `{"light": [frames]}` = the light of these frames with the detail of
    the whole burst (below), or an area (sky, foreground, water, subject, polygon, a mask cut
    with `segment_object` on the base) from one frame. Frames are aligned to the base; a frame
    of another view is refused, so no foreign skies. Edges mix over about 0.8 % of the long
    side."""
    from lumora.ai.frame_blend import (
        FRAME_BLEND_TASK,
        build_frame_blend_request,
        execute_frame_blend,
    )
    from lumora.ai.session import EditSession
    from lumora.ai.task import TaskError
    from lumora.core.io import write_output

    try:
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
            files = inp.files or ctx["files"]
            frames, _, _ = _load(files)
        else:
            if not inp.files:
                raise ValueError("give files or a prepared request")
            files = inp.files
            frames, seconds, exposures = _load(files)
            req = build_frame_blend_request(frames, None, seconds, exposures)
            plan, by = _decide(FRAME_BLEND_TASK, req, inp.plan, inp.provider, inp.decided_by)
        # areas cut out by hand on the base photo (segment_object) win over computed ones
        own = EditSession.open(files[plan.base])._own_masks()
        res = execute_frame_blend(frames, plan, own)
    except (TaskError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}
    path = write_output(res["image"], Path(inp.output_path), linear=inp.linear,
                        source=files[plan.base])
    result = {"output_path": str(path), "decided_by": by, "plan": plan.model_dump(),
              "aligned": res["aligned"], "combined": res["combined"]}
    if res["borrowed"]:
        result["borrowed"] = res["borrowed"]
    return _with_preview(result, "blend_frames", res["image"], path, inp.preview,
                         {"files": [str(f) for f in files]}, {})
