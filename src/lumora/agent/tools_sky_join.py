"""A stacked night sky joined to a foreground that was shot on its own."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import (
    PreviewOpts,
    _decide,
    _from_request,
    _sky_mask_arg,
    _with_preview,
)

_DECISION = ("Where the sky sits, its brightness and colour against the land, the skyline when "
             "it is not found, and the crop.", "sky_join")
_RULE = ("place by the ridge seen in both, sky at the level of the foreground's own sky (held "
         "back when that lifts it by more than 3 stops), crop to where the sky reaches")


class PrepareSkyJoinInput(BaseModel):
    include_spec: bool = Field(False, description="Also return full instructions and schema")
    sky_path: str = Field(..., description="Sky stacked on the stars: stack_astro output with "
                          "separate_ground false (tracked), or its <out>_sky layer")
    ground_path: str = Field(..., description="Sharp foreground of the same view, camera and "
                             "lens: one frame, or merge_hdr / stack_focus output")
    mask_path: str | None = Field(None, description="Sky mask of the foreground (white = sky)")
    prompt: str | None = None


def _read(sky_path: str, ground_path: str):
    from lumora.core.raw import load

    return load(Path(sky_path)).data, load(Path(ground_path)).data


@tool("prepare_sky_join", "Start an AI decision on joining a stacked (tracked) sky to a "
      "foreground shot on its own. Returns spec_id, both pictures, a first join and "
      "measurements. Decide, then call join_sky.",
      PrepareSkyJoinInput, category="astro", decision=Decision(*_DECISION, _RULE))
def prepare_sky_join_tool(inp: PrepareSkyJoinInput) -> dict[str, Any]:
    """Prepare joining a stacked (tracked) sky to a foreground shot on its own: both pictures,
    the detected sky in red, a first join, how far the camera moved, exposure difference, reach
    of the smeared land."""
    from lumora.ai import external
    from lumora.ai.request import requests_root
    from lumora.ai.sky_join import SKY_JOIN_TASK, build_sky_join_request

    sky, ground = _read(inp.sky_path, inp.ground_path)
    try:
        req = build_sky_join_request(sky, ground, inp.prompt,
                                     _sky_mask_arg(inp.mask_path, ground.shape[:2]))
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}
    d = external.prepare(SKY_JOIN_TASK, req, requests_root([inp.ground_path]), context={
        "sky_path": str(Path(inp.sky_path).resolve()),
        "ground_path": str(Path(inp.ground_path).resolve()), "mask_path": inp.mask_path})
    return external.describe(d, include_spec=inp.include_spec)


class JoinSkyInput(BaseModel):
    sky_path: str | None = Field(None, description="The stacked, tracked sky")
    ground_path: str | None = Field(None, description="The picture with the sharp land")
    mask_path: str | None = Field(None, description=(
        "Your own sky mask, white = sky, instead of the found skyline"))
    output_path: str
    request: str | None = None
    plan: dict[str, Any] | None = Field(None, description=(
        '{"shift": [right, down] | null, "sky_ev": 0, "match_colour": false, "horizon": '
        '[[x, y], ...] | null, "crop": true}'))
    provider: str | None = None
    decided_by: str = "external-agent"
    linear: bool = True
    preview: PreviewOpts | None = PreviewOpts()


@tool("join_sky", "Join a tracked sky to a separate foreground. Finds how far the camera moved, "
      "follows the skyline to the pixel, removes the smeared land above the ridge and matches "
      "the exposure. Also writes <out>_matte.png, the new sky, for sky-only steps. Plan from "
      "prepare_sky_join, given directly, from a built-in provider, or the rule.",
      JoinSkyInput, category="astro", decision=Decision(*_DECISION, _RULE))
def join_sky_tool(inp: JoinSkyInput) -> dict[str, Any]:
    """One picture from `sky_path` (`stack_astro` with `separate_ground: false`, or its
    `<out>_sky` layer) and `ground_path` (one frame, `merge_hdr` or `stack_focus` output; same
    camera and lens, same size). Finds the camera's move from the ridge seen in both, follows
    the skyline to the pixel (trees included), removes the smeared land above it and gives the
    stars there their light back, brings the sky to the level of the foreground's own sky. Land
    away from the skyline is bit-identical. Writes `<out>_matte.png` (share of the new sky) for
    sky-only steps; `join` reports `moved_px`, `match_ev`, `reach_px`, `background_error_pct`,
    `filled_pct`, `uncovered_pct`, `crop`."""
    from lumora.ai.sky_join import SKY_JOIN_TASK, build_sky_join_request, execute_sky_join
    from lumora.ai.task import TaskError
    from lumora.core.frames import save_mask
    from lumora.core.io import write_output

    out = Path(inp.output_path)
    try:
        plan, by, ctx = None, None, {}
        if inp.request:
            plan, by, ctx = _from_request(inp.request, inp.plan)
            by = by or inp.decided_by
        paths = [inp.sky_path or ctx.get("sky_path"), inp.ground_path or ctx.get("ground_path")]
        if not all(paths):
            raise ValueError("give sky_path and ground_path, or a prepared request")
        if any(out.resolve() == Path(p).resolve() for p in paths):
            return {"rejected": True, "reason": "refusing to overwrite a source picture"}
        sky, ground = _read(*paths)
        mask = _sky_mask_arg(inp.mask_path or ctx.get("mask_path"), ground.shape[:2])
        if sky.shape != ground.shape or plan is None:
            req = build_sky_join_request(sky, ground, mask=mask)  # refuses other sizes
            plan, by = _decide(SKY_JOIN_TASK, req, inp.plan, inp.provider, inp.decided_by)
        res = execute_sky_join(sky, ground, plan, mask)
    except (TaskError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}
    path = write_output(res["image"], out, linear=inp.linear, source=paths[1])
    result = {"output_path": str(path), "decided_by": by, "plan": plan.model_dump(),
              "matte_path": str(save_mask(res["matte"], out.with_name(f"{out.stem}_matte.png"))),
              "join": res["report"], "warnings": res["warnings"]}
    return _with_preview(result, "join_sky", res["image"], path, inp.preview,
                         {"files": [str(p) for p in paths]}, {}, stretch_default=True)
