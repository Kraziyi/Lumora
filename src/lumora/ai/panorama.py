"""The panorama decision: projection, frames, blending and crop (issue #12).

The model sees a numbered contact sheet of the frames and a quick stitch in each candidate
projection with the largest crop without empty corners outlined, plus which frames did not
connect, pairwise match confidences and the field of view. It decides the projection,
frames to drop, wave correction, blend, exposure compensation and the crop. Rule fallback:
rectilinear (plane) up to 75 x 75 degrees, cylindrical for a wider single row, spherical
otherwise; automatic crop; multi-band blend; exposure compensation on.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from lumora.ai.task import AITask, TaskError, register_task

MAX_FRAMES = 60
PLANE_MAX_FOV = 75.0
CYLINDER_MAX_VFOV = 70.0
PLANE_LIMIT_FOV = 140.0  # beyond this a rectilinear projection explodes


class PanoramaRequest(BaseModel):
    frames: int
    kept: list[int]
    dropped: list[int] = Field([], description="Frames that matched no other frame")
    pairs: list[dict[str, Any]] = Field([], description="{a, b, confidence, inliers}")
    fov_h_deg: float
    fov_v_deg: float
    previews: list[str] = Field([], description="Projection shown in images 1..k")
    prompt: str | None = None
    thumbnails: list[bytes] = Field([], exclude=True, repr=False)


class PanoramaPlan(BaseModel):
    projection: Literal["spherical", "cylindrical", "plane", "mercator", "stereographic"] = \
        "spherical"
    exclude: list[int] = []
    wave: Literal["horiz", "vert", "none"] = "horiz"
    blend: Literal["multiband", "feather"] = "multiband"
    exposure: bool = True
    skyline: bool = Field(True, description="Keep seams off the skyline and match sky and "
                                            "ground apart when their light changed apart")
    crop: Literal["auto", "none"] | list[float] = Field(
        "auto", description='"auto" (largest rectangle without empty corners), "none", or '
                            "[x0, y0, x1, y1] in 0..1 of the stitched preview")
    reason: str = ""


SYSTEM = """You plan a panorama stitch.
Image 0 is a contact sheet of the frames, numbered. Images 1..k are quick stitches in the
projections listed in `previews`, each with the automatic crop (largest rectangle without
empty corners) outlined in green.
Measurements: kept (frames that connected), dropped (frames that matched nothing), pairs
(match confidence; < 1 is weak), fov_h_deg / fov_v_deg (field of view of the whole set).
Decide:
- projection: "plane" keeps straight lines straight but stretches the edges (only for
  < ~75 degrees); "cylindrical" for a wide single row (verticals stay vertical);
  "spherical" for very wide or multi-row sets; "mercator" / "stereographic" for effect.
- exclude: frames to drop (a duplicate, a frame with a passing person, a bad exposure).
- wave: "horiz" for a horizontal sweep (straightens a wavy horizon), "vert" for a
  vertical one, "none" if the result looks bent.
- blend: "multiband" (seamless; default) or "feather" (softer, for moving water or clouds).
- exposure: true to equalise brightness between frames.
- skyline: true (default) keeps seams off the skyline and matches the brightness of sky and
  ground apart; false when a stitch shows a rim along the skyline or there is no sky.
- crop: "auto", "none" (keep the empty corners), or [x0, y0, x1, y1] in 0..1 of the
  preview of the chosen projection (e.g. keep more sky than the automatic crop).
Answer with one JSON object only:
{"projection": str, "exclude": [int], "wave": "horiz" | "vert" | "none",
 "blend": "multiband" | "feather", "exposure": bool, "skyline": bool,
 "crop": "auto" | "none" | [x0, y0, x1, y1], "reason": str}"""


class PanoramaTask(AITask[PanoramaRequest, PanoramaPlan]):
    name = "panorama"
    old_names = ("panorama_plan",)
    output = PanoramaPlan

    def system(self) -> str:
        return SYSTEM

    def message(self, req: PanoramaRequest) -> tuple[str, list[bytes]]:
        lines = [json.dumps(req.model_dump(exclude={"thumbnails", "prompt"}))]
        if req.prompt:
            lines.append(f"Photographer's note: {req.prompt}")
        return "\n".join(lines), list(req.thumbnails)

    def check(self, req: PanoramaRequest, out: PanoramaPlan) -> None:
        bad = [i for i in out.exclude if not 0 <= i < req.frames]
        if bad:
            raise TaskError(f"exclude has frames out of range 0..{req.frames - 1}: {bad}")
        left = [i for i in req.kept if i not in set(out.exclude)]
        if len(left) < 2:
            raise TaskError("at least 2 connected frames must remain")
        if out.projection == "plane" and max(req.fov_h_deg, req.fov_v_deg) > PLANE_LIMIT_FOV:
            raise TaskError(f"plane projection cannot show {req.fov_h_deg:.0f} degrees; use "
                            "cylindrical or spherical")
        if isinstance(out.crop, list):
            if len(out.crop) != 4:
                raise TaskError("crop needs [x0, y0, x1, y1]")
            x0, y0, x1, y1 = out.crop
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise TaskError("crop must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")

    def fallback(self, req: PanoramaRequest) -> PanoramaPlan:
        h, v = req.fov_h_deg, req.fov_v_deg
        if h <= PLANE_MAX_FOV and v <= PLANE_MAX_FOV:
            proj = "plane"
        elif v <= CYLINDER_MAX_VFOV:
            proj = "cylindrical"
        else:
            proj = "spherical"
        why = f"rule: {proj} for {h:.0f} x {v:.0f} degrees, automatic crop"
        if req.dropped:
            why += f", frames {req.dropped} did not connect"
        return PanoramaPlan(projection=proj, wave="vert" if v > 1.5 * h else "horiz",
                            reason=why)

    def confidence(self, req: PanoramaRequest, out: PanoramaPlan) -> float:
        """How surely the frames belong together: a frame hanging on a weak match may sit in
        the wrong place."""
        if req.dropped:
            return 0.4
        best = {i: 0.0 for i in req.kept}
        for p in req.pairs:
            for i in (p["a"], p["b"]):
                if i in best:
                    best[i] = max(best[i], float(p["confidence"]))
        weakest = min(best.values(), default=0.0)
        return 0.9 if weakest >= 1.3 else 0.7 if weakest >= 1.0 else 0.5

    def dump(self, req: PanoramaRequest) -> tuple[dict[str, Any], list[bytes]]:
        return req.model_dump(mode="json"), list(req.thumbnails)

    def load(self, data: dict[str, Any], images: list[bytes]) -> PanoramaRequest:
        return PanoramaRequest.model_validate({**data, "thumbnails": images})


PANORAMA_TASK = register_task(PanoramaTask())


def candidate_projections(fov_h: float, fov_v: float) -> list[str]:
    out = ["spherical", "cylindrical"]
    if max(fov_h, fov_v) <= 110:
        out.append("plane")
    return out


def _preview_jpeg(res: dict[str, np.ndarray], max_side: int = 768) -> bytes:
    import cv2

    from lumora.ai.frames import downscale
    from lumora.ai.request import encode_jpeg
    from lumora.core.io import to_display
    from lumora.multi.panorama import largest_valid_rect

    pano, mask = res["panorama"], res["mask"]
    x0, y0, x1, y1 = largest_valid_rect(mask)
    small = to_display(downscale(pano, max_side))
    s = small.shape[1] / pano.shape[1]
    disp = np.ascontiguousarray(small, np.float32)
    cv2.rectangle(disp, (int(x0 * s), int(y0 * s)), (int(x1 * s) - 1, int(y1 * s) - 1),
                  (0.1, 1.0, 0.2), 1)
    return encode_jpeg(disp)


def build_panorama_request(frames: Sequence[np.ndarray], prompt: str | None = None,
                           model=None) -> tuple[PanoramaRequest, Any]:
    """Estimate cameras on (downscaled) frames and package a request. Returns (request,
    model) so the caller can store the model for the stitch."""
    from lumora.ai.frames import contact_sheet, downscale
    from lumora.multi.panorama import estimate_cameras, render_panorama

    if not 2 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"a panorama needs 2..{MAX_FRAMES} frames")
    model = model or estimate_cameras(frames)
    fov_h, fov_v = model.fov_deg()
    projs = candidate_projections(fov_h, fov_v)
    small = [downscale(f, 640) for f in frames]
    previews = [_preview_jpeg(render_panorama(small, model, projection=p, seams=False))
                for p in projs]
    sheet, _ = contact_sheet(small)
    req = PanoramaRequest(frames=len(frames), kept=model.kept, dropped=model.dropped,
                          pairs=model.pairs, fov_h_deg=round(fov_h, 1),
                          fov_v_deg=round(fov_v, 1), previews=projs, prompt=prompt,
                          thumbnails=[sheet, *previews])
    return req, model


def _skies(frames: Sequence[np.ndarray], kept: list[int]) -> list[np.ndarray] | None:
    """Sky masks of the frames, or None unless every kept frame shows sky and ground."""
    from lumora.ai.frames import downscale
    from lumora.masks.semantic import compute_masks

    out = []
    for i, f in enumerate(frames):
        if i not in kept:
            out.append(np.zeros((8, 8), np.float32))
            continue
        m = compute_masks(downscale(f, 1024), ["sky"]).masks.get("sky")
        if m is None or not 0.05 < float((m > 0.5).mean()) < 0.95:
            return None
        out.append(m)
    return out


def execute_panorama(frames: Sequence[np.ndarray], plan: PanoramaPlan, model=None,
                     scale: float = 1.0) -> dict[str, Any]:
    """Stitch with the plan. `model` (from the request) is reused unless the plan drops
    frames or changes the wave correction; then cameras are estimated again on the rest.
    Returns {'panorama', 'mask', 'crop' (pixel box or None), 'gains', 'kept'}."""
    from lumora.multi.panorama import (
        PanoModel,
        estimate_cameras,
        largest_valid_rect,
        render_panorama,
    )

    keep = [i for i in range(len(frames)) if i not in set(plan.exclude)]
    if model is None or plan.exclude or plan.wave != "horiz":
        sub = estimate_cameras([frames[i] for i in keep], wave=plan.wave)
        model = PanoModel(work_scale=sub.work_scale, size=sub.size,
                          kept=[keep[i] for i in sub.kept], cameras=sub.cameras,
                          dropped=[keep[i] for i in sub.dropped], pairs=sub.pairs)
    res = render_panorama(frames, model, projection=plan.projection, blend=plan.blend,
                          exposure=plan.exposure, scale=scale,
                          skies=_skies(frames, model.kept) if plan.skyline else None)
    pano, mask = res["panorama"], res["mask"]
    h, w = mask.shape
    if plan.crop == "auto":
        box = largest_valid_rect(mask)
    elif plan.crop == "none":
        box = None
    else:
        x0, y0, x1, y1 = plan.crop
        box = (round(x0 * w), round(y0 * h), max(round(x1 * w), round(x0 * w) + 1),
               max(round(y1 * h), round(y0 * h) + 1))
    if box is not None:
        x0, y0, x1, y1 = box
        pano, mask = pano[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    return {"panorama": pano, "mask": mask, "crop": box,
            "gains": [float(g) for g in res["gains"]],
            "ground_gains": None if res["ground_gains"] is None else
            [float(g) for g in res["ground_gains"]], "kept": model.kept}
