"""The `night_landscape` recipe of `run_pipeline`: every file of an evening to one linear picture.

    night_sets        what each frame is for (lumora.ai.night_sets)
    average           equal exposures of one focus position against noise (no decision)
    merge_hdr         per focus position, all to the same reference exposure
    stack_focus       the positions, aligned on the land only
    stack_astro       the sky frames, registered on the stars
    join_sky          the sky behind the land
    remove_background, process_milky_way: the sky only, when a plan or a provider asks for
                      them. No rule can tell the glow of a town from the Milky Way

Darks and flats go to every step that reads RAW files. Without frames of the land, the land
comes from the sky frames, as in the `milky_way` recipe.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from lumora.ai.night_sets import NightFrame
    from lumora.ai.pipeline import Steps

CLEANUP = ("remove_background", "process_milky_way")
SAME = 0.25  # stops: closer exposures are repeats, not a bracket


def run_night(run: Steps, files: list[str]) -> dict[str, Any]:
    sets = _sort(run, files)
    order, frames = sets["files"], sets["frames"]
    at = {k: [order[i] for i in sets["plan"][k]] for k in ("sky", "darks", "flats")}
    ground = sets["plan"]["foreground"]
    raw = any(frames[i].raw for i in sets["plan"]["sky"])
    cal = {k: at[k] for k in ("darks", "flats")} if raw and (at["darks"] or at["flats"]) else None
    options = {"calibration": cal} if cal else {}

    land = _land(run, [[(order[i], frames[i]) for i in p] for p in ground], options)
    cleanup = [t for t in CLEANUP if t in run.plans or run.provider is not None]
    if land is None:
        run.warnings.append("no frames of the foreground: the land comes from the sky frames, "
                            "so it is only as clean and deep as they are")
        run.run("stack_astro", {"files": at["sky"]}, run.path("stack.tif") if cleanup else run.out,
                options=options, final=not cleanup)
        last, mask = "stack_astro", {}
    else:
        run.run("stack_astro", {"files": at["sky"]}, run.path("sky.tif"),
                options={**options, "sky_only": True})
        run.run("join_sky", {"sky_path": run.done["stack_astro"]["output"], "ground_path": land},
                run.path("joined.tif") if cleanup else run.out, show=("matte_path", "join"),
                final=not cleanup)
        last, matte = "join_sky", run.out.with_name(f"{run.out.stem}_matte.png")
        made = Path(run.done["join_sky"]["step"]["matte_path"])
        if made.resolve() != matte.resolve():
            shutil.copyfile(made, matte)
        mask = {"mask_path": str(matte)}
    for tool in cleanup:
        final = tool == cleanup[-1]
        run.run(tool, {"input_path": run.done[last]["output"], **mask},
                run.out if final else run.path(f"{tool}.tif"), final=final)
        last = tool
    for step in run.report:
        step.pop("matte_path", None)
    more: dict[str, Any] = {"matte_path": mask["mask_path"]} if mask else {}
    if not cleanup:
        more["sky_cleanup"] = ("light pollution was not touched: to remove it, look at "
                               "prepare_background and prepare_milky_way of the result"
                               + (" with mask_path = matte_path" if mask else ""))

    def name(i: int) -> str:
        return Path(order[i]).name

    p = sets["plan"]
    placed = {*p["sky"], *p["darks"], *p["flats"], *(i for q in ground for i in q)}
    return {**more, "sets": {"sky": [name(i) for i in p["sky"]],
                             "foreground": [[name(i) for i in q] for q in ground],
                             "darks": [name(i) for i in p["darks"]],
                             "flats": [name(i) for i in p["flats"]],
                             "unused": [name(i) for i in range(len(order)) if i not in placed]}}


def _sort(run: Steps, files: list[str]) -> dict[str, Any]:
    """The answer to `night_sets`, with the measurements, kept between calls."""
    from lumora.agent.tools_common import _decide, _rule_confidence
    from lumora.ai.night_sets import (
        NIGHT_SETS_TASK,
        NightFrame,
        NightSetsRequest,
        build_night_sets_request,
    )
    from lumora.ai.pipeline import Stopped, _key
    from lumora.ai.task import CONFIDENCE_THRESHOLD, TaskError

    seen_at, seen_key = run.path("night.json"), _key("measure", files, None)
    if run.kept("measure", seen_key):
        seen = json.loads(seen_at.read_text(encoding="utf-8"))
        req = NightSetsRequest.model_validate(seen["request"])
    if not run.kept("measure", seen_key) or run.provider is not None:  # a model needs the pictures
        req, ordered = build_night_sets_request([Path(f) for f in files])
        seen = {"request": req.model_dump(mode="json"), "files": [str(f) for f in ordered]}
        seen_at.write_text(json.dumps(seen), encoding="utf-8")
        run.keep("measure", seen_key, seen_at, {})
    try:
        plan, by = _decide(NIGHT_SETS_TASK, req, run.plans.get("night_sets"), run.provider,
                           run.by)
    except TaskError as e:
        raise Stopped({"status": "rejected", "step": "night_sets", "reason": str(e),
                       "rejected": True, "steps": run.report}) from e
    step = {"tool": "night_sets", "decided_by": by, "reason": plan.reason}
    unsure = _rule_confidence({"decided_by": by})
    if "review" in unsure:
        raise Stopped(run.ask("night_sets", {"files": files}, unsure["confidence"],
                              CONFIDENCE_THRESHOLD))
    step |= unsure
    run.add(step)
    return {"plan": plan.numbers(), "files": seen["files"],
            "frames": [NightFrame.model_validate(f) for f in seen["request"]["frames"]]}


def _land(run: Steps, positions: Sequence[Sequence[tuple[str, NightFrame]]],
          options: dict[str, Any]) -> str | None:
    """One picture of the land, or None without frames of it."""
    done: list[str] = []
    shared: dict[str, Any] | None = None  # every position is merged like the first one
    level = 0.0
    for k, position in enumerate(positions, 1):
        steps: list[list[tuple[str, NightFrame]]] = []  # equal exposures together, dark to bright
        for item in sorted(position, key=lambda x: x[1].light()):
            if steps and item[1].light() - steps[-1][0][1].light() < SAME:
                steps[-1].append(item)
            else:
                steps.append([item])
        lights = [s[0][1].light() for s in steps]
        repeats = any(len(s) > 1 for s in steps)
        files = [s[0][0] for s in steps]
        if repeats or len(positions) == len(steps) == 1:
            files = [_average(run, [f for f, _ in s], run.path(f"land{k}_{j}.tif"), options)
                     for j, s in enumerate(steps, 1)]
        if len(files) == 1:
            done += files
            continue
        plan = None
        if shared is not None:
            ref = int(np.argmin([abs(v - level) for v in lights]))
            plan = {"mode": shared["mode"], "reference": ref, "deghost": shared["deghost"]}
        name = f"merge_hdr_{k}"
        run.run("merge_hdr", {"files": files, "exposures": [2.0**(v - lights[0]) for v in lights]},
                run.path(f"land{k}.tif"), name=name, plan=plan, show=("plan",),
                options=None if repeats else options)
        step = run.report[-1]
        used = step.pop("plan")
        if shared is None:
            shared, level = used, lights[used["reference"]]
        done.append(run.done[name]["output"])
    if len(done) < 2:
        return done[0] if done else None
    return _focus(run, done, options)


def _average(run: Steps, files: list[str], target: Path, options: dict[str, Any]) -> str:
    """Frames of equal exposure and focus as one linear picture: the mean, from five frames on
    without what only one of them shows."""
    from lumora.ai.pipeline import _files_in, _key
    from lumora.core.calibrate import Calibration, CalibrationError
    from lumora.core.frames import load_compact
    from lumora.core.io import write_output
    from lumora.multi.astro_stack import combine

    name, key = target.stem, _key("average", files + _files_in(options), None)
    if old := run.kept(name, key):
        return old["output"]
    spec = options.get("calibration")
    try:
        frames, paths = load_compact(files, calibration=Calibration(**spec) if spec else None)
    except CalibrationError as e:
        from lumora.ai.pipeline import Stopped

        raise Stopped({"status": "rejected", "step": "average", "reason": str(e),
                       "rejected": True, "steps": run.report}) from e
    out = frames[0] if len(frames) == 1 else combine(
        frames, "sigma_clip" if len(frames) >= 5 else "mean")
    path = write_output(np.asarray(out, np.float32), target, linear=True, source=paths[0])
    run.keep(name, key, path, {})
    return str(path)


def _focus(run: Steps, files: list[str], options: dict[str, Any]) -> str:
    """Focus positions into one picture, aligned on the land: the stars moved between them."""
    from lumora.ai.sky_join import find_sky
    from lumora.core.frames import save_mask
    from lumora.core.raw import is_raw, load

    if not any(is_raw(Path(f)) for f in files):
        options = {}
    sky, _ = find_sky(load(Path(files[0])).data)
    areas = {}
    if sky is not None:
        mask = save_mask(sky, run.path("land_sky.png"))
        areas = {"areas": {"align": {"path": str(mask), "invert": True}}}
    target = run.path("land.tif")
    step = run.run("stack_focus", {"files": files, **areas}, target, options=options,
                   may_fail=bool(areas))
    if "rejected" in step:  # nothing to hold on to in the land: a tripod did not move
        run.run("stack_focus", {"files": files}, target, options={**options, "align": False})
        run.warnings.append(f"stack_focus: not aligned ({step['rejected']})")
    return run.done["stack_focus"]["output"]
