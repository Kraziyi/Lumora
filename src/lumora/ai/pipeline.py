"""Run the deterministic steps of a multi-image job in one call (issue #74).

A recipe is a list of executing tools; each reads what the step before it wrote. Steps run on
their rules, on a plan given for that step, or on a named provider, and report who decided,
how sure the rule was, and the checks that fired. In `review` mode a step the rule is unsure
about stops the run with a prepared request for that step only; the same call with the answer
in `plans` continues after the steps already done.

Finished steps are kept in `<output name>.steps/` until the run completes.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

RECIPES: dict[str, dict[str, Any]] = {
    "hdr": {"title": "Bracketed exposures into one picture", "steps": ["merge_hdr"]},
    "focus": {"title": "Focus stack", "steps": ["stack_focus"]},
    "panorama": {"title": "Panorama", "steps": ["stitch_panorama"]},
    "milky_way": {"title": "Milky Way: stack sky and ground, remove light pollution, clean the "
                           "sky", "steps": ["stack_astro", "remove_background",
                                            "process_milky_way"]},
    "night_panorama": {"title": "Night panorama: stitch, remove light pollution, clean the sky",
                       "steps": ["stitch_panorama", "remove_background", "process_milky_way"]},
    "star_trails": {"title": "Star trails", "steps": ["stack_star_trails"]},
}
PREPARE = {"merge_hdr": "prepare_hdr", "stack_focus": "prepare_focus",
           "stitch_panorama": "prepare_panorama", "stack_astro": "prepare_astro_stack",
           "remove_background": "prepare_background", "process_milky_way": "prepare_milky_way",
           "stack_star_trails": "prepare_star_trails"}
MANIFEST = "steps.json"
KEEP = ("decided_by", "confidence", "warnings", "checks")


def _key(tool: str, inputs: list[str], plan: Any) -> str:
    """Identifies a finished step: the tool, its input files as they are now, and its plan."""
    stamp = []
    for f in inputs:
        st = Path(f).stat()
        stamp.append([str(Path(f).resolve()), st.st_size, st.st_mtime_ns])
    return hashlib.sha256(json.dumps([tool, stamp, plan]).encode()).hexdigest()[:16]


def run_pipeline(recipe: str, files: list[str], output_path: str | Path,
                 plans: dict[str, dict[str, Any]] | None = None, provider: str | None = None,
                 keep_steps: bool = False, decided_by: str = "external-agent"
                 ) -> dict[str, Any]:
    from lumora.agent.tools import run_tool

    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}; use one of {', '.join(RECIPES)}")
    steps, plans = RECIPES[recipe]["steps"], dict(plans or {})
    unknown = sorted(set(plans) - set(steps))
    if unknown:
        raise ValueError(f"plans for {unknown}, but {recipe} runs {steps}")
    missing = [f for f in files if not Path(f).is_file()]
    if missing or not files:
        raise ValueError(f"files not found: {missing}" if missing else "give the photos")
    out = Path(output_path)
    if any(out.resolve() == Path(f).resolve() for f in files):
        raise ValueError("refusing to overwrite a source photo")
    work = out.with_name(out.stem + ".steps")
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / MANIFEST
    done = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}

    report: list[dict[str, Any]] = []
    warnings: list[str] = []
    inputs, last = [str(f) for f in files], {}
    for i, tool in enumerate(steps):
        final = i == len(steps) - 1
        target = out if final else work / f"{i + 1}_{tool}.tif"
        plan = plans.get(tool)
        key = _key(tool, inputs, plan)
        kept = done.get(tool)
        if kept and kept["key"] == key and Path(kept["output"]).is_file():
            step = {**kept["step"], "reused": True}
        else:
            source = {"files": inputs} if i == 0 else {"input_path": inputs[0]}
            args = {**source, "output_path": str(target), "decided_by": decided_by,
                    "preview": {"max_side": 768} if final else None}
            if plan is not None:
                args["plan"] = plan
            elif provider is not None:
                args["provider"] = provider
            last = run_tool(tool, args)
            if last.get("rejected"):
                return {"status": "rejected", "step": tool, "reason": last["reason"],
                        "steps": report}
            step = {"tool": tool, **{k: last[k] for k in KEEP if last.get(k) not in (None, [])}}
            if "review" in last:  # review mode, and the rule is not sure
                from lumora.ai.task import CONFIDENCE_THRESHOLD

                ask = run_tool(PREPARE[tool], source)
                return {"status": "paused", "step": tool, "steps": report, "request": ask,
                        "reason": f"the rule is unsure about {tool} (confidence "
                                  f"{step['confidence']:.2f} < {CONFIDENCE_THRESHOLD:g})",
                        "next": f"decide, then call again with plans: {{\"{tool}\": <plan>}}; "
                                "finished steps are not repeated"}
            done[tool] = {"key": key, "output": str(last["output_path"]), "step": step}
            manifest.write_text(json.dumps(done), encoding="utf-8")
        report.append(step)
        warnings += [f"{tool}: {w}" for w in step.get("warnings", []) + step.get("checks", [])]
        inputs = [done[tool]["output"]]
    if not keep_steps:
        shutil.rmtree(work)
    res: dict[str, Any] = {"status": "done", "recipe": recipe, "output_path": str(out),
                           "steps": report, "warnings": warnings,
                           "next": {"tool": "prepare_edit", "input_path": str(out)}}
    if last.get("preview_path"):
        res["preview_path"] = last["preview_path"]
        if warnings:  # numbers first: look only when something is off
            res["images"] = [last["preview_path"]]
    return res
