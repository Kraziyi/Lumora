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

NIGHT = "night_landscape"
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
    NIGHT: {"title": "Milky Way landscape from all files of an evening: sorted, darks and flats "
                     "applied, land merged (HDR, focus), sky stacked and joined to it",
            "steps": ["night_sets", "merge_hdr", "stack_focus", "stack_astro", "join_sky",
                      "remove_background", "process_milky_way"]},
}
PREPARE = {"merge_hdr": "prepare_hdr", "stack_focus": "prepare_focus",
           "stitch_panorama": "prepare_panorama", "stack_astro": "prepare_astro_stack",
           "remove_background": "prepare_background", "process_milky_way": "prepare_milky_way",
           "stack_star_trails": "prepare_star_trails", "join_sky": "prepare_sky_join",
           "night_sets": "prepare_night_sets"}
MANIFEST = "steps.json"
KEEP = ("decided_by", "confidence", "warnings", "checks")


def _key(tool: str, inputs: list[str], plan: Any) -> str:
    """Identifies a finished step: the tool, its input files as they are now, and its plan."""
    stamp = []
    for f in inputs:
        st = Path(f).stat()
        stamp.append([str(Path(f).resolve()), st.st_size, st.st_mtime_ns])
    return hashlib.sha256(json.dumps([tool, stamp, plan]).encode()).hexdigest()[:16]


class Stopped(Exception):
    """A step was refused, or waits for an answer: `result` goes back to the caller."""

    def __init__(self, result: dict[str, Any]):
        super().__init__(result.get("reason", ""))
        self.result = result


class Steps:
    """Runs tools one after another, keeps what they wrote and skips what is already done."""

    def __init__(self, out: Path, plans: dict[str, Any], provider: str | None, decided_by: str):
        self.out, self.plans, self.provider, self.by = out, plans, provider, decided_by
        self.work = out.with_name(out.stem + ".steps")
        self.work.mkdir(parents=True, exist_ok=True)
        self.manifest = self.work / MANIFEST
        self.done: dict[str, Any] = json.loads(self.manifest.read_text(encoding="utf-8")) \
            if self.manifest.is_file() else {}
        self.report: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self.last: dict[str, Any] = {}

    def path(self, name: str) -> Path:
        return self.work / name

    def add(self, step: dict[str, Any]) -> None:
        self.report.append(step)
        self.warnings += [f"{step['tool']}: {w}"
                          for w in step.get("warnings", []) + step.get("checks", [])]

    def keep(self, name: str, key: str, output: Path | str, step: dict[str, Any]) -> None:
        self.done[name] = {"key": key, "output": str(output), "step": dict(step)}
        self.manifest.write_text(json.dumps(self.done), encoding="utf-8")

    def kept(self, name: str, key: str) -> dict[str, Any] | None:
        old = self.done.get(name)
        if old and old["key"] == key and Path(old["output"]).is_file():
            return old
        return None

    def run(self, tool: str, source: dict[str, Any], target: Path, *, name: str | None = None,
            plan: dict[str, Any] | None = None, options: dict[str, Any] | None = None,
            show: tuple[str, ...] = (), final: bool = False, may_fail: bool = False
            ) -> dict[str, Any]:
        """Run `tool` on `source` (the arguments that name its pictures). `plan` is the plan
        when the caller gave none for this tool, `options` go to the tool only, not to its
        prepare step, `show` names results to report. Returns the step."""
        from lumora.agent.tools import run_tool
        from lumora.ai.task import CONFIDENCE_THRESHOLD

        name, options = name or tool, options or {}
        given = self.plans.get(tool)
        plan = plan if given is None else given
        key = _key(tool, _files_in([source, options]), [plan, options] if options else plan)
        old = self.kept(name, key)
        if old and Path(old["output"]) == target:  # not one that a later step wrote over
            step = {**old["step"], "reused": True}
            self.add(step)
            return step
        args = {**source, **options, "output_path": str(target),
                "preview": {"max_side": 768} if final else None,
                "decided_by": self.by if given is not None else "rule"}
        if plan is not None:
            args["plan"] = plan
        elif self.provider is not None:
            args["provider"] = self.provider
        self.last = last = run_tool(tool, args)
        if last.get("rejected"):
            if may_fail:
                return {"tool": tool, "rejected": last["reason"]}
            raise Stopped({"status": "rejected", "step": tool, "reason": last["reason"],
                           "steps": self.report})
        step = {"tool": tool, **{k: last[k] for k in (*KEEP, *show)
                                 if last.get(k) not in (None, [])}}
        if "review" in last:  # review mode, and the rule is not sure
            raise Stopped(self.ask(tool, source, step["confidence"], CONFIDENCE_THRESHOLD))
        self.keep(name, key, last["output_path"], step)
        self.add(step)
        return step

    def ask(self, tool: str, source: dict[str, Any], confidence: float, enough: float
            ) -> dict[str, Any]:
        from lumora.agent.tools import run_tool

        return {"status": "paused", "step": tool, "steps": self.report,
                "request": run_tool(PREPARE[tool], source),
                "reason": f"the rule is unsure about {tool} (confidence "
                          f"{confidence:.2f} < {enough:g})",
                "next": f"decide, then call again with plans: {{\"{tool}\": <plan>}}; "
                        "finished steps are not repeated"}

    def finish(self, recipe: str, keep_steps: bool, **more: Any) -> dict[str, Any]:
        if not keep_steps:
            shutil.rmtree(self.work)
        res: dict[str, Any] = {"status": "done", "recipe": recipe, "output_path": str(self.out),
                               "steps": self.report,
                               "warnings": list(dict.fromkeys(self.warnings)), **more,
                               "next": {"tool": "prepare_edit", "input_path": str(self.out)}}
        if self.last.get("preview_path"):
            res["preview_path"] = self.last["preview_path"]
            if self.warnings:  # numbers first: look only when something is off
                res["images"] = [self.last["preview_path"]]
        return res


def _files_in(value: Any) -> list[str]:
    """Every existing file named in tool arguments."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [f for v in value for f in _files_in(v)]
    return [value] if isinstance(value, str) and Path(value).is_file() else []


def run_pipeline(recipe: str, files: list[str], output_path: str | Path,
                 plans: dict[str, dict[str, Any]] | None = None, provider: str | None = None,
                 keep_steps: bool = False, decided_by: str = "external-agent"
                 ) -> dict[str, Any]:
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}; use one of {', '.join(RECIPES)}")
    steps, plans = RECIPES[recipe]["steps"], dict(plans or {})
    unknown = sorted(set(plans) - set(steps))
    if unknown:
        raise ValueError(f"plans for {unknown}, but {recipe} runs {steps}")
    if not files:
        raise ValueError("give the photos")
    if recipe == NIGHT:
        from lumora.ai.night_sets import find_files

        files = [str(f) for f in find_files(files)]
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise ValueError(f"files not found: {missing}")
    out = Path(output_path)
    if any(out.resolve() == Path(f).resolve() for f in files):
        raise ValueError("refusing to overwrite a source photo")
    run = Steps(out, plans, provider, decided_by)
    try:
        if recipe == NIGHT:
            from lumora.ai.night_landscape import run_night

            return run.finish(recipe, keep_steps, **run_night(run, files))
        at = {"files": [str(f) for f in files]}
        for i, tool in enumerate(steps):
            final = i == len(steps) - 1
            run.run(tool, at, out if final else run.path(f"{i + 1}_{tool}.tif"), final=final)
            at = {"input_path": run.done[tool]["output"]}
    except Stopped as stop:
        return stop.result
    return run.finish(recipe, keep_steps)
