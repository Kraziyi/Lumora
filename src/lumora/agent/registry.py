"""The registry of tools: what a tool is, how one is declared, validated and called.

Tools live in the `tools_*` modules beside this one; `lumora.agent.tools` imports them all
and is what callers use."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from lumora.core.names import closest_name, current_name, unknown

CATEGORIES = {
    "meta": "Discover tools and AI tasks",
    "cull": "Culling: scan, group, choose, rate and hand off a shoot",
    "single": "Single-image rendering and analysis",
    "ai": "AI decision requests, submission and edit history",
    "multi": "Multi-image merges: HDR, focus stacking, panorama",
    "astro": "Night sky: stacking, star trails, meteors, Milky Way",
    "timelapse": "Timelapse sequences",
    "export": "Export and interchange formats",
}


@dataclass(frozen=True)
class Decision:
    """Where an AI (or the user) makes a judgement call for this tool."""

    what: str  # the decision, in one sentence
    task: str | None = None  # lumora.ai.task name that asks a model for it, if any
    fallback: str = ""  # deterministic default when nobody decides


# Arguments that mean the same in every tool that has them. A tool's own description of one
# wins. They are part of what list_tools returns, not of what an MCP client reads at the start.
COMMON_ARGUMENTS = {
    "input_path": "The photo",
    "files": "The photos, in shooting order where that matters",
    "folder": "The folder of photos",
    "output_path": "The file to write; its ending chooses the format",
    "output_dir": "The folder to write into",
    "request": "The request folder that the prepare_ tool returned",
    "plan": "The answer to the request, in the form of its answer schema; null = the rules "
            "decide",
    "decided_by": "Who answered, e.g. the model's name; kept in the history",
    "provider": "Let this built-in model decide instead, see ai_config",
    "prompt": "The person's wish in their own words",
    "node": "A state of the edit, e.g. n3 (edit_log lists them)",
    "note": "A remark kept with the state",
    "strength": "0..1: how much of the plan is applied",
    "max_side": "Longest side of the picture in px",
    "linear": "Write linear light for further steps; false = a finished-looking picture",
    "preview": "Also write a small JPEG to look at",
    "save_layers": "Also write the parts as files of their own",
    "device": "cpu, cuda or mps; null = the GPU when there is one",
    "unlock": "Release these fields instead",
    "locked": "Fields that must stay as they are",
    "review_request": "The request folder of the review step",
    "sharpen_amount": "Strength of the output sharpening",
    "names": "Tools to describe in full",
    "category": "All tools of a category in full, e.g. astro",
    "ids": "Guide fragments to read, from the index or a query",
    "query": "The person's words; finds guide fragments and jobs",
    "genre_hint": "What kind of photo it is, when the person said so, e.g. landscape",
    "n_variants": "How many looks, for kind variants",
    "lock": "Keep the AI from changing these fields later",
}


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: Callable[[BaseModel], Any]
    category: str = "single"
    decision: Decision | None = None
    destructive: bool = False  # requires confirmation in UI / agent
    old_names: tuple[str, ...] = ()  # former names, still accepted

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "input_schema": self.input_schema()}

    def input_schema(self) -> dict[str, Any]:
        """The arguments as a JSON schema, each with a description."""
        schema = self.input_model.model_json_schema()
        for name, prop in schema.get("properties", {}).items():
            if name in COMMON_ARGUMENTS:
                prop.setdefault("description", COMMON_ARGUMENTS[name])
        return schema

    def info(self) -> dict[str, Any]:
        return {**self.schema(), "category": self.category, "destructive": self.destructive,
                "ai_decision": asdict(self.decision) if self.decision else None}

    def validate(self, raw: dict[str, Any]) -> BaseModel:
        """The tool's input model, or a one-line ValueError naming every missing, unknown or
        invalid argument by its dotted path (agents fix their call from it)."""
        return validate_args(self.name, self.input_model, raw)

    def __call__(self, raw: dict[str, Any]) -> Any:
        _RULE_DECISION.set(None)  # a rule decision belongs to the call that made it
        return self.fn(self.validate(raw))


class Registry(dict[str, Tool]):
    """Tools by name. A former name finds its tool too, but is never listed."""

    def __missing__(self, name: str) -> Tool:
        for t in self.values():
            if name in t.old_names:
                return t
        raise KeyError(name)

    def current(self, name: str) -> str:
        """Today's name of a tool."""
        return name if name in self.keys() else self[name].name

    def __contains__(self, name: object) -> bool:
        return super().__contains__(name) or any(name in t.old_names for t in self.values())


REGISTRY = Registry()


def tool(name: str, description: str, input_model: type[BaseModel], *,
         category: str = "single", decision: Decision | None = None,
         destructive: bool = False, old_names: tuple[str, ...] = ()):
    if category not in CATEGORIES:
        raise ValueError(f"unknown tool category {category!r}")

    if (name.startswith("prepare_") and "get_task_spec" not in description
            and decision and decision.task):
        description += (" Call get_task_spec once per task per conversation. Refetch only "
                        "when spec_id changes, or pass include_spec=true for the full spec.")

    def deco(fn):
        REGISTRY[name] = Tool(name, description, input_model, fn, category, decision,
                              destructive, old_names)
        return fn

    return deco


def catalog(category: str | None = None) -> list[dict[str, Any]]:
    """Every tool's name, description, input schema, category and AI decision point."""
    return [t.info() for t in REGISTRY.values() if category in (None, t.category)]


def run_tool(name: str, args: dict[str, Any]) -> Any:
    """Validate `args` against the tool's input model and run it."""
    if name not in REGISTRY:
        raise unknown("tool", name, REGISTRY, "list_tools (lumora tool list) lists them")
    return REGISTRY[name](args)


def _models(annotation: Any) -> list[type[BaseModel]]:
    """Pydantic models reachable from a field annotation (Optional[M], list[M], M | None)."""
    import typing

    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for a in typing.get_args(annotation) for m in _models(a)]


def unknown_fields(model: type[BaseModel], raw: Any, prefix: str = "") -> list[str]:
    """Messages for keys in RAW that MODEL (or its nested models) does not have."""
    if not isinstance(raw, dict):
        return []
    fields = model.model_fields
    names = set(fields) | {f.alias for f in fields.values() if f.alias}
    out = []
    for given, value in raw.items():
        key = current_name(model, given, raw)
        path = f"{prefix}{key}"
        if key not in names:
            near = closest_name(key, sorted(names))
            hint = f" (did you mean '{prefix}{near}'?)" if near else ""
            out.append(f"unknown argument '{path}'{hint}")
            continue
        field = fields.get(key) or next(f for f in fields.values() if f.alias == key)
        for sub in _models(field.annotation)[:1]:
            items = value if isinstance(value, list) else [value]
            for i, item in enumerate(items):
                idx = f"{path}[{i}]." if isinstance(value, list) else f"{path}."
                out += unknown_fields(sub, item, idx)
    return out


def validate_args(name: str, model: type[BaseModel], raw: Any) -> BaseModel:
    if not isinstance(raw, dict):
        raise ValueError(f"{name}: arguments must be a JSON object")
    problems = unknown_fields(model, raw)
    try:
        inp = model.model_validate(raw)
    except ValidationError as e:
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"] if not str(x).startswith("function-"))
            if err["type"] == "missing":
                problems.append(f"missing argument '{loc}'")
            elif err["type"] != "extra_forbidden":  # unknown_fields named it already
                problems.append(f"'{loc}': {' '.join(err['msg'].split())}")
            elif not any(f"'{loc}'" in p for p in problems):
                problems.append(f"'{loc}': {' '.join(err['msg'].split())}")
        inp = None
    if problems:
        raise ValueError(f"{name}: " + "; ".join(dict.fromkeys(problems)))
    return inp

# the rule decision of the running call, for `_rule_confidence` (tools_common)
_RULE_DECISION: ContextVar[dict[str, Any] | None] = ContextVar("rule_decision", default=None)
