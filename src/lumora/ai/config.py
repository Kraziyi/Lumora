"""Which models Lumora asks, and how: a small TOML file instead of only an environment variable.

Lookup order (later wins): the user file, then the photo folder's state dir `config.toml`
(`<photo folder>/.lumora/config.toml`, or under $LUMORA_HOME, see lumora.core.state) for the
photos being edited, then `$LUMORA_GRADER` for the chain. The user file is `$LUMORA_CONFIG`,
or `config.toml` in the platform's config folder (`%APPDATA%\\lumora` on Windows,
`~/Library/Application Support/lumora` on macOS, `$XDG_CONFIG_HOME/lumora` or
`~/.config/lumora` elsewhere).

    [ai]
    chain = ["claude", "openai-compat:qwen2.5vl@http://localhost:11434/v1"]
    allow_remote = true          # false: never send a preview off this machine
    mode = "auto"                # off | auto | review | ai (issue #74)

    [ai.providers.claude]        # options for every spec of this kind
    effort = "medium"
    timeout = 120

    [ai.providers.openai-compat]
    api_key_env = "MY_SERVER_KEY"

    [ai.tasks.meteor_review]     # per AI task (issue #75): a cheaper model for checks
    model = "haiku"              # replaces the model of every spec in the chain
    [ai.tasks.edit]
    model = "opus"               # aliases haiku / sonnet / opus / fable for "claude" specs
    # chain = ["claude"]         # or a whole chain of its own

    [privacy]                    # user file only, or $LUMORA_FACES (lumora.ai.privacy)
    faces = "blur"               # send | blur | local-only

API keys are never stored here: providers read them from environment variables.
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

CONFIG_ENV = "LUMORA_CONFIG"
SECRET_KEYS = ("api_key", "key", "token", "secret", "password")

TEMPLATE = '''# Lumora AI configuration. API keys stay in environment variables, never here.
[ai]
# Providers to ask in order; the rule-based default is always the last resort.
# Specs: "claude", "claude:<model>", "openai:<model>", "openai-compat:<model>@<base url>"
chain = []
# false = never send a preview off this machine (only local providers are used)
allow_remote = true
# off: never ask a model (rules only, no network); auto: deterministic steps run on their
# rules and flag low confidence; review: a low-confidence step also says which prepare_*
# call to make; ai: every decision point may go to the AI
mode = "auto"

# Options per provider kind, for example:
# [ai.providers.claude]
# effort = "medium"
# timeout = 120
#
# [ai.providers.openai-compat]
# api_key_env = "MY_SERVER_KEY"
# timeout = 300

# Per AI task (see `lumora tool run list_ai_tasks`): a model for every spec of the chain,
# or a chain of its own. Classification and checks rarely need the strongest model:
# [ai.tasks.meteor_review]
# model = "haiku"
# [ai.tasks.edit]
# model = "opus"

# Faces in previews an AI gets: send, blur, or local-only (never to a model elsewhere).
# [privacy]
# faces = "blur"

# Written into every export; recipes are named sets of export options.
# [export]
# author = "..."
# copyright = "..."
# contact = "https://..."
# [[export.private_areas]]   # exports from here leave the position out
# name = "home"
# lat = 0.0
# lon = 0.0
# radius_km = 2.0
# [export.recipes.web]       # built in: web, wide, print
# max_side = 2048
'''


class ConfigError(ValueError):
    pass


AIMode = Literal["off", "auto", "review", "ai"]
MODE_ENV = "LUMORA_AI_MODE"


# Short names for the `model` of a task, applied to "claude" specs only.
CLAUDE_ALIASES = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5",
                  "opus": "claude-opus-5-5", "fable": "claude-fable-5-2"}


class TaskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    chain: list[str] | None = None


class AIConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chain: list[str] = []
    allow_remote: bool = True
    mode: AIMode = "auto"
    providers: dict[str, dict[str, Any]] = {}
    tasks: dict[str, TaskConfig] = {}

    def options_for(self, kind: str) -> dict[str, Any]:
        return dict(self.providers.get(kind, {}))

    def chain_for(self, task: str | None) -> list[str]:
        """The chain for an AI task: its own chain if it has one, else the main chain,
        with the task's model put into every spec."""
        tc = self.tasks.get(task) if task else None
        if tc is None and self.tasks and task:  # the file may use a task's former name
            from lumora.ai.task import list_tasks, old_task_names

            former = old_task_names(task) if task in list_tasks() else ()
            tc = next((self.tasks[n] for n in former if n in self.tasks), None)
        if tc is None:
            return list(self.chain)
        chain = list(tc.chain if tc.chain is not None else self.chain)
        if not tc.model:
            return chain
        from lumora.ai.providers import ProviderSpec

        out = []
        for text in chain:
            spec = ProviderSpec.parse(text)
            if tc.model in CLAUDE_ALIASES:  # a Claude tier: only Claude specs change
                if spec.kind != "claude":
                    out.append(text)
                    continue
                model = CLAUDE_ALIASES[tc.model]
            else:
                model = tc.model
            out.append(f"{spec.kind}:{model}" + (f"@{spec.base_url}" if spec.base_url else ""))
        return out


def user_config_path() -> Path:
    if os.environ.get(CONFIG_ENV):
        return Path(os.environ[CONFIG_ENV]).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "lumora" / "config.toml"


def project_config_path(folder: Path | str) -> Path:
    from lumora.core.state import state_dir

    return state_dir(folder) / "config.toml"


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    ai = data.get("ai", {})
    for kind, opts in ai.get("providers", {}).items():
        for k in opts:
            if k.lower() in SECRET_KEYS:
                raise ConfigError(f"{path}: [ai.providers.{kind}] {k}: keep secrets in "
                                  "environment variables (use api_key_env)")
    return ai


def _merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(folder: Path | str | None = None) -> AIConfig:
    """The effective configuration for photos in `folder` (user file + project file + env)."""
    data = _read(user_config_path())
    if folder is not None:
        data = _merge(data, _read(project_config_path(folder)))
    from lumora.ai.providers import ENV_VAR, parse_chain

    if os.environ.get(ENV_VAR):
        data["chain"] = parse_chain(os.environ[ENV_VAR])
    if os.environ.get(MODE_ENV):
        data["mode"] = os.environ[MODE_ENV].strip().lower()
    try:
        return AIConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(str(e)) from e


def sources(folder: Path | str | None = None) -> list[str]:
    from lumora.ai.providers import ENV_VAR

    out = [str(p) for p in [user_config_path()] + (
        [project_config_path(folder)] if folder is not None else []) if p.is_file()]
    if os.environ.get(ENV_VAR):
        out.append(f"${ENV_VAR}")
    return out


def ai_mode(folder: Path | str | None = None) -> str:
    """The AI mode for photos in `folder`: off, auto (default), review or ai."""
    return load_config(folder).mode
