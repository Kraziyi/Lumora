# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, etc.) working in this repo.

## Project
Lumora is a cross-platform (macOS, Windows, Linux) Python toolkit for landscape, astro and
timelapse post-processing, designed for AI to use directly (owner decision, 2026-12-12): an
AI (Claude in a chat, Claude Code, a built-in provider, a future app calling a cloud model)
reads the photo, decides, and drives the tools; Lumora prepares what the AI sees, validates
its answers, keeps the edit history and executes deterministically. Rule-based defaults are
the fallback when no AI is available. This repo is tools only: no GUI app (that will be a
separate repo using this one as its engine). Design: docs/architecture.md, docs/ai-core.md; tool reference: docs/tools.md. Owner communicates in Chinese. All code, comments, docstrings and commit messages must be
in English. The README exists in English (README.md) and Chinese (README.zh-CN.md) with a
language switch link at the top; keep both in sync whenever either changes.

## Rules
- New AI tasks must support external answering (`dump`/`load`) so `lumora.ai.external`
  prepare/submit works for them, and expose CLI/MCP entry points.
- Every judgement in any module (grading, meteor review, frame selection, culling, merge and
  timelapse decisions) goes through an `lumora.ai.task.AITask` with a rule-based `fallback`,
  run with `run_task`. Deterministic code measures and executes; models decide.
- Editing decisions come from a grading model through `lumora.ai` (EditPlan -> apply_plan ->
  EditParams). Do not add fixed "look" defaults to the renderer; put heuristics in
  `RuleBasedProvider` (the fallback) or in a provider. Every default in `EditParams` stays an
  identity.
- Grading code must stay model-agnostic: no provider-specific logic outside
  `lumora/ai/providers/<provider>.py`. New models implement `GradingProvider` (or
  `VisionLanguageProvider.complete`) and register in the provider registry.
- Model output is untrusted: it only reaches `EditParams` through `apply_plan` (whitelist,
  clamping, mask resolution). A plan never names files, a lens or a LUT file.
  Straighten/crop is proposed only through the `framing` task (owner decision 2026-12-12):
  geometry fields the user set by hand (`set_geometry`) are locked and never overwritten.
- Only a downscaled preview, statistics, parameters and an EXIF summary may leave the machine,
  and only to providers the user configured. Never send originals or GPS.
- Unit tests never call real model APIs; use `ScriptedProvider` / `ScriptedVLM` or fake clients.
- Images are linear float32 RGB `H x W x 3` everywhere (`lumora.core.image.Frame`), in the
  working space: Rec.2020 primaries, D65 (`lumora.core.color`). Use `luminance()` from there,
  never hard-coded Rec.709 weights. Convert to sRGB (with gamut mapping) only at export.
  Exception (owner decision 2026-12-15): long stacking sequences are held as float16 arrays
  (`lumora.core.frames.load_compact`) and converted to float32 strip by strip to compute.
- Tonal/color changes go through `EditParams` + `lumora.single.render.render`. Never bake
  AI color decisions into pixels.
- One exception (owner decision 2026-12-31): an AI may change pixels with a script of its own,
  as a step *before* the grade (`prepare_script` / `submit_script`, `lumora.ai.scripted`).
  Lumora hands the full-size picture to a script on the same computer, adopts only what
  changed inside a mask, checks and stores it, and never runs the script. It is for repairs,
  not for colour. No other position in the pipeline without a new owner decision.
- New capabilities must be registered as tools in a `lumora/agent/tools_*.py` module so the agent and
  MCP clients can use them. Give each a `category` and, where it involves a judgement, a
  `Decision` naming the AI task and its rule fallback. Say each fact once, beside the code:
  the description for the AI that calls it, the function's docstring for more, a description
  for every argument; then `python -m lumora.agent.tool_table` rewrites the table in
  `docs/tools.md`. Tools take
  and return JSON only; multi-image results are written with `lumora.core.io.write_output`.
- Layers: `core`, `accel`, `masks`, `single`, `multi`, `timelapse`, `cull`, `engines` and
  `playbooks` measure and execute; they never import `lumora.ai`, `lumora.agent` or the CLI
  (`tests/test_layers_of_code.py`).
- A portrait retouch step is one file in `lumora/single/retouch/`. It states the masks it needs,
  its halo and its whole-photo measurement; the renderer runs the lists in that package and
  names no step (`tests/test_retouch_steps.py`).
- Names follow `docs/naming.md`: one idea, one name. A published name is never dropped; a
  renamed tool, argument, parameter or task keeps its former name as an alias.
- Looks and other data that can grow lie in `lumora/library/<kind>/`, one TOML file per entry
  with the header of `lumora.core.library.Entry`, never in Python tables. A person's own
  entries lie beside their config file and need no code.
- External GPL tools (Siril, darktable, enfuse, Hugin) are called as subprocesses through
  `lumora/engines`. Do not vendor or import their source.
- Before adding a model or library, check its licence and update `docs/licenses.md`.
  Non-commercial models (GraXpert AI, pyiqa, Depth Anything V2 Base/Large, InsightFace
  weights) may be used for experiments only, behind an optional import.
- Never commit photos, RAW files, model weights, or videos (see `.gitignore`). Put local
  samples in `samples/raw/` (ignored).
- Heavy deps are optional extras; `pip install -e .[dev]` + `pytest` must work without them.
- Cross-platform first: every feature must work and give the same result on macOS, Windows
  and Linux using the CPU path. Use pathlib, no shell-specific code, no OS-only APIs in core.
- Accelerators are optional backends behind `lumora/accel` (PyTorch CUDA/MPS, ONNX Runtime
  with CUDA/CoreML/DirectML providers). Platform-specific backends (MLX, Core ML, TensorRT)
  come later and must match the CPU output within a tested tolerance.
  Owner decision 2026-12-15: accelerated steps use the GPU by default when there is one
  (`lumora.accel.device.compute_device`: explicit `device`, then `LUMORA_DEVICE`, then
  "auto"); `cpu` is the exact NumPy path. Tests pin `LUMORA_DEVICE=cpu` (tests/conftest.py).
- CI runs on macOS, Windows and Linux; keep all three green.

## Git workflow (owner decision, 2026-12-13)
- `main` is protected: no direct pushes, force pushes or deletion. Every change lands
  through a PR, and the required checks (`test` on macOS, Windows and Linux,
  `install-smoke` on macOS and Linux) must pass before it merges.
- One branch per PR, cut from the latest `main` and targeting `main`. Before merging, merge
  or rebase the current `main` in and resolve conflicts on the branch, not on `main`.
- Link the issue in the PR description with `Closes #N` (one line per issue) so merging
  closes it. If a PR finishes only part of an issue, write `Part of #N` and comment on the
  issue with what is left.
- When work is done without a closing keyword, close the issue yourself with a comment
  linking the PR. Keep open issues current: anything still open should still need work.
- Branches are deleted automatically on merge. Delete any branch whose PR was closed
  without merging. The only long-lived branch is `main`.
- Before starting, check open PRs and issues (`gh api repos/Kraziyi/Lumora/pulls`,
  `.../issues?state=open`) so you do not duplicate or collide with work in progress.

## Testing rules (see CONTRIBUTING.md)
- Think design and tests first (owner decision, 2026-12-12). Before code, write down the
  contract of what changes for users (CLI, MCP tools, output files, session states), then
  the failing test, then the implementation.
- Every user-facing entry point has an end-to-end journey in `tests/e2e/` (installed
  `lumora` command or MCP client as a subprocess, synthetic input, checks on disk). New
  commands and tools extend a journey; bugs start as a failing test (`xfail(strict=True)`
  until fixed). Keep journeys light.
- Never delete, skip or loosen a test to get CI green. No `pragma: no cover` on entry points.
- Dependencies keep an upper bound below the next major and are locked in `uv.lock`
  (`uv lock` after any change). CI installs every extra except `ml` and fails on skips.
- Deterministic algorithms are developed test-first: write failing property tests on
  synthetic inputs from `tests/synthetic.py`, then implement.
- Once behaviour is correct, add a golden-image regression test with
  `tests.golden.harness.assert_golden`. Regenerate with `pytest --update-golden -k <name>`
  only for intentional changes, inspect the output, and say so in the commit message.
- AI/aesthetic components are judged by metrics on a fixed evaluation set plus visual
  before/after review; their deterministic wrappers still follow the TDD rule.
- Unit tests never read real photos.
- Every AI task needs an example request in `tests/test_task_conformance.py` (the test
  fails otherwise); it checks any-VLM answering with repair, external round trip, valid
  fallback and that only small metadata-free JPEG previews leave the machine.

## Commands
```bash
uv sync --frozen --extra dev --extra raw --extra agent && uv run pytest -q && uv run ruff check .
```

## Reprocessing a night (phase 0 workflow)
1. Put RAW files in `samples/raw/<date>/`.
2. `lumora doctor`, then `lumora cull samples/raw/<date> --write-xmp`.
3. Compare against the reference pipeline github.com/Wang-Zhiping/geminids-2025-processing
   and open an issue for what goes wrong, with timings.
