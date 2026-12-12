# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, etc.) working in this repo.

## Project
Lumora is a Mac-local (Apple Silicon) Python toolkit + app for AI landscape, astro and
timelapse post-processing. Owner communicates in Chinese. All code, comments, docstrings and commit messages must be
in English. The README exists in English (README.md) and Chinese (README.zh-CN.md) with a
language switch link at the top; keep both in sync whenever either changes.

## Rules
- Images are linear float32 RGB `H x W x 3` everywhere (`lumora.core.image.Frame`). Convert to
  sRGB only at export.
- Tonal/color changes go through `EditParams` + `lumora.single.render.render`. Never bake
  AI color decisions into pixels.
- New capabilities must be registered as tools in `lumora/agent/tools.py` so the agent and
  MCP clients can use them.
- External GPL tools (Siril, darktable, enfuse, Hugin) are called as subprocesses through
  `lumora/engines`. Do not vendor or import their source.
- Before adding a model or library, check its licence and update `docs/licenses.md`.
  Non-commercial models (GraXpert AI, pyiqa, Depth Anything V2 Base/Large, InsightFace
  weights) may be used for experiments only, behind an optional import.
- Never commit photos, RAW files, model weights, or videos (see `.gitignore`). Put local
  samples in `samples/raw/` (ignored).
- Heavy deps are optional extras; `pip install -e .[dev]` + `pytest` must work without them.
- Prefer PyTorch MPS for existing models, MLX for custom array math; keep a CPU fallback.

## Commands
```bash
uv pip install -e ".[dev]" && pytest -q && ruff check .
```

## Reprocessing a night (phase 0 workflow)
1. Put RAW files in `samples/raw/<date>/`.
2. `lumora doctor`, then `lumora cull samples/raw/<date> --write-xmp`.
3. Compare against the reference pipeline github.com/Wang-Zhiping/geminids-2025-processing
   and record timings and issues in `docs/phase0-notes.md`.
