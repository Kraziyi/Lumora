# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, etc.) working in this repo.

## Project
Lumora is a cross-platform (macOS, Windows, Linux), local-first Python toolkit + app for AI
landscape, astro and timelapse post-processing. Owner communicates in Chinese. All code, comments, docstrings and commit messages must be
in English. The README exists in English (README.md) and Chinese (README.zh-CN.md) with a
language switch link at the top; keep both in sync whenever either changes.

## Rules
- Images are linear float32 RGB `H x W x 3` everywhere (`lumora.core.image.Frame`), in the
  working space: Rec.2020 primaries, D65 (`lumora.core.color`). Use `luminance()` from there,
  never hard-coded Rec.709 weights. Convert to sRGB (with gamut mapping) only at export.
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
- Cross-platform first: every feature must work and give the same result on macOS, Windows
  and Linux using the CPU path. Use pathlib, no shell-specific code, no OS-only APIs in core.
- Accelerators are optional backends behind `lumora/accel` (PyTorch CUDA/MPS, ONNX Runtime
  with CUDA/CoreML/DirectML providers). Platform-specific backends (MLX, Core ML, TensorRT)
  come later and must match the CPU output within a tested tolerance.
- CI runs on macOS, Windows and Linux; keep all three green.

## Testing rules (see CONTRIBUTING.md)
- Deterministic algorithms are developed test-first: write failing property tests on
  synthetic inputs from `tests/synthetic.py`, then implement.
- Once behaviour is correct, add a golden-image regression test with
  `tests.golden.harness.assert_golden`. Regenerate with `pytest --update-golden -k <name>`
  only for intentional changes, inspect the output, and say so in the commit message.
- AI/aesthetic components are judged by metrics on a fixed evaluation set plus visual
  before/after review; their deterministic wrappers still follow the TDD rule.
- Unit tests never read real photos.

## Commands
```bash
uv pip install -e ".[dev]" && pytest -q && ruff check .
```

## Reprocessing a night (phase 0 workflow)
1. Put RAW files in `samples/raw/<date>/`.
2. `lumora doctor`, then `lumora cull samples/raw/<date> --write-xmp`.
3. Compare against the reference pipeline github.com/Wang-Zhiping/geminids-2025-processing
   and record timings and issues in `docs/phase0-notes.md`.
