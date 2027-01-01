# Architecture

Lumora is a photo post-processing toolkit designed for AI to use directly (owner decision,
2026-12-12). Every step that needs judgement (grading, Milky Way processing, meteors,
stacking, culling, merges, timelapse) is an AI task; deterministic tools measure and
execute, and rule-based defaults are only the fallback. A graphical app will live in a
separate repository and use Lumora as its engine. The AI side is described in
[ai-core.md](ai-core.md), every tool in [tools.md](tools.md).

## Layers

```
Brain          Claude in a chat, Claude Code or another agent, a future app + cloud model,
(not in repo)  built-in providers for batch runs, rule fallback
     │         via the CLI (lumora ai …, lumora tool …) or MCP (lumora mcp)
     ▼
Tool registry  lumora/agent: every capability is a Tool (JSON in, JSON out,
               category, optional Decision = AI task + rule fallback); served unchanged by
               the CLI, MCP (lumora/agent/mcp_server.py) and Python (run_tool)
     │
AI interface   lumora/ai: AITask contract (instructions, inputs, answer schema, check,
               rule fallback) + run_task; request folders (external.prepare/submit) any AI
               can answer; EditPlan -> apply_plan (whitelist, clamping, masks) -> EditParams;
               EditSession: per-image state tree with HEAD, locks, ratings, taste notes
     │
Judgement      ingest/ grouping, cull/ measurements, catalog + XMP, masks/ semantic masks + depth,
helpers        ai/checks.py metrics and thresholds
     │
Execution      single/ parametric renderer (EditParams, deterministic, tiled);
(hands)        multi/ HDR, focus stacking, astro stacking, panorama, star trails, meteors;
               timelapse/ keyframes, deflicker, holy grail, stabilisation, video
     │
Foundations    rawpy, OpenCV, astropy, photutils, ONNX Runtime models (masks, depth);
               external processes via engines/: Siril, darktable-cli, enfuse, focus-stack,
               ffmpeg, ASTAP / astrometry.net; accel/: CPU baseline, PyTorch CUDA/MPS/ROCm
```

## Who decides

| Scenario | Brain | Entry point |
| --- | --- | --- |
| Editing in a Claude conversation (priority) | Claude in the chat | CLI `lumora ai prepare` / `submit`: Claude reads the preview, writes the plan |
| Claude Code, Claude Desktop, other agents | the agent | MCP (`lumora mcp`); previews come back as images |
| Future app | the cloud model the app calls | the app prepares the same request and submits the same answer |
| Batch / offline | built-in provider or rules | `lumora ai auto`, `[ai] mode` in `config.toml`; rules when nothing is configured |

Whatever the source, a decision goes through the same task's `check` and `apply_plan`,
lands in the same session tree and records who made it.

## Rules

- The AI sees only a downscaled preview (≤1024 px, no metadata), statistics, parameters
  and an EXIF summary. Never originals, GPS, lens or LUT-file control.
- What no tool can do for one photo, an AI may do with its own script (`prepare_script`,
  `submit_script`): Lumora writes the repaired, ungraded photo at full size on this computer,
  and takes back the difference inside a mask as `EditParams.scripted`. It runs no foreign
  code and keeps the script's text as a record.
- A request is bound to the edit state it was prepared from. If the state changed before
  the answer arrives, the answer becomes a branch, current locks apply and HEAD stays put.
  A request can be answered once.
- Deterministic steps (align, stack, rotate, stitch, masks, deflicker) run automatically by
  rules with a confidence; the AI is asked for aesthetics, flagged anomalies and a
  start/end check (`[ai] mode`: off / auto / review / ai, see tools.md).
- Built-in providers (Claude, OpenAI-compatible) are optional, for unattended runs and as a
  reference for the app. This repo has no GUI and no built-in chat orchestration.

## Data conventions

- `Frame.data`: linear float32 RGB in the working space (Rec.2020 primaries, D65),
  `H x W x 3`, HDR values > 1 allowed. Long stacking sequences are held as float16
  (`lumora.core.frames.load_compact`) and converted strip by strip.
- `EditParams` (`core/params.py`): the only output of grading. Every default is an
  identity; models and rules only change field values. Interpolable with `lerp`.
- `EditPlan` (`ai/plan.py`, `lumora.edit_plan/1`) and the answer envelope
  (`ai/answer.py`, `lumora.answer/2`): what a model writes.
- `EditSession` (`ai/session/`): the only edit-state model. Stored in
  `<photo dir>/.lumora/sessions/<file name>/`, or under `$LUMORA_HOME` / `--state-dir`
  (`lumora.core.state`). Multi-image tool results become `merge` nodes in the output's
  session. Legacy `.lumora/edits/*.json` histories are migrated on first open.
- Multi-image outputs are linear float32 TIFFs (`core/io.write_output`) that read back
  bit-exact; JPEG/TIFF exports carry an sRGB ICC profile and EXIF.

## Code map

| Module | Contents |
| --- | --- |
| `ai/task.py` | `AITask`, `run_task`, task registry |
| `ai/external.py`, `ai/request.py` | request folders: `prepare`, `load`, `submit`, `describe`; spec ids |
| `ai/session/` | `EditSession`: storage and concurrency lock (`session.py`); nodes, HEAD, tweaks and locks, strength, ratings (`history.py`); the photo, its masks and faces (`photo.py`); previews, compare, close-ups, export (`views.py`); AI turns, stages and variants, guards, measurements (`turn.py`); what a new state works out and warns about (`repair_checks.py`) |
| `ai/answer.py`, `ai/plan.py` | `edit` task, answer envelope, `EditPlan`, `apply_plan` |
| `ai/edit.py` | thin wrappers: `prepare_edit`, `submit_edit`, `edit_with_providers`, `undo_edit`, `render_current` |
| `ai/<task>.py` | one module per AI task (astro, hdr, focus, panorama, milky_way, meteor, timelapse, framing, …) |
| `ai/providers/` | optional built-in providers: Claude, OpenAI-compatible, rule, scripted |
| `ai/config.py`, `ai/checks.py` | model chain and AI mode; metrics and check thresholds |
| `agent/registry.py`, `agent/tools_*.py`, `agent/mcp_server.py` | tool registry, the tools by kind of work (`agent/tools.py` imports them all) and the MCP server |
| `filmdata/` | the film library: versions of films from people's own scans, their check, choosing, and the way to grain numbers ([film-data.md](film-data.md)) |
| `cli.py` | `lumora ai …`, `lumora tool …`, `lumora mcp`, `doctor`, `cull`, `edit`, … |

## Cross-platform

- One codebase, identical behaviour on macOS, Windows and Linux; the CPU path is the
  reference for correctness.
- Accelerators are optional backends (`lumora/accel`). Accelerated steps use the GPU by
  default when there is one (`device`, then `LUMORA_DEVICE`, then auto) and must match the
  CPU output within tested tolerances. Tests pin `LUMORA_DEVICE=cpu`.
- Local models connect through OpenAI-compatible endpoints (Ollama, LM Studio, vLLM);
  cloud models through their SDKs.
