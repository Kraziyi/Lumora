# Lumora

**English** | [简体中文](README.zh-CN.md)

An AI-backed photography post-processing tool for a new era: landscape, Milky Way, meteor showers, star stacking and timelapse, on macOS, Windows and Linux. **Wherever a judgement is needed, a model makes it:** it understands the scene and decides how to grade it, tells meteors from planes and satellites, picks frames to stack, grades timelapse keyframes, and follows your plain-language prompts for stylised edits. Lumora validates every decision and executes it with deterministic, reproducible tools; rule-based defaults take over when no model is available.

**AI-native, two ways.** Lumora orchestrates with its own built-in AI (your API key or a local model), and every capability is also open to external AI agents (Claude Code, Claude Desktop, your own agent) over MCP and the CLI. Both share the same tools, the same AI task contracts, the same validation and the same edit history. See [docs/orchestration.md](docs/orchestration.md).

> Status: early development. The model-driven grading core (`lumora/ai`), the parametric editor and basic masks work; grouping, culling, multi-image merges and timelapse have baseline implementations. Design of the core: [docs/ai-core.md](docs/ai-core.md) (Chinese).

## How it works

```
photo ──► preview + statistics + current edit + your prompt
              │
              ▼
        grading model (any: Claude, GPT, Gemini, local Qwen-VL via Ollama, your own model)
              │   "Milky Way over a lake, warm light pollution at the horizon,
              │    foreground 3 stops under -> cooler WB, lift ground, keep stars white"
              ▼
        edit plan (JSON): scene analysis + parameter changes + local masks + rationale
              │
              ▼
        validation: whitelist, clamp to safe ranges, resolve masks, repair or fall back
              │
              ▼
        deterministic renderer (EditParams): reproducible, undoable, interpolatable
```

- **Two modes.** `auto`: the model analyses the scene and proposes a base grade. `prompt`: "cooler, like a Nordic winter", "darken the sky, keep the snow white", "make it look like slide film", applied on top of the current edit, turn after turn. An optional self-check round lets the model look at its own result and correct it.
- **Any model.** Providers are pluggable (`lumora/ai/providers`). Built in: Claude (Anthropic SDK) and any OpenAI-compatible endpoint (OpenAI, Gemini's compatible endpoint, Ollama, LM Studio, vLLM). Your own trained model implements the same interface. Third-party providers register through an entry point.
- **Always works.** With no model configured, or when every model fails (no key, offline, invalid answer), Lumora falls back to its rule-based default grade.
- **AI changes parameters, not pixels.** Every decision lands in `EditParams`, so it can be inspected, tweaked by hand, undone, exported as a LUT, and interpolated across timelapse keyframes.
- **Private by default.** Only a downscaled preview (≤1024 px, no metadata) and numbers are sent, and only to models you configure. Local models keep everything on your machine.

```bash
export ANTHROPIC_API_KEY=...            # or: ant auth login
lumora grade photo.ARW --provider claude --out photo.jpg
lumora grade photo.ARW --provider claude --prompt "cooler, Nordic winter" --prompt "a bit more contrast"
lumora grade photo.ARW --provider "openai-compat:qwen2.5vl@http://localhost:11434/v1" --local-only
LUMORA_GRADER="claude,openai:gpt-5" lumora grade photo.ARW   # fallback chain, then rules
```

```python
from lumora.ai import Grader, GradingSession
session = GradingSession(frame.data, Grader("claude"), meta=frame.exif)
session.auto()                      # scene analysis + base grade
session.ask("darker, moodier sky")  # stylise on top
session.params                      # EditParams for the renderer
```

### One AI interface for every module

Grading is one of many AI tasks. Every module asks for decisions through the same interface (`lumora.ai.task`: `AITask` + `run_task`), with the same providers, validation, privacy rules and rule-based fallback:

| Task | The model decides | Status |
| --- | --- | --- |
| `grading` | scene, issues, global + local adjustments, prompt-driven style | done |
| `meteor_review` | meteor vs plane vs satellite vs noise, shower membership | done |
| `stack_plan`, `milky_way_plan`, `meteor_composite_plan` | frames to reject, sky/ground strategy, light-pollution and star-reduction strength, which meteors to composite | planned |
| `cull_judgement`, `grouping_review`, `merge_plan` | aesthetics and best-of-burst, ambiguous groups, HDR/focus/panorama settings | planned |
| `timelapse_plan`, `qa_review` | keyframes and per-segment intent, final quality check | planned |

## Modules

| Module | Scope | Code |
| --- | --- | --- |
| **AI core** | Generic AI tasks with rule fallbacks; grading (scene analysis, edit plans, prompt-driven stylisation, self-check); meteor review; provider registry | `lumora/ai` |
| Agent | Every capability is a tool, served over MCP to the built-in assistant and external agents | `lumora/agent` |
| Single image | Parametric editor (white balance, tone, curves, HSL, colour grading, clarity/texture/dehaze, sharpening, noise reduction, lens corrections, crop/straighten, vignette, grain, film looks, LUTs), rule-based defaults | `lumora/single` |
| Masks | Linear/radial gradients, luminance and colour ranges, brush, add/subtract/intersect; AI sky, ground, subject, people, depth (planned) | `lumora/masks` |
| Import & grouping | Auto-detect brackets, focus stacks, astro stacks, panoramas, timelapses, singles | `lumora/ingest` |
| Culling | Technical scores, star quality, AI aesthetic judgement (planned), XMP ratings | `lumora/cull` |
| Multi-image | Bracketed HDR, focus stacking, separate sky + foreground astro stacking, panoramas, star trails | `lumora/multi` |
| Timelapse | Stabilisation, deflicker, holy-grail ramps, AI keyframe grading, video export | `lumora/timelapse` |
| External engines | Siril, darktable, enfuse, focus-stack, ffmpeg (separate processes) | `lumora/engines` |

## Platforms

One codebase with identical behaviour on macOS, Windows and Linux. The default path is pure Python + NumPy/OpenCV on CPU, and AI models run through PyTorch / ONNX Runtime on whatever accelerator is present (CUDA, Apple MPS, DirectML, or CPU). Platform-specific acceleration (MLX / Core ML on Apple Silicon, TensorRT on NVIDIA, etc.) comes later as optional backends that must produce the same results as the CPU path.

## Quick start

```bash
# install uv and ffmpeg for your OS (macOS: brew, Windows: winget/scoop, Linux: apt/dnf)
git clone https://github.com/Kraziyi/lumora && cd lumora
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,raw,claude,openai]"   # add astro,ml,psd,agent as needed
pytest                                   # unit tests on synthetic data, no photos needed
lumora doctor                            # check accelerators and external tools
lumora cull ~/Pictures/some-night --write-xmp
lumora hdr a.ARW b.ARW c.ARW --out hdr.tif
```

## Contributing

Deterministic algorithms are built test-first with golden-image regression tests; AI parts are judged by metrics plus visual review. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Editing

Every edit is a JSON `EditParams` document (`lumora params-schema` prints the full schema).
Default values are identities, so a preset only lists what it changes:

```json
{
  "white_balance": {"temperature_k": 4300},
  "tone": {"exposure_ev": 0.4, "highlights": -0.6, "shadows": 0.4},
  "curve": {"master": [[0.25, 0.2], [0.75, 0.8]]},
  "presence": {"clarity": 0.3, "dehaze": 0.2},
  "hsl": {"blue": {"saturation": -0.2, "luminance": -0.3}},
  "detail": {"sharpen_amount": 0.5, "noise_luminance": 0.3, "noise_color": 0.4},
  "local": [{"mask": {"components": [{"shape": {"type": "linear", "y0": 0, "y1": 0.5}}]},
             "tone": {"exposure_ev": -0.7}}]
}
```

```bash
lumora edit photo.ARW look.json --out photo.tif        # 16-bit TIFF (or .jpg preview)
lumora edit photo.ARW look.json --out photo.jpg --auto # per-image exposure/highlights/shadows
lumora bake-lut look.json --out look.cube              # colour part as a 3D LUT for other apps
```

Render order: lens corrections, white balance, exposure, RAW base look, noise reduction,
dehaze/clarity/texture, tone, curves, colour, HSL, colour grading, local adjustments,
film/LUT, sharpening, crop/straighten, vignette and grain. Pure NumPy + OpenCV, so results
match on every OS.

Colour: RAW files are decoded without clipping into a linear Rec.2020 working space (default
crop applied, as-shot white balance recorded), and get a camera-profile-like base curve
(`base.profile`, `auto` by default) that keeps middle grey where it is and only rolls off
highlights. Brightness is never pushed by a blanket default: `--auto` / the `auto_tone`
tool chooses exposure, highlights and shadows for each image from its histogram. Export converts to sRGB with gamut mapping, so very
saturated skies keep their hue.

## Layout

```
src/lumora/
  core/       Frame, EditParams, project & edit history, RAW/EXIF/TIFF/PSD I/O
  ingest/     shoot grouping
  cull/       scoring and XMP
  multi/      alignment, HDR, focus stacking, astro stacking, panorama, star trails
  ai/         model-driven grading: edit plans, providers (Claude, OpenAI-compatible, rule), sessions
  single/     renderer, rule-based auto grade, gradient removal, denoise, film
  masks/      mask interfaces and models
  timelapse/  deflicker, holy grail, keyframes, ffmpeg export
  agent/      tool registry, prompting, MCP server
  engines/    external CLI wrappers
  accel/      accelerator selection (CPU / CUDA / MPS / DirectML)
docs/         research, architecture, roadmap, licence inventory
tests/        synthetic inputs, property tests, golden-image regression (tests/golden)
```

## Licence

No licence has been chosen yet (open vs. closed source depends on the commercial decision, see the roadmap). Third-party licences and **non-commercial models to avoid in shipped builds** are listed in [docs/licenses.md](docs/licenses.md).
