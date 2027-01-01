# Lumora

**English** | [简体中文](README.zh-CN.md)

**A photo post-processing toolkit designed for AI to use directly.** An AI (Claude in a chat, Claude Code, a local model, or a future app calling a cloud model) reads what is in a photo, decides how to edit it, and drives Lumora's tools to do it. Lumora supplies what the AI needs to see, a precise vocabulary for its decisions, validation, an edit history, and deterministic, reproducible tools for landscape, Milky Way, meteor-shower, star-stacking and timelapse work on macOS, Windows and Linux.

> Status: early development. The AI task interface, multi-turn edit sessions, the parametric editor (with semantic masks, healing and local detail), HDR / focus / panorama / astro / star-trail / meteor tools, timelapse and the culling workflow work. Docs: [architecture](docs/architecture.md), [AI core](docs/ai-core.md), [tools](docs/tools.md), [licences](docs/licenses.md). Plans live in GitHub issues: landscape #123, birds #122, GPU coverage #144.

## How an AI edits a photo with Lumora

```
1. prepare   lumora ai prepare photo.ARW --prompt "cooler, Nordic winter"
             -> request folder: preview image, statistics, current parameters,
                task instructions, JSON schema of the answer
2. decide    the AI looks at the preview: "snowy ridge at blue hour, slight green cast,
             sky clipped" -> answers (JSON): an edit plan (scene, parameter changes,
             local masks, rationale), optionally in stages, or 2-4 variants, or one
             clarifying question, plus a message and suggested next prompts
3. submit    lumora ai submit <request> answer.json --out photo.jpg
             -> validated (whitelist, safe ranges, masks, locked fields); every stage or
                variant becomes a state in the photo's edit tree with a preview
4. iterate   the person looks at any state and steps in: a new prompt on the current
             state or an earlier one (a branch), pick a variant, change a slider by hand
             (locked for the AI from then on), undo/redo, compare, rate
```

- **The AI is the brain, Lumora is the hands.** Every judgement is an *AI task* with instructions, an answer schema and a rule-based fallback: grading, culling, meteor-vs-plane review, frame selection, Milky Way processing plans, merges and timelapse keyframes.
- **Any AI can be the brain.** The same request folder and schema work for Claude in a conversation, Claude Code or any agent over MCP (`lumora mcp`) or the CLI, and for headless batch runs through built-in providers (`lumora ai auto`: Claude API, OpenAI-compatible endpoints such as GPT, Gemini, Ollama, LM Studio). With no AI at all, rule-based defaults take over.
- **People stay in the loop.** Each edit is a tree of states (`lumora ai log`). Intermediate states are visible, any state can be continued from, manual changes and locks are respected by the AI, and nothing is ever deleted. See [docs/ai-core.md](docs/ai-core.md).
- **AI changes parameters, not pixels.** Decisions land in `EditParams`, so they can be inspected, adjusted by hand, undone, exported as a LUT and interpolated across timelapse keyframes.
- **Private by default.** The AI only sees a downscaled preview (≤1024 px, no metadata), numbers and parameters, never the original file or GPS. `[privacy] faces = "blur"` or `"local-only"` in the config file also keeps faces from it.
- **Tools only.** A graphical app (drag photos in, it asks a cloud model) will live in a separate repository and use this toolkit as its engine.

```bash
lumora ai tasks                      # decisions Lumora can ask an AI to make
lumora ai spec edit                  # instructions + answer schema
lumora ai prepare photo.ARW          # base grade request (or --prompt "..." to change the edit)
lumora ai submit <request> answer.json --by claude --out photo.jpg
lumora ai log photo.ARW              # the edit tree: every state, who made it, HEAD
lumora ai checkout photo.ARW n2      # continue from an earlier state (also: undo, redo)
lumora ai prepare photo.ARW --finish crafted   # heavy finish that rebuilds the light; default: natural
lumora ai prepare photo.ARW --prompt "three directions" --kind variants; lumora ai select photo.ARW n7
lumora ai tweak photo.ARW tone.exposure_ev+=0.3   # by hand; locked for later AI turns
lumora ai compare photo.ARW n5       # before | after image (also: preview, strength, rate, lock)
lumora ai auto photo.ARW --provider claude   # headless with a built-in provider, rules as fallback
lumora ai sync a.ARW b.ARW c.ARW --only tone,color   # sync settings (framing, lens, masks stay per photo)
lumora tool run edit_batch '{"files": ["a.ARW", "b.ARW"]}'  # many photos: the AI plans one per scene, the rest follow
lumora ai looks a.ARW b.ARW --look violet_gold --strength 0.4 --strength 0.7   # colour looks on one labelled sheet, photos fitted to each other
lumora ai export *.ARW --out-dir out --format jpg --max-side 3000   # export many; also: ai auto *.ARW --out-dir out
lumora ai export *.ARW --out-dir out --recipe web --recipe print   # several versions: 2048 px sharpened JPEG + 16-bit Adobe RGB TIFF
lumora ai layers photo.ARW photo.psd --region sky   # layered 16-bit PSD for Photoshop
lumora ai config --init              # choose built-in models once (chain, options, allow_remote)
lumora --state-dir ~/lumora-state ai prepare photo.ARW   # keep sessions/notes off the photo folder (or LUMORA_HOME)
lumora ai taste photos/ --add "skies never purple"   # taste notes every AI turn in the folder sees
lumora ai taste raw/ --learn-from finished/          # learn how your finished photos differ from the camera's
lumora ai taste raw/ --scene "IMG_1=snow peak, blue hour"   # name kinds of scene: each is learned apart
lumora tool list                     # every tool, by category, with its AI decision point
lumora tool run render_image @args.json   # call any tool with JSON arguments
lumora mcp                           # the same tools for Claude Desktop / Claude Code
```

### Use it from Claude Code or Claude Desktop

```bash
uv sync --extra agent --extra raw            # in the cloned repo (add masks, lens, heif, ml as needed)
claude mcp add lumora -- /full/path/to/.venv/bin/lumora mcp
```

For Claude Desktop add `{"mcpServers": {"lumora": {"command": "/full/path/to/lumora",
"args": ["mcp"]}}}` to its config. Then ask in plain words ("grade IMG_1234.ARW, cooler,
keep the sky clean"); the agent calls `prepare_edit`, looks at the preview, and answers with
`submit_edit`. To keep token use low the server sends each task's instructions once per
conversation (`get_task_spec`) and each image once (`images: auto`); see
[docs/ai-core.md](docs/ai-core.md#5-token-budget-70).

### AI tasks

| Task | The AI decides | Status |
| --- | --- | --- |
| `grading` | scene, issues, global + local adjustments, prompt-driven style | done |
| `meteor_review` | meteor vs plane vs satellite vs noise, shower membership (radiant offset measured from an optional plate solve with ASTAP or astrometry.net, or from where the streak lines meet) | done |
| `hdr`, `focus` | merge mode, reference, deghosting, frames to drop, alignment | done |
| `sky_join` | where a stacked sky sits behind a foreground shot on its own, how bright it is, skyline, crop | done |
| `night_sets` | what every file of an evening is for: sky, land by focus position, darks, flats | done |
| `astro_stack`, `star_trails`, `meteor_composite` | frames to reject, sky/ground split and horizon, rigid or wide-angle sky registration, gap filling and fade, which meteors to composite | done |
| `framing` | straighten angle (from the measured horizon / verticals), perspective and crop box and aspect; fields you set by hand stay locked | done |
| `blemishes` | which spots on a face to heal: each is shown enlarged before any is healed; moles stay unless picked | done |
| `film_grain` | which areas of a film scan are smooth enough to measure its grain | done |
| `review` | final check before export: is the result better than the camera's picture, rims, bands, grain, grey or dull colour, and the corrections that repair it | done |
| `caption` | title, caption and keywords, written into exports only after you agree | done |
| `emission_nebulae` | optional H-alpha nebula strength (0 = off); boosts only the photo's own red signal, a survey only says where | done |
| `milky_way` | sky-only light-pollution removal (horizon dome and gradient; the foreground is never touched), star reduction (all stars, or only the faint ones), prompt for the grading step | done |
| `background` | background removal on stacks, panoramas and composites: a smooth surface that follows a dome into a corner, vignetting divided out, the Milky Way core kept out of the samples; sky only | done |
| `timelapse` | keyframes and per-segment intent, day-to-night ramp, deflicker, stabilisation | done |
| `panorama` | projection, frames to drop, wave correction, blend, exposure compensation, crop | done |
| `grouping_review`, `cull_group`, `cull_picks` | what an ambiguous group is, which frames of a burst to keep and why, the best N of a shoot; your own choices stay locked | done |

## Modules

| Module | Scope | Code |
| --- | --- | --- |
| **AI interface** | AI tasks with rule fallbacks, prepare/submit for external AIs, edit plans and validation, per-image edit history, optional built-in providers | `lumora/ai` |
| Agent / MCP | Every capability is a tool, served over MCP and the CLI | `lumora/agent` |
| Single image | Parametric editor (white balance, tone, curves, HSL, colour grading, clarity/texture/dehaze, sharpening, noise reduction, local detail inside masks, bird eye/body masks with feather protection and motion deblur, healing and sensor-dust removal, cleaning tracks off sand and snow, star layer controls, automatic lens profiles (`lens` extra), purple/green fringe removal, straighten, upright perspective, crop, vignette, grain, film looks (slide film, negative, black and white), film grain measured on real negatives, LUTs); photo sets joined into strips of 35 mm film with the edge print of 28 films (`lumora filmstrip`) | `lumora/single` |
| Masks | Linear/radial gradients, luminance and colour ranges, brush, add/subtract/intersect; mask files guide night focus stacks (what to align on, where to match exposure, what to take whole from one frame); the AI points at anything in the photo (a lake, a ridge, one building) and gets a clean mask of it; sky and main subject found automatically; depth from an ONNX model with the `masks` extra; rule-based sky/foreground/depth before any model is downloaded | `lumora/masks` |
| Import & grouping | Auto-detect brackets, focus stacks, astro stacks, panoramas, timelapses, singles | `lumora/ingest` |
| Culling | Sharpness where it matters (faces, a bird's eye and body), exposure, open eyes, stars and clouds; AI or rules choose per group; undo, locked choices, shortlist, XMP ratings, ready-to-run merge and edit jobs | `lumora/cull` |
| Multi-image | Bracketed HDR, focus stacking, separate sky + foreground astro stacking, wide-angle and multi-camera sky alignment, panoramas, star trails (also through arches), frame blending (sky and land from different frames, long exposure from a series, the light of one frame with the detail of a whole burst), a tracked sky joined to its own foreground, dark and flat frames; `run_pipeline` runs all technical steps of a job in one call, up to a whole evening of mixed RAW files (`night_landscape`) | `lumora/multi` |
| Timelapse | Stabilisation, deflicker that ignores passing lights, holy-grail ramps checked against the pixels, smooth automatic white balance, limits against burnt highlights, before/after brightness check, AI keyframe grading, video export | `lumora/timelapse` |
| Longer star trails | Real trails of a few degrees drawn on to a chosen angle (for example 110) from the same stars, as a second picture labelled as extended in its name, its result and its metadata; refused when the stars do not allow it | `lumora/multi/trail_extend.py` |
| External engines | Siril, darktable, enfuse, focus-stack, ffmpeg (separate processes) | `lumora/engines` |

## Platforms

With a CUDA build of PyTorch, tiled rendering, batch exports and timelapse brightness measurement use CUDA automatically. Batch export and timelapse reuse one device context. Auto keeps stabilisation translations on OpenCV because transferring the frame took longer than the warp. Override with `lumora ai export --device cpu` or the `device` option in `edit_export_many` and `render_timelapse`. Explicit `cuda` also moves the warp to CUDA. Compare processing throughput with `python -m benchmarks.speed --timelapse --stack-frames 6 --device auto` and repeat with `--device cpu` (synthetic frames, excluding disk I/O and video encoding).

One codebase with identical behaviour on macOS, Windows and Linux. The default path is pure Python + NumPy/OpenCV on CPU, and AI models run through PyTorch / ONNX Runtime on whatever accelerator is present (CUDA, Apple MPS, DirectML, or CPU). Platform-specific acceleration (MLX / Core ML on Apple Silicon, TensorRT on NVIDIA, etc.) comes later as optional backends that must produce the same results as the CPU path.

GPU acceleration: with the `ml` extra (PyTorch built for your GPU: CUDA on NVIDIA, ROCm on AMD, MPS on Apple Silicon), accelerated steps (astro stacking today; other tools are tracked in #144) run on the GPU by default; results match the CPU path within tested tolerances. Set `LUMORA_DEVICE=cpu` for the exact CPU path, or `cuda` / `mps` to require a GPU; `lumora doctor` shows the default, and `"torch": null` when PyTorch is not installed (then a GPU is not looked for). On a 24 MP, 16-frame sky/ground stack an RTX 3080 Ti is about 3.6x faster than a 12-core CPU, sigma clipping alone about 12x. Meteor detection now uses CUDA for frame medians when available (24 MP x 16 frames: 14.1 s vs 17.0 s on CPU), otherwise CPU.

For ONNX masks install one runtime in a clean environment. Use `pip install -e ".[masks]"` for CPU or macOS CoreML, `.[masks-cuda]` for NVIDIA on Windows/Linux with CUDA and cuDNN, or `.[masks-dml]` for Windows DirectML. Do not combine the GPU extras with `masks`, `ml` or `all` because the runtime packages share a Python module. `lumora doctor` lists compiled providers. If a GPU provider fails to load, inference falls back to CPU with a warning. With the depth weights cached, run `python -m benchmarks.speed --ops onnx_depth --device auto` to see the active provider and timing.

## Quick start

```bash
# install uv and ffmpeg for your OS (macOS: brew, Windows: winget/scoop, Linux: apt/dnf)
git clone https://github.com/Kraziyi/lumora && cd lumora
uv sync --frozen --extra dev --extra raw --extra agent   # add astro, lens, ml, psd, heif (HEIC), claude, openai as needed
uv run pytest                            # unit tests + end-to-end journeys on synthetic data, no photos needed
source .venv/bin/activate                # or prefix commands with `uv run`
lumora doctor                            # check accelerators and external tools
lumora cull ~/Pictures/some-night --write-xmp   # merges into existing LR sidecars; keeps your ratings
lumora cull ~/Pictures/some-trip --picks 20 --plan   # best 20, plus the edit and merge jobs as JSON
lumora hdr a.ARW b.ARW c.ARW --out hdr.tif
lumora filmstrip a.jpg b.jpg c.jpg d.jpg --film "Velvia 50" --out strip.jpg
```

## Contributing

Deterministic algorithms are built test-first with golden-image regression tests; AI parts are judged by metrics plus visual review. See [CONTRIBUTING.md](CONTRIBUTING.md). Speed, quality and meteor benchmarks (per-operation timing with regression alerts, a curated real-RAW set compared against Lightroom/darktable, and meteor detection recall on hand-confirmed sequences) are described in [benchmarks/README.md](benchmarks/README.md).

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

Render order: lens corrections, defringe, white balance, exposure, RAW base look, noise reduction,
dehaze/clarity/texture, tone, curves, colour, HSL, colour grading, local adjustments,
film/LUT, sharpening, straighten/perspective/crop, vignette, and grain last. Pure NumPy + OpenCV, so results
match on every OS.

Colour: RAW files are decoded without clipping into a linear Rec.2020 working space (default
crop applied, as-shot white balance recorded), and get a camera-profile-like base curve
(`base.profile`, `auto` by default) that keeps middle grey where it is and only rolls off
highlights. Brightness is never pushed by a blanket default: `--auto` / the `auto_tone`
tool chooses exposure, highlights and shadows for each image from its histogram. Export converts to sRGB (or Display P3, Adobe RGB, Rec. 2020 with `--color-space`) with gamut
mapping, so very saturated skies keep their hue. Exported JPEG/TIFF files carry the ICC
profile, the source's EXIF (camera, lens, exposure, capture time and GPS) and, if you set
them, author, copyright and a caption you confirmed (`lumora ai caption`). `--strip-gps`
leaves the position out; it is left out on its own when the keywords mention a nest or an
endangered species, or inside a private area of your config. `--sharpen screen|glossy|matte`,
`--upscale 2|4` and `--hdr` (a JPEG whose highlights glow on HDR screens) shape the file, not
the edit. TIFFs are deflate-compressed. Inputs are read
upright by their EXIF orientation, and JPEG/TIFF/PNG inputs with an embedded colour profile
(Adobe RGB, Display P3, ProPhoto, gray) are converted from that profile instead of being
assumed sRGB. HEIC/HEIF/HIF (phones, Canon HIF) are read with the `heif` extra: 10-bit
pixels, their profile or colour box, EXIF and rotation (HDR PQ/HLG files are not supported
yet). Previews sent to an AI carry no metadata at all.
Large photos are rendered and exported tile by tile: a typical edit of a 24 MP photo peaks
under 1 GB of memory, and a 100 MP file needs a small multiple of its own size.

## Layout

```
src/lumora/
  core/       Frame, EditParams, colour, RAW/EXIF/ICC/TIFF/HEIF I/O, state directory
  ingest/     shoot grouping
  cull/       measurements, catalog and XMP
  multi/      alignment, HDR, focus stacking, astro stacking, panorama, star trails
  ai/         AI tasks, prepare/submit for external AIs, edit plans, edit sessions, checks, optional providers
  single/     renderer, rule-based auto grade, gradient removal, denoise, film
  masks/      mask interfaces and models
  filmdata/   film library: versions of films, checks, choosing
  timelapse/  deflicker, holy grail, keyframes, ffmpeg export
  agent/      tool registry, MCP server
  engines/    external CLI wrappers
  accel/      accelerator selection (CPU / CUDA / MPS / DirectML)
docs/         architecture, AI core, tool reference, licence inventory
film-data/    how to measure your film and add it to the library (CC0)
tests/        synthetic inputs, property tests, golden-image regression (tests/golden)
benchmarks/   speed, real-RAW quality and meteor detection benchmarks (photos stay local)
```

## Licence

Lumora is licensed under the [Apache License 2.0](LICENSE) (see also [NOTICE](NOTICE)). Contributions are accepted under the same licence (Apache-2.0 section 5). The licence may change for future versions; releases already published under Apache-2.0 stay available under it. Third-party licences and **non-commercial models to avoid in shipped builds** are listed in [docs/licenses.md](docs/licenses.md).
