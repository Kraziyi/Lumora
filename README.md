# Lumora

**English** | [简体中文](README.zh-CN.md)

Cross-platform (macOS, Windows, Linux), local-first AI post-processing for landscape, astro and timelapse photography. AI first does the grouping, culling, multi-image merges and base grading; then you keep adjusting with a one-line prompt.

> Status: project scaffold (phase 0). Module interfaces are defined, some algorithms have working baseline implementations, and `TODO(phase-N)` marks what is still to be built. Full research and product design: [docs/research.md](docs/research.md) (Chinese).

## What it will do

| Module | Scope | Code |
| --- | --- | --- |
| Import & grouping | Auto-detect brackets, focus stacks, astro stacks, panoramas, timelapses, singles from time/exposure | `lumora/ingest` |
| Culling | Sharpness, exposure and star-quality scores, XMP rating write-back | `lumora/cull` |
| Multi-image | Bracketed HDR, focus stacking, separate sky + foreground astro stacking, panoramas, star trails | `lumora/multi` |
| Single image | Parametric editor (white balance, tone, curves, HSL, colour grading, clarity/texture/dehaze, sharpening, noise reduction, lens corrections, crop/straighten, vignette, grain, film looks, LUTs), AI base grading, light-pollution removal | `lumora/single` |
| Masks | Linear/radial gradients, luminance and colour ranges, brush, add/subtract/intersect; AI sky, ground, subject, people, depth (planned) | `lumora/masks` |
| Timelapse | Alignment/stabilisation, deflicker, holy-grail day-to-night ramps, AI keyframe grading, video export | `lumora/timelapse` |
| Agent | Every capability is a tool, served over MCP to the built-in assistant and external agents | `lumora/agent` |
| External engines | Siril, darktable, enfuse, focus-stack, ffmpeg (called as separate processes) | `lumora/engines` |

Core principle: **AI changes parameters, not pixels.** Tone, color, local adjustments and film looks are expressed as `EditParams`, so every edit is reproducible, undoable and interpolatable (timelapse keyframes rely on this).

## Platforms

One codebase with identical behaviour on macOS, Windows and Linux. The default path is pure Python + NumPy/OpenCV on CPU, and AI models run through PyTorch / ONNX Runtime on whatever accelerator is present (CUDA, Apple MPS, DirectML, or CPU). Platform-specific acceleration (MLX / Core ML on Apple Silicon, TensorRT on NVIDIA, etc.) comes later as optional backends that must produce the same results as the CPU path.

## Quick start

```bash
# install uv and ffmpeg for your OS (macOS: brew, Windows: winget/scoop, Linux: apt/dnf)
git clone https://github.com/Kraziyi/lumora && cd lumora
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,raw]"           # add astro,ml,psd,agent for astro/AI features
pytest                                   # unit tests on synthetic data, no photos needed
lumora doctor                            # check accelerators and external tools
lumora cull ~/Pictures/some-night --write-xmp
lumora hdr a.ARW b.ARW c.ARW --out hdr.tif
```

## Contributing

Deterministic algorithms are built test-first with golden-image regression tests; AI parts are judged by metrics plus visual review. See [CONTRIBUTING.md](CONTRIBUTING.md). Speed and quality benchmarks (per-operation timing with regression alerts, and a curated real-RAW set compared against Lightroom/darktable) are described in [benchmarks/README.md](benchmarks/README.md).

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
  single/     renderer, AI base grading, gradient removal, denoise, film
  masks/      mask interfaces and models
  timelapse/  deflicker, holy grail, keyframes, ffmpeg export
  agent/      tool registry, prompting, MCP server
  engines/    external CLI wrappers
  accel/      accelerator selection (CPU / CUDA / MPS / DirectML)
docs/         research, architecture, roadmap, licence inventory
tests/        synthetic inputs, property tests, golden-image regression (tests/golden)
benchmarks/   speed benchmark, real-RAW quality benchmark (photos stay local)
```

## Licence

No licence has been chosen yet (open vs. closed source depends on the commercial decision, see the roadmap). Third-party licences and **non-commercial models to avoid in shipped builds** are listed in [docs/licenses.md](docs/licenses.md).
