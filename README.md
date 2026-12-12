# Lumora

**English** | [简体中文](README.zh-CN.md)

Mac-local AI post-processing for landscape, astro and timelapse photography. AI first does the grouping, culling, multi-image merges and base grading; then you keep adjusting with a one-line prompt.

> Status: project scaffold (phase 0). Module interfaces are defined, some algorithms have working baseline implementations, and `TODO(phase-N)` marks what is still to be built. Full research and product design: [docs/research.md](docs/research.md) (Chinese).

## What it will do

| Module | Scope | Code |
| --- | --- | --- |
| Import & grouping | Auto-detect brackets, focus stacks, astro stacks, panoramas, timelapses, singles from time/exposure | `lumora/ingest` |
| Culling | Sharpness, exposure and star-quality scores, XMP rating write-back | `lumora/cull` |
| Multi-image | Bracketed HDR, focus stacking, separate sky + foreground astro stacking, panoramas, star trails | `lumora/multi` |
| Single image | Parametric renderer, AI base grading, light-pollution removal, denoise, film simulation | `lumora/single` |
| Masks | Sky, ground, subject, people, depth, luminance ranges | `lumora/masks` |
| Timelapse | Alignment/stabilisation, deflicker, holy-grail day-to-night ramps, AI keyframe grading, video export | `lumora/timelapse` |
| Agent | Every capability is a tool, served over MCP to the built-in assistant and external agents | `lumora/agent` |
| External engines | Siril, darktable, enfuse, focus-stack, ffmpeg (called as separate processes) | `lumora/engines` |

Core principle: **AI changes parameters, not pixels.** Tone, color, local adjustments and film looks are expressed as `EditParams`, so every edit is reproducible, undoable and interpolatable (timelapse keyframes rely on this).

## Quick start (Apple Silicon Mac)

```bash
brew install uv ffmpeg exiftool          # optional: siril, darktable, hugin
git clone https://github.com/Kraziyi/lumora && cd lumora
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,raw]"           # add astro,ml,psd,agent for astro/AI features
pytest                                   # unit tests on synthetic data, no photos needed
lumora doctor                            # check MPS/MLX and external tools
lumora cull ~/Pictures/some-night --write-xmp
lumora hdr a.ARW b.ARW c.ARW --out hdr.tif
```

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
  accel/      MPS / MLX device selection
docs/         research, architecture, roadmap, licence inventory
tests/        synthetic-data unit tests
```

## Licence

No licence has been chosen yet (open vs. closed source depends on the commercial decision, see the roadmap). Third-party licences and **non-commercial models to avoid in shipped builds** are listed in [docs/licenses.md](docs/licenses.md).
