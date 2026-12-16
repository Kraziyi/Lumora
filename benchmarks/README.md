# Benchmarks

Three benchmarks, all run from the repo root with the project venv. None is part of
`pytest`; their own logic is unit-tested in `tests/test_benchmarks.py` on synthetic data.

## Speed (`benchmarks/speed.py`)

Per-operation wall time and memory on fixed, synthetic, standard-size inputs:

| size    | pixels        | stands for                  |
| ------- | ------------- | --------------------------- |
| preview | 1536 x 1024   | interactive preview (1.5 MP) |
| 24mp    | 6000 x 4000   | full-frame body             |
| 100mp   | 11656 x 8742  | medium-format body (opt-in) |

Each operation is one `render()` call with a single `EditParams` section switched on;
`identity` is the fixed overhead included in every row (`delta_s` subtracts it).
`typical_landscape` is a realistic multi-section edit.

Stack operations combine `--stack-frames` (default 16) synthetic frames of one size:
`stack_sigma_clip`, `stack_median` and `stack_mean` (`astro_stack.combine`) and
`stack_sky_ground` (registration plus separate sky and ground stacks). They run only on
`--stack-sizes` (default `preview`), since commits before strip-wise stacking held several
copies of every frame in memory and cannot stack 24 MP sequences on a CI runner.

```bash
python -m benchmarks.speed                                   # preview + 24mp, JSON to stdout
python -m benchmarks.speed --sizes 100mp --ops typical_landscape
python -m benchmarks.speed --out head.json --compare base.json   # exit 1 on a slowdown
python -m benchmarks.speed --history benchmarks/results/history.jsonl  # local history
python -m benchmarks.speed --sizes 24mp --stack-sizes 24mp --ops stack_sigma_clip
```

A slowdown is reported when a row is both more than `--threshold` (default 20%) and
`--min-abs-ms` (default 5 ms) slower. Memory (`peak_mb`) is the `tracemalloc` peak:
NumPy and OpenCV-binding arrays are counted, OpenCV's internal scratch buffers are not.

CI (`.github/workflows/bench.yml`) benchmarks the PR's base and head on the same runner,
posts the comparison to the job summary, raises a warning per slowdown and keeps the JSON
as an artifact for every commit on `main`. This is also the baseline the future
platform-specific backends (MLX, Core ML, TensorRT) are measured against.

## CPU vs GPU stacking (`benchmarks/gpu_stack.py`)

Times `combine` (each method) and `stack_sky_and_ground` on the NumPy path and on a PyTorch
device for the same synthetic frames, and reports the speed-up and the largest difference
between the two results. Needs torch built for the device (`lumora[ml]`; for NVIDIA install
the CUDA wheel from download.pytorch.org).

```bash
python -m benchmarks.gpu_stack                                # 16 x 24 MP, best device
python -m benchmarks.gpu_stack --device cuda --frames 32 --out gpu.json
```

## Quality (`benchmarks/quality/`)

A curated set of real RAW files (`manifest.json`): 20 non-portrait images from three
camera systems (Hasselblad X2D 100C, Canon EOS R8, Sony A1 II) covering daylight
landscape, astro, sunsets with the sun in frame, moon and eclipses, blue hour city, haze,
rainbow and saturated subjects. Each entry has scene and lighting tags and the
challenges that make it hard.

The photos are not in the repo. The manifest stores only file names, sizes and a
fingerprint (sha256 of the first 4 MiB); the runner finds the files anywhere under your
photo library and opens them read-only:

```bash
export LUMORA_SAMPLES_DIR=~/Pictures
python -m benchmarks.quality.run                       # as-shot render vs references
python -m benchmarks.quality.run --params look.json    # any EditParams
python -m benchmarks.quality.run --only lake-lone-tree,perseids-milky-way --max-side 0
python -m benchmarks.quality.run --darktable           # also vs darktable-cli, if installed
```

References per sample, when present next to the RAW:

- `lightroom`: the owner's exported JPEG. This is an edited look, not a neutral render, so
  today it measures how far an as-shot render is from the owner's taste; it becomes the
  target for evaluating AI base grading.
- `darktable`: `darktable-cli` default rendering (cached in the output folder).

Metrics (`metrics.py`): our render is aligned to the reference with ORB features and a
similarity transform (handles crops and straightening), then mean and p95 ΔE76 in CIELAB,
SSIM on L*, and L*/a*/b* histogram distances (which need no alignment, so they also cover
featureless frames like a lone moon), plus no-reference clipping and crushed-shadow
percentages. Output (git-ignored, `benchmarks/quality/_out/`): a side-by-side JPEG per
sample, `results.json` and an `index.html` contact sheet.

To add a sample, copy an entry in `manifest.json` and fill in `size_bytes` and
`fingerprint` (`python -c "from benchmarks.quality.samples import fingerprint;
print(fingerprint(__import__('pathlib').Path('X.CR3')))"`). Never add portraits or
photos of people.

## Meteors (`benchmarks/meteors/`)

Detection recall and precision on real sequences, scored against meteors the owner
confirmed by hand. The photos and the ground truth stay out of git (put them in
`samples/raw/<sequence>/`, which is ignored); only the format and the runner are here.

Ground truth is `meteors.truth.json` in the sequence folder (format in
`benchmarks/meteors/truth.py`): one entry per confirmed meteor with its file name and,
optionally, the streak's endpoints in full-resolution pixels and a `shower` / `sporadic`
label. `complete: false` marks a confirmed subset, where only recall is meaningful.

```bash
python -m benchmarks.meteors.run samples/raw/perseids-D
python -m benchmarks.meteors.run samples/raw/perseids-E --max-side 2400   # old downscale
python -m benchmarks.meteors.run samples/raw/perseids-D --out d.json \
    --history benchmarks/results/meteors.jsonl
```

The runner calls the same detection as the `detect_meteors` tool, without its 24-candidate
cap per review request, and labels every streak with the `meteor_review` rule fallback.
A detection matches a confirmed meteor on the same or an adjacent frame (`--frame-tol`)
when its centre is within `--dist-tol` pixels of the confirmed streak and its direction
within `--angle-tol` degrees; frame-only entries match the brightest detection on that
frame. Output: recall, precision, recall by streak length and by label, every miss, every
false positive with its rule label (plane, satellite, noise), and the runtime.

Baseline (Perseids 2025, groups D and E, before #82): 76 confirmed meteors, about 83 %
recall. Record new results for each detection change in the PR description.
