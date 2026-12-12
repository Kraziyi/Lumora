# Contributing to Lumora

[README](README.md) · [中文 README](README.zh-CN.md)

## Language
All code, comments, docstrings, commit messages and this file are in English. The README is
maintained in English and Chinese; update both together.

## How we test

Lumora has two kinds of code, and they are verified differently.

### 1. Deterministic algorithms: test-first (TDD) + golden images
Rendering, tone/color math, alignment, stacking, HDR, focus stacking, deflicker, gradient
removal, film looks, exporters, grouping heuristics.

1. **Write the failing test first.** Use synthetic, seeded inputs from `tests/synthetic.py`
   (gray ramps, color checker, star fields, sky/ground scenes). Assert *properties*, not
   magic numbers, for example:
   - identity parameters return the input unchanged;
   - +1 EV exposure doubles linear values;
   - a local adjustment never touches pixels outside its mask;
   - sigma-clipping rejects an injected satellite trail;
   - deflicker reduces frame-to-frame brightness jitter by at least 2x;
   - output is finite, non-negative and has the input's shape.
2. **Implement until the tests pass.**
3. **Add a golden-image regression test** once the behaviour is right
   (`tests/test_golden.py`):
   ```python
   from tests.golden.harness import assert_golden
   assert_golden("render_tone_curve", render(gray_ramp(), params))
   ```
   Create or refresh goldens with `pytest --update-golden -k <name>`, **look at the result**,
   and commit the `.npz` in `tests/golden/data/` together with the code change. A golden
   change must be intentional and mentioned in the commit message.

Golden comparisons are tolerance-based (max abs error, mean abs error, PSNR) so the same
golden passes on macOS, Windows and Linux and on CPU vs. GPU backends. On failure a
side-by-side `expected | actual | 10x diff` PNG is written to `tests/golden/_failures/` and
uploaded as a CI artifact.

### 2. AI and aesthetic components: metrics + visual review
Base-grading models, masks, culling scores, prompt-driven edits.

- Track objective metrics on a fixed evaluation set (e.g. ΔE / parameter error against the
  owner's edits, mask IoU, culling precision/recall vs. the owner's picks).
- Produce before/after contact sheets for visual review; a human signs off on regressions.
- The deterministic wrappers around models (pre/post-processing, parameter clamping) still
  follow section 1.

### 3. Benchmarks
`benchmarks/` holds a speed benchmark (per-operation time and memory at fixed sizes; CI
compares every PR with its base) and a quality benchmark on a curated real-RAW set that
stays on the contributor's machine. Run the speed benchmark for any change to a pixel path;
run the quality benchmark for changes to decoding, tone or colour. See
[benchmarks/README.md](benchmarks/README.md).

## Cross-platform
Every feature must work and give the same result on macOS, Windows and Linux via the CPU
path. Accelerated backends (CUDA, MPS, DirectML, later MLX/Core ML/TensorRT) must pass the same
golden tests within tolerance. CI runs all three operating systems.

## Commands
```bash
uv pip install -e ".[dev]"
pytest -q                      # all tests
pytest -q --update-golden -k X # regenerate goldens matching X, then review and commit
ruff check .
```

## Never commit
Photos, RAW files, model weights, videos. Local samples go in `samples/raw/` (ignored).
