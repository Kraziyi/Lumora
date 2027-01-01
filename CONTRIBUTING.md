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

## Test layers

Unit, property and golden tests prove that functions are right. They do not prove that a
user can install Lumora and use it: the MCP server, export metadata and session timing all
broke while those tests stayed green (findings of 2026-12-12). So every user-facing entry
point also has an **end-to-end journey** in `tests/e2e/` (marker `e2e`).

| Layer | What it checks | Where | Budget |
| --- | --- | --- | --- |
| Unit, property, golden | algorithms, parameters, validation | `tests/` | the whole suite stays under a minute |
| End-to-end journeys | a real way of using Lumora, start to finish: the installed `lumora` command or an MCP client as a subprocess, synthetic DNG/JPEG input, assertions on exit codes, JSON output, the edit tree and the files on disk | `tests/e2e/` | a few seconds per journey |
| Install smoke | a wheel installed with pip into a clean venv runs `lumora`, `lumora mcp` and journeys J1/J2 | CI job `install-smoke` | |
| Real RAWs | quality and speed on real photos | `benchmarks/` (local) | |

Journeys (keep this list in sync with `tests/e2e/`):

- **J1** scenario 1 over the CLI: prepare, answer, submit with `--out`, a prompt turn, render.
- **J2** MCP: an MCP client lists the tools (every tool advertises its real arguments),
  prepares, submits and exports.
- **J3** exported files: EXIF, ICC profile, TIFF compression, input orientation and input colour profile.
- **J4** a stale request: the photographer changed things after `prepare`.
- **J5** headless `ai auto` with a provider that cannot run.
- **J6** merge (HDR; a night focus stack with masks; a light-painted burst) then grade the
  result.
- **J7** common errors print one line, no traceback.
- **J8** `LUMORA_HOME` keeps the photo folder clean.
- **J9** `cull --write-xmp` merges into an existing Lightroom sidecar.
- **J10** batch: sync one photo's look to others, export many, `ai auto` on several photos.
- **J17** timelapse: prepare, plan, render numbered frames; a passing light does not darken
  the rest, and the brightness check is written.
- **J18** star trails drawn on to a chosen angle: a second file, labelled as extended also
  after export; refused when the angle is already reached.
- **J20** wide-angle night: `align_sky`, then a stack registered through the lens.
- **J22** film scans: areas are proposed and chosen, grain is measured into a version in the
  person's film library, found by the film's name and put on a photo;
  colour is read from the same photos into it and tints a photo; a wrong file gets reasons.

Keep journeys light: synthetic inputs of a few hundred pixels, one test per journey, extend
an existing journey before adding a new one. A known bug is written as a failing journey
marked `@pytest.mark.xfail(strict=True, reason=...)`; the fix removes the marker (strict
means the test fails once the bug is fixed and the marker is still there).

## Definition of done

1. **Design first.** The PR description states the contract: which CLI commands, MCP tools,
   output files or session states are added or changed, with their inputs and outputs.
2. **Tests first.** A new entry point gets a journey (or a step in one); a bug fix starts
   with a test that fails without the fix. Commit the test before the code.
3. **Implement** until the tests pass.
4. **Docs.** README (both languages) and `docs/tools.md` updated; a documented command is
   run by a journey.

CI enforces the rest:

- Every extra except `ml` is installed, and `LUMORA_STRICT_SKIPS=1` turns a test skipped for
  a missing dependency into a failure (allowed: the `ml` extra and MLX, see
  `tests/conftest.py`).
- Dependencies have an upper bound below the next major version in `pyproject.toml` and are
  locked in `uv.lock`; CI installs with `uv sync --frozen`. Change a dependency with
  `uv lock` in the same PR; lift an upper bound in its own PR.
- `install-smoke` installs the built wheel with pip, without the lock file, as a new user
  would.
- `latest-deps` runs daily with the newest allowed releases and opens an issue when they
  break the tests.

Never delete, skip or loosen a test to make CI green. `pragma: no cover` is for
platform-specific code only, never for an entry point.

## Branches, PRs and issues

`main` is protected: changes land only through PRs whose required CI checks pass (tests on
all three platforms and `install-smoke`). Write `Closes #N` in the PR description for every
issue it finishes (`Part of #N` otherwise), so merging closes it. Head branches are deleted
on merge; delete a branch yourself if its PR is closed without merging. See `AGENTS.md`
("Git workflow") for the full rules.

## Cross-platform
Every feature must work and give the same result on macOS, Windows and Linux via the CPU
path. Accelerated backends (CUDA, MPS, DirectML, later MLX/Core ML/TensorRT) must pass the same
golden tests within tolerance. CI runs all three operating systems.

## Commands
```bash
uv sync --frozen --extra dev --extra raw --extra agent   # add astro, psd, claude, openai as needed
uv run pytest -q               # all tests
uv run pytest -q -m e2e        # only the end-to-end journeys
uv run pytest -q --update-golden -k X # regenerate goldens matching X, then review and commit
uv run ruff check .
```

## Never commit
Photos, RAW files, model weights, videos. Local samples go in `samples/raw/` (ignored).
