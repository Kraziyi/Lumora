"""Speed benchmark: per-operation time and memory on fixed, synthetic, standard-size inputs.

Every render operation is a full `render()` call with exactly one EditParams section switched
on, so the benchmark only depends on the public parameter API. `identity` (all defaults) is
the fixed overhead every other render row includes; `delta_s` subtracts it.

Stack operations (`stack_*`) combine `--stack-frames` frames of a size: astro stacking with
each rejection method, and the full sky/ground stack with registration. They run only on
`--stack-sizes` (default: preview), because the whole-array stacking of older commits needs
several copies of every frame in memory.

Inputs are deterministic (seeded NumPy), so results are comparable across commits and
machines. Nothing here reads photos.

    python -m benchmarks.speed                               # preview + 24mp
    python -m benchmarks.speed --sizes preview --out a.json  # quick
    python -m benchmarks.speed --compare base.json --out head.json  # regression check
    python -m benchmarks.speed --ops stack_sigma_clip --stack-sizes 24mp --sizes 24mp

Memory is the peak of allocations traced by `tracemalloc` during the call. NumPy and the
OpenCV Python bindings allocate their arrays through it; OpenCV's internal scratch buffers
are not included, so treat it as a lower bound that is stable across platforms.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SCHEMA = 1

# (width, height). 24mp is a typical full-frame body, 100mp a medium-format body.
SIZES: dict[str, tuple[int, int]] = {
    "preview": (1536, 1024),
    "24mp": (6000, 4000),
    "100mp": (11656, 8742),
}
DEFAULT_SIZES = ("preview", "24mp")
DEFAULT_STACK_SIZES = ("preview",)
DEFAULT_STACK_FRAMES = 16
# stack op -> rejection method; stack_sky_ground registers and splits sky and ground
STACK_OPS: dict[str, str] = {
    "stack_sigma_clip": "sigma_clip",
    "stack_median": "median",
    "stack_mean": "mean",
    "stack_sky_ground": "sigma_clip",
}


def synthetic_frame(width: int, height: int, seed: int = 0) -> np.ndarray:
    """Deterministic linear RGB scene with smooth sky, textured ground, edges and noise.

    Generated at low resolution and upscaled, so the cost is small and the content
    (gradients, edges, saturated colours, highlights) is similar at every size.
    """
    import cv2

    rng = np.random.default_rng(seed)
    lh, lw = 256, max(16, round(256 * width / height))
    y = np.linspace(0, 1, lh, dtype=np.float32)[:, None, None]
    x = np.linspace(0, 1, lw, dtype=np.float32)[None, :, None]
    sky = np.array([0.15, 0.25, 0.6], np.float32) * (1.2 - y) + 0.05 * x
    ground = rng.uniform(0.02, 0.5, (lh, lw, 1)).astype(np.float32) * np.array(
        [0.8, 0.65, 0.4], np.float32)
    horizon = (y > 0.55).astype(np.float32)
    small = sky * (1 - horizon) + ground * horizon
    small[40:60, int(lw * 0.7):int(lw * 0.7) + 20] = 4.0  # a clipped "sun"
    img = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    noise = rng.standard_normal((height, width, 1), dtype=np.float32) * 0.004
    return np.maximum(img + noise, 0).astype(np.float32)


def _ops() -> dict[str, dict]:
    """Operation name -> EditParams JSON with exactly one section non-identity."""
    linear_sky = {"components": [{"shape": {"type": "linear", "y0": 0.0, "y1": 0.5}}]}
    return {
        "identity": {},
        "lens": {"lens": {"distortion": 0.3, "vignetting": 0.5, "ca_red": 0.2, "ca_blue": -0.2}},
        "white_balance": {"white_balance": {"temperature_k": 6500, "tint": 10}},
        "exposure": {"tone": {"exposure_ev": 0.5}},
        "noise_reduction": {"detail": {"noise_luminance": 0.4, "noise_color": 0.5}},
        "dehaze": {"presence": {"dehaze": 0.4}},
        "clarity": {"presence": {"clarity": 0.4}},
        "texture": {"presence": {"texture": 0.4}},
        "tone": {"tone": {"contrast": 0.3, "highlights": -0.6, "shadows": 0.5, "whites": 0.2,
                          "blacks": -0.2}},
        "curve": {"curve": {"master": [[0, 0], [0.25, 0.2], [0.75, 0.82], [1, 1]],
                            "blue": [[0, 0.03], [1, 1]]}},
        "color": {"color": {"saturation": 0.2, "vibrance": 0.3, "temperature_shift": 0.2}},
        "hsl": {"hsl": {"blue": {"saturation": -0.3, "luminance": -0.2},
                        "orange": {"hue": 0.2, "saturation": 0.3}}},
        "grading": {"grading": {"shadows": {"hue_deg": 220, "saturation": 0.3},
                                "highlights": {"hue_deg": 40, "saturation": 0.2}}},
        "palette": {"palette": {"amount": 0.6, "saturation": 0.2}},
        "mask_linear": {"local": [{"mask": linear_sky, "tone": {"exposure_ev": -0.5}}]},
        "mask_luminance": {"local": [{"mask": {"components": [{"shape": {
            "type": "luminance", "lo": 0.6, "hi": 1.0}}]}, "tone": {"highlights": -0.5}}]},
        "mask_color": {"local": [{"mask": {"components": [{"shape": {
            "type": "color", "samples": [[0.3, 0.45, 0.8]]}}]}, "color": {"saturation": 0.3}}]},
        "film": {"film": {"stock": "warm-negative", "grain": 0.3, "halation": 0.3}},
        "sharpen": {"detail": {"sharpen_amount": 0.8, "sharpen_masking": 0.5}},
        "geometry": {"geometry": {"rotate_deg": 2.0, "crop": [0.05, 0.05, 0.95, 0.95]}},
        "effects": {"effects": {"vignette": -0.4, "grain": 0.3}},
        "typical_landscape": {
            "tone": {"exposure_ev": 0.3, "contrast": 0.2, "highlights": -0.6, "shadows": 0.4},
            "presence": {"clarity": 0.2, "dehaze": 0.15, "texture": 0.1},
            "color": {"vibrance": 0.25},
            "detail": {"sharpen_amount": 0.5, "sharpen_masking": 0.5,
                       "noise_luminance": 0.3, "noise_color": 0.5},
            "local": [{"mask": linear_sky, "tone": {"exposure_ev": -0.5}}],
        },
    }


OPS = _ops()


def stack_inputs(width: int, height: int, n: int) -> tuple[list[np.ndarray], np.ndarray]:
    """N deterministic frames (the synthetic scene shifted a little and re-noised, like an
    untracked sequence) and a sky mask (top half)."""
    import cv2

    base = synthetic_frame(width, height)
    rng = np.random.default_rng(1)
    frames = []
    for i in range(n):
        m = np.float32([[1, 0, 0.7 * i], [0, 1, 0.3 * i]])
        f = cv2.warpAffine(base, m, (width, height), borderMode=cv2.BORDER_REFLECT)
        f += rng.standard_normal(f.shape[:2], dtype=np.float32)[..., None] * 0.004
        frames.append(f)
    mask = np.zeros((height, width), np.float32)
    mask[: height // 2] = 1
    return frames, mask


def _stack_fn(name: str, frames: list[np.ndarray], mask: np.ndarray,
              device: str = "cpu") -> Callable[[], object]:
    import inspect

    from lumora.multi import astro_stack

    method = STACK_OPS[name]
    # Keep CPU as the baseline unless a benchmark explicitly requests a GPU.
    kw = ({"device": device} if "device" in inspect.signature(astro_stack.combine).parameters
          else {})
    if name == "stack_sky_ground":
        return lambda: astro_stack.stack_sky_and_ground(frames, mask, 0, method, **kw)
    # Older commits (the base of a PR) only combine a stacked N x H x W x C array.
    if "strip_mb" in inspect.signature(astro_stack.combine).parameters:
        return lambda: astro_stack.combine(frames, method, **kw)
    return lambda: astro_stack.combine(np.stack(frames), method)


@dataclass
class Result:
    op: str
    size: str
    megapixels: float
    repeats: int
    median_s: float
    min_s: float
    delta_s: float | None
    peak_mb: float
    provider: str | None = None


def measure(fn: Callable[[], object], repeats: int, warmup: int = 1) -> tuple[list[float], float]:
    """Run `fn` warmup + repeats times; return wall times and traced peak memory in MB."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return times, peak / 2**20


@dataclass
class SequenceResult(Result):
    fps: float = 0.0


def _timelapse(img, count, device):
    """Measure streaming render throughput with shared context and known camera motion."""
    from lumora.accel.render_context import context
    from lumora.core.params import EditParams
    from lumora.single.render import render
    from lumora.timelapse.deflicker import deflicker_gains
    from lumora.timelapse.keyframes import Keyframe, propagate

    if count < 2:
        raise ValueError("timelapse needs at least two frames")
    ctx = context(device)
    params = propagate([Keyframe(0, EditParams.model_validate(OPS["tone"])),
                        Keyframe(count - 1, EditParams.model_validate(OPS["color"]))], count)
    # The tool measures brightness on small copies. Never hold a whole RAW sequence.
    stride = max(1, int(np.ceil(max(img.shape[:2]) / 1024)))
    small = [img[::stride, ::stride] * np.float32(1 + 0.1 * np.sin(i)) for i in range(count)]

    def sequence():
        gains = deflicker_gains(small, device=ctx)
        for i, p in enumerate(params):
            delta = (1.7 * np.sin(i), -2.6 * np.cos(i))
            tone = p.tone.model_copy(update={"exposure_ev": float(gains[i])})
            render(img, p.model_copy(update={"tone": tone}), device=ctx, shift=delta)

    return sequence


def run(sizes: list[str], ops: list[str] | None = None, repeats: dict[str, int] | None = None,
        progress: Callable[[str], None] | None = None,
        stack_sizes: list[str] | tuple[str, ...] = DEFAULT_STACK_SIZES,
        stack_frames: int = DEFAULT_STACK_FRAMES, device: str = "cpu") -> list[Result]:
    import inspect

    from lumora.core.params import EditParams
    from lumora.single.render import render

    # Older commits (the base of a PR) may predate `meta`; keep the benchmark runnable there.
    kw = ({"meta": {"as_shot_temperature_k": 5200.0, "as_shot_tint": 0.0}}
          if "meta" in inspect.signature(render).parameters else {})
    if "device" in inspect.signature(render).parameters:
        from lumora.accel.render_context import RenderContext

        # A standalone ONNX benchmark must also work without torch installed.
        kw["device"] = RenderContext("cpu" if ops == ["onnx_depth"] else device)
    names = ops or [*OPS, *STACK_OPS]
    if "identity" not in names:
        names = ["identity", *names]
    render_names = [n for n in names if n in OPS]
    stack_names = [n for n in names if n in STACK_OPS]
    results: list[Result] = []
    for size in sizes:
        w, h = SIZES[size]
        img = synthetic_frame(w, h)
        mp = w * h / 1e6
        reps = (repeats or {}).get(size) or (5 if mp < 4 else 2 if mp < 50 else 1)
        warm = 1 if mp < 50 else 0
        base = None
        for name in render_names:
            try:
                params = EditParams.model_validate(OPS[name])
            except ValueError as e:  # an older commit without this feature (base of a PR)
                if progress:
                    progress(f"{size:>8} {name:<18} skipped: {type(e).__name__}")
                continue
            try:
                times, peak = measure(lambda p=params, im=img: render(im, p, **kw), reps, warm)
            except Exception as e:  # noqa: BLE001 - report and keep benchmarking the rest
                if progress:
                    progress(f"{size:>8} {name:<18} failed: {type(e).__name__}: {e}")
                continue
            med = statistics.median(times)
            if name == "identity":
                base = med
            r = Result(name, size, round(mp, 2), reps, round(med, 6), round(min(times), 6),
                       None if base is None or name == "identity" else round(med - base, 6),
                       round(peak, 1))
            results.append(r)
            if progress:
                progress(f"{size:>8} {name:<18} {med * 1000:9.1f} ms  {peak:8.1f} MB")
        if "onnx_depth" in names:
            from lumora.masks.models import DepthAnythingV2Small

            model = DepthAnythingV2Small(device=device)
            if not model.ready():
                raise FileNotFoundError(f"Cache the depth model first: {model.path}")
            times, peak = measure(lambda m=model, im=img: m.predict(im), reps)
            med = statistics.median(times)
            provider = model.providers[0]
            results.append(Result("onnx_depth", size, round(mp, 2), reps, round(med, 6),
                                  round(min(times), 6), None, round(peak, 1), provider))
            if progress:
                progress(f"{size:>8} onnx_depth {med * 1000:9.1f} ms  {provider}")
        if not stack_names or size not in stack_sizes:
            active_stacks = []
        else:
            active_stacks = stack_names
            frames, mask = stack_inputs(w, h, stack_frames)
        for name in active_stacks:
            try:
                times, peak = measure(_stack_fn(name, frames, mask, device), reps, warm)
            except Exception as e:  # noqa: BLE001 - report and keep benchmarking the rest
                if progress:
                    progress(f"{size:>8} {name:<18} failed: {type(e).__name__}: {e}")
                continue
            med = statistics.median(times)
            results.append(Result(name, size, round(mp, 2), reps, round(med, 6),
                                  round(min(times), 6), None, round(peak, 1)))
            if progress:
                progress(f"{size:>8} {name:<18} {med * 1000:9.1f} ms  {peak:8.1f} MB"
                         f"  ({stack_frames} frames)")
        if active_stacks:
            del frames
        if "timelapse" in names:
            sequence = _timelapse(img, stack_frames, kw["device"])
            times, peak = measure(sequence, reps, warmup=1)
            med = statistics.median(times)
            fps = stack_frames / med
            results.append(SequenceResult("timelapse", size, round(mp, 2), reps, round(med, 6),
                                          round(min(times), 6), None, round(peak, 1),
                                          fps=round(fps, 3)))
            if progress:
                progress(f"{size:>8} timelapse {fps:9.2f} fps  ({stack_frames} frames)")
            del sequence
    return results


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment() -> dict:
    import cv2

    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "timestamp": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "cv2_threads": cv2.getNumThreads(),
    }


def report(results: list[Result]) -> dict:
    return {"schema": SCHEMA, "env": environment(), "results": [asdict(r) for r in results]}


@dataclass
class Regression:
    op: str
    size: str
    base_s: float
    head_s: float

    @property
    def ratio(self) -> float:
        return self.head_s / self.base_s if self.base_s else float("inf")


def compare(base: dict, head: dict, threshold: float = 0.2,
            min_abs_s: float = 0.005) -> list[Regression]:
    """Rows of `head` slower than `base` by more than `threshold` (relative) AND `min_abs_s`.

    Both conditions are required so tiny ops do not flap on timer noise.
    """
    key = {(r["op"], r["size"]): r for r in base["results"]}
    out = []
    for r in head["results"]:
        b = key.get((r["op"], r["size"]))
        if not b:
            continue
        bt, ht = b["median_s"], r["median_s"]
        if ht - bt > min_abs_s and ht > bt * (1 + threshold):
            out.append(Regression(r["op"], r["size"], bt, ht))
    return out


def format_compare(base: dict, head: dict) -> str:
    key = {(r["op"], r["size"]): r for r in base["results"]}
    lines = [f"{'size':>8} {'op':<18} {'base ms':>9} {'head ms':>9} {'change':>8}"]
    for r in head["results"]:
        b = key.get((r["op"], r["size"]))
        if not b:
            continue
        bt, ht = b["median_s"] * 1000, r["median_s"] * 1000
        ch = f"{(ht / bt - 1) * 100:+.0f}%" if bt else "n/a"
        lines.append(f"{r['size']:>8} {r['op']:<18} {bt:9.1f} {ht:9.1f} {ch:>8}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sizes", default=",".join(DEFAULT_SIZES),
                    help=f"comma list of {sorted(SIZES)}")
    ap.add_argument("--device", default="cpu", help="device for supported operations (default CPU)")
    ap.add_argument("--ops", default=None, help="comma list of ops (default: all)")
    ap.add_argument("--repeats", type=int, default=None, help="override repeats for every size")
    ap.add_argument("--stack-sizes", default=",".join(DEFAULT_STACK_SIZES),
                    help="comma list of sizes the stack_* ops run on")
    ap.add_argument("--stack-frames", type=int, default=DEFAULT_STACK_FRAMES,
                    help="frames per stack_* or timelapse op")
    ap.add_argument("--timelapse", action="store_true", help="benchmark sequence FPS")
    ap.add_argument("--out", type=Path, default=None, help="write results JSON here")
    ap.add_argument("--history", type=Path, default=None,
                    help="append this run as one JSON line (local history across commits)")
    ap.add_argument("--compare", type=Path, default=None, help="baseline JSON to compare against")
    ap.add_argument("--threshold", type=float, default=0.2, help="relative slowdown that fails")
    ap.add_argument("--min-abs-ms", type=float, default=5.0, help="absolute slowdown that fails")
    a = ap.parse_args(argv)

    sizes = [s.strip() for s in a.sizes.split(",") if s.strip()]
    stack_sizes = [s.strip() for s in a.stack_sizes.split(",") if s.strip()]
    unknown = [s for s in sizes + stack_sizes if s not in SIZES]
    ops = [o.strip() for o in a.ops.split(",")] if a.ops else None
    unknown += [o for o in ops or [] if o not in OPS and o not in STACK_OPS and o != "onnx_depth"]
    if unknown:
        ap.error(f"unknown size/op: {unknown}")
    if a.timelapse:
        ops = [*(ops or []), "timelapse"]
    reps = {s: a.repeats for s in sizes} if a.repeats else None
    rep = report(run(sizes, ops, reps, progress=lambda s: print(s, file=sys.stderr),
                     stack_sizes=stack_sizes, stack_frames=a.stack_frames, device=a.device))
    rep["env"]["requested_device"] = a.device
    text = json.dumps(rep, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")
    if a.history:
        a.history.parent.mkdir(parents=True, exist_ok=True)
        with a.history.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rep) + "\n")
    if not a.out and not a.history:
        print(text)
    if a.compare:
        base = json.loads(a.compare.read_text(encoding="utf-8"))
        print(format_compare(base, rep))
        regs = compare(base, rep, a.threshold, a.min_abs_ms / 1000)
        for r in regs:
            print(f"REGRESSION {r.size} {r.op}: {r.base_s * 1000:.1f} -> {r.head_s * 1000:.1f} ms "
                  f"(x{r.ratio:.2f})")
        return 1 if regs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
