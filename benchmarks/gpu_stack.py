"""CPU vs GPU stacking and meteor detection: time and agreement on the same frames.

Runs `astro_stack.combine` (each method) and the full `stack_sky_and_ground` once on the
NumPy path (all CPU cores) and once with `device=` a PyTorch device, then reports the
times, the speed-up and how far the GPU result is from the CPU result. Needs torch with
the device's support (`pip install torch --index-url https://download.pytorch.org/whl/cu128`
for NVIDIA). Nothing here reads photos.

    python -m benchmarks.gpu_stack                          # 16 x 24 MP on the best device
    python -m benchmarks.gpu_stack --frames 32 --size preview --device cuda --out gpu.json
    python -m benchmarks.gpu_stack --trails-only --frames 6 --half --size 24mp
    python -m benchmarks.gpu_stack --half        # frames held as float16 (load_compact)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from benchmarks.speed import SIZES, stack_inputs

METHODS = ("sigma_clip", "median", "mean")


def _time(fn: Callable[[], np.ndarray], repeats: int) -> tuple[float, np.ndarray]:
    out = fn()  # warm-up: CUDA context, kernels, allocator
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def environment(device: str) -> dict:
    import os

    import torch

    env = {"platform": platform.platform(), "cpu_count": os.cpu_count(),
           "torch": torch.__version__, "device": device}
    if device == "cuda":
        env["gpu"] = torch.cuda.get_device_name(0)
        env["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return env


def run(size: str, frames: int, device: str, repeats: int = 2,
        progress: Callable[[str], None] | None = None, half: bool = False,
        trails_only: bool = False) -> dict:
    from lumora.accel.stack import resolve_device
    from lumora.multi.astro_stack import combine, stack_sky_and_ground

    dev = resolve_device(device)
    w, h = SIZES[size]
    fs, mask = stack_inputs(w, h, frames)
    if half:  # as stack_astro holds them: float16 in memory, float32 math
        fs = [f.astype(np.float16) for f in fs]
    rows = []
    jobs: list[tuple[str, Callable[[str | None], np.ndarray]]] = [
        (m, lambda d, m=m: combine(fs, m, device=d)) for m in METHODS]
    jobs.append(("sky_ground", lambda d: stack_sky_and_ground(fs, mask, 0, device=d)["composite"]))

    def meteors(d: str | None) -> np.ndarray:
        from lumora.multi.meteors import detect_streaks

        found = detect_streaks(fs, mask, device=d)
        return np.array([[s.frame, s.x0, s.y0, s.x1, s.y1, s.peak] for s in found] or [[0.0]],
                        np.float64)

    jobs.append(("meteors", meteors))
    if trails_only:
        import cv2

        from lumora.multi.startrail import star_trails

        # Known motion isolates the blend from CPU star registration and file I/O.
        step = cv2.getRotationMatrix2D((w / 2, h / 2), 0.05, 1).astype(np.float32)
        warps = [step] * (frames - 1)

        def trails(d, gap):
            return star_trails(fs, warps, mask, device=d, gap_steps=gap, fade=0.4)["composite"]

        jobs = [("startrail_lighten", lambda d: trails(d, 0)),
                ("startrail_gap", lambda d: trails(d, 1))]
    for name, fn in jobs:
        cpu_s, cpu_out = _time(lambda fn=fn: fn("cpu"), repeats)
        gpu_s, gpu_out = _time(lambda fn=fn: fn(dev), repeats)
        diff = np.abs(gpu_out - cpu_out)
        row = {"op": name, "cpu_s": round(cpu_s, 4), "gpu_s": round(gpu_s, 4),
               "speedup": round(cpu_s / gpu_s, 2) if gpu_s else None,
               "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}
        rows.append(row)
        if progress:
            progress(f"{name:<11} cpu {cpu_s:8.3f} s  {dev} {gpu_s:8.3f} s  "
                     f"x{row['speedup']:<6} max|diff| {row['max_abs_diff']:.2e}")
    return {"size": size, "megapixels": round(w * h / 1e6, 2), "frames": frames,
            "frame_dtype": "float16" if half else "float32",
            "env": environment(dev), "results": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--size", default="24mp", choices=sorted(SIZES))
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--device", default="auto", help="cuda, mps, auto, ...")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--half", action="store_true", help="hold frames as float16")
    ap.add_argument("--trails-only", action="store_true", help="only benchmark star trails")
    ap.add_argument("--out", type=Path, default=None, help="write results JSON here")
    a = ap.parse_args(argv)
    rep = run(a.size, a.frames, a.device, a.repeats, progress=lambda s: print(s, flush=True),
              half=a.half,
              trails_only=a.trails_only)
    text = json.dumps(rep, indent=1)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
