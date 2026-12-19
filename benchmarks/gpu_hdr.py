"""Compare CPU and accelerator times, including host transfers."""

import argparse
import statistics
import time
import tracemalloc

import numpy as np

from benchmarks.speed import SIZES
from lumora.multi.hdr import merge_radiance


def operations(image):
    times_s = [0.25, 1., 4.]
    frames = [(image * t).clip(0, 1) for t in times_s]
    return {
        "hdr_merge": lambda d: merge_radiance(frames, times_s, False, device=d),
        "hdr_deghost": lambda d: merge_radiance(frames, times_s, False, deghost=True,
                                                device=d),
    }


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    for size in ("preview", "24mp"):
        w, h = SIZES[size]
        image = np.random.default_rng(42).random((h, w, 3), dtype=np.float32)
        for name, fn in operations(image).items():
            for device in ("cpu", args.device):
                times = []
                for _ in range(args.repeats + 1):
                    start = time.perf_counter()
                    fn(device)
                    times.append(time.perf_counter() - start)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                tracemalloc.start()
                try:
                    fn(device)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                vram = torch.cuda.max_memory_allocated() if device == "cuda" else 0
                print(name, size, device, f"{statistics.median(times[1:]):.4f}s",
                      f"host={peak / 1e6:.1f}MB cuda={vram / 1e6:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
