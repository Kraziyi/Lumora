"""Compare CPU and accelerator times, including host transfers."""

import argparse
import statistics
import time
import tracemalloc

import numpy as np

from benchmarks.speed import SIZES
from lumora.multi.align import align_affine
from lumora.multi.focus import stack_pyramid


def operations(image):
    frames = [image, np.roll(image, 1, 0), np.roll(image, 1, 1)]
    return {
        "focus_align": lambda d: align_affine(frames, device=d),
        "focus_stack": lambda d: stack_pyramid(frames, False, device=d),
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
