"""Compare CPU and accelerator times, including host transfers."""

import argparse
import statistics
import time
import tracemalloc

import numpy as np

from benchmarks.speed import SIZES
from lumora.single.background import remove_background
from lumora.single.emission import enhance_emission
from lumora.single.glow import soft_star_glow
from lumora.single.gradient import remove_sky_gradient


def operations(image):
    stars = np.zeros_like(image)
    stars[::31, ::29] = image[::31, ::29]
    return {
        "soft_star_glow": lambda d: soft_star_glow(stars, glow_strength=.5,
                                                   small_star_fade=.35, device=d),
        "sky_gradient": lambda d: remove_sky_gradient(image, device=d),
        "sky_background": lambda d: remove_background(image, device=d),
        "emission": lambda d: enhance_emission(image, 4., device=d),
    }


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--op")
    args = parser.parse_args()
    for size in ("preview", "24mp"):
        w, h = SIZES[size]
        image = np.random.default_rng(42).random((h, w, 3), dtype=np.float32)
        for name, fn in operations(image).items():
            if args.op and args.op != name:
                continue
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
