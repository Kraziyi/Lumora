"""Compare CPU and accelerator times, including host transfers."""

import argparse
import statistics
import time
import tracemalloc

import numpy as np

from benchmarks.speed import SIZES
from lumora.multi.panorama import Camera, PanoModel, render_panorama


def operations(image):
    h, w = image.shape[:2]
    width = round(w * .72)
    frames = [image[:, :width], image[:, -width:]]
    cams = []
    for angle in (-.21, .21):
        c, s = np.cos(angle), np.sin(angle)
        cams.append(Camera(focal=width, ppx=width / 2, ppy=h / 2, aspect=1.,
                           R=[[c, 0, s], [0, 1, 0], [-s, 0, c]]))
    model = PanoModel(work_scale=1., size=(h, width), kept=[0, 1], cameras=cams)
    return {
        "panorama_render": lambda d: render_panorama(frames, model, seams=False, device=d),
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
