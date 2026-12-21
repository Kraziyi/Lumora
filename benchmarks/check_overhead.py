"""Time the optional merge checks on identical 24 MP inputs, without file I/O."""

import argparse
import time
from statistics import median

import numpy as np

from lumora.ai.checks import capture_merge
from lumora.multi.focus import stack_pyramid
from lumora.multi.hdr import merge_radiance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    image = np.random.default_rng(2).random((4000, 6000, 3), dtype=np.float32) * .4
    frames = [image, image * .5, image * 2]
    for name, fn in {
        "hdr": lambda: merge_radiance(frames, [1., .5, 2.], align=False, deghost=True),
        "focus": lambda: stack_pyramid(frames, align=False),
    }.items():
        fn()
        times = [[], []]
        for i in range(args.repeats):
            for enabled in (i % 2, 1 - i % 2):
                start = time.perf_counter()
                if enabled:
                    with capture_merge() as report:
                        fn()
                    assert "alignment_residual_px" in report
                else:
                    fn()
                times[enabled].append(time.perf_counter() - start)
        base, checked = map(median, times)
        print(name, f"{base:.3f}s -> {checked:.3f}s ({checked / base - 1:+.1%})", flush=True)


if __name__ == "__main__":
    main()
