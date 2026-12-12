"""Golden-image regression tests for deterministic pipelines.

Each test renders a fixed synthetic input with fixed parameters and compares to the stored
golden. When an intentional algorithm change alters output, regenerate with
`pytest --update-golden -k <name>`, look at the new image, and commit it with the change.
"""

import numpy as np

from lumora.core.params import ColorParams, EditParams, FilmParams, ToneParams
from lumora.multi.hdr import fuse
from lumora.single.film import apply_film
from lumora.single.gradient import remove_gradient
from lumora.single.render import render
from tests.golden.harness import Tolerance, assert_golden, compare
from tests.synthetic import color_checker, gradient_sky_scene, gray_ramp, star_field


def test_harness_detects_change():
    a = gradient_sky_scene()
    assert compare(a, a).max_abs == 0
    assert not compare(a, a * 1.1).within(Tolerance())


def test_golden_render_tone_curve():
    p = EditParams(tone=ToneParams(exposure_ev=0.5, contrast=0.3, highlights=-0.4, shadows=0.3))
    assert_golden("render_tone_curve", render(gray_ramp(), p))


def test_golden_render_color():
    p = EditParams(color=ColorParams(temperature_shift=0.3, tint_shift=-0.1, saturation=0.2,
                                     vibrance=0.3))
    assert_golden("render_color", render(color_checker(), p))


def test_golden_film_no_grain():
    out = apply_film(color_checker(), FilmParams(stock="warm-negative", halation=0.0))
    assert_golden("film_warm_negative", out)


def test_golden_gradient_removal():
    h, w = 64, 96
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    img = star_field(h, w, n=20) + 0.15 * x
    assert_golden("gradient_removal", remove_gradient(img))


def test_golden_hdr_fuse():
    scene = gradient_sky_scene()
    frames = [scene * 0.25, scene, np.clip(scene * 4, 0, 1)]
    # OpenCV builds differ slightly across platforms; looser tolerance for this one.
    assert_golden("hdr_fuse", fuse(frames, align=False),
                  Tolerance(max_abs=3e-2, mean_abs=4e-3, min_psnr_db=40))
