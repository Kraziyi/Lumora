"""9476 (2026 batch): yi wants the man's mole by the eye kept. Heals leave a kept mole
alone, but the skin steps (refine, pores, dodge and burn, colour evening) faded it from
44 to 37 levels; the final kept it only because the Mac cut it out of its own mask.
retouch.keep_marks names marks the skin steps leave as they are."""

import numpy as np

from lumora.core.color import luminance
from lumora.core.params import EditParams, RetouchParams
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.render import render
from tests.synthetic import portrait_scene

N = 512


def _scene():
    img, truth = portrait_scene(N, N)
    lm = truth["landmarks"]
    mx, my = lm["eye_left"][0], lm["eye_left"][1] + 0.06  # on the cheek below the eye
    yy, xx = (np.mgrid[0:N, 0:N] + 0.5) / N
    mole = np.exp(-((xx - mx) ** 2 + (yy - my) ** 2) / (2 * (2.5 / N) ** 2))
    img = (img * np.exp(-0.8 * mole)[..., None]).astype(np.float32)
    return img, portrait_masks(img, [Face.from_landmarks(lm)]), (mx, my), (xx, yy)


def _depth(out, at, grid):
    (mx, my), (xx, yy) = at, grid
    d = np.hypot(xx - mx, yy - my) * N
    y = np.log2(np.maximum(luminance(out), 1e-6))
    return float(np.median(y[(d > 6) & (d < 10)]) - y[d < 1.5].mean())


STEPS = dict(skin_refine=1.0, pore_refine=1.0, micro_dodge_burn=0.6, skin_color_evening=0.8)


def test_a_kept_mark_is_left_by_the_skin_steps():
    img, masks, at, grid = _scene()
    before = _depth(render(img, EditParams(), masks=masks), at, grid)
    faded = _depth(render(img, EditParams(retouch=RetouchParams(**STEPS)), masks=masks),
                   at, grid)
    kept = _depth(render(img, EditParams(retouch=RetouchParams(
        **STEPS, keep_marks=[(at[0], at[1], 4 / N)])), masks=masks), at, grid)
    assert faded < 0.9 * before  # the steps do fade it
    assert kept > 0.97 * before


def test_no_kept_marks_is_identity():
    img, masks, _, _ = _scene()
    p = EditParams(retouch=RetouchParams(**STEPS))
    assert RetouchParams().keep_marks == []
    np.testing.assert_array_equal(
        render(img, p, masks=masks),
        render(img, p.model_copy(update={"retouch": p.retouch.model_copy(
            update={"keep_marks": []})}), masks=masks))
