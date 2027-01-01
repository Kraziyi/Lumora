"""Portrait retouching: one file per step, run in the order of the two lists below.

Every step changes light and colour on the portrait masks, never shape. A step's file holds
all the renderer has to know: how the step works, the masks it needs, how far round a tile
it looks, what it measures once on the whole photo, and the function itself. Its parameters,
which an AI sets, are described in `RetouchParams` (lumora.core.params).

To add a step: write its file with a `STEP`, put it in a list, add its parameters to
`RetouchParams`, test it, and tell the guide (lumora/playbooks) when to use it. The renderer
needs no change.

`skin_rebuild.py` is no step of these lists: it repairs marked areas of the photo itself,
before any correction, like a heal.
"""

from __future__ import annotations

import numpy as np

from lumora.core.params import RetouchParams
from lumora.single.retouch import (
    colour_evening,
    dodge_burn,
    eyes,
    pore_refine,
    shine,
    skin_refine,
    smile_lines,
    teeth,
    under_eye,
)
from lumora.single.retouch.step import Masks, RetouchStep

BEFORE_LOCAL = (colour_evening.STEP, under_eye.STEP, smile_lines.STEP)
"""Before the local adjustments, which then see the evened skin."""
AFTER_LOCAL = (skin_refine.STEP, pore_refine.STEP, dodge_burn.STEP, shine.SHINE, shine.ROLLOFF,
               eyes.SCLERA, teeth.STEP, eyes.IRIS)
STEPS = BEFORE_LOCAL + AFTER_LOCAL


def run(steps: tuple[RetouchStep, ...], img: np.ndarray, masks: Masks,
        r: RetouchParams) -> np.ndarray:
    for s in steps:
        img = s.apply(img, masks, r)
    return img


def halo(r: RetouchParams, masks: Masks, h: int, w: int) -> float:
    """Pixels round a tile the steps that are on read, one after the other."""
    return sum(s.halo(r, masks, h, w) for s in STEPS if s.halo and s.on(r))


def measures(r: RetouchParams) -> bool:
    """Whether a step needs a look at the whole photo first."""
    return any(s.measures(r) for s in STEPS)


def fields(r: RetouchParams, masks: Masks) -> set[str]:
    """What the steps measure on the whole photo."""
    return {s.field for s in STEPS if s.measures(r) and set(s.needs) <= set(masks or {})}
