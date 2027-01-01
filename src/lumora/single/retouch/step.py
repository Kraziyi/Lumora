"""What a retouch step tells the renderer about itself."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lumora.core.params import RetouchParams

Masks = dict[str, np.ndarray] | None


@dataclass(frozen=True)
class RetouchStep:
    """One step of the portrait retouch. The renderer knows nothing else about it."""

    strengths: tuple[str, ...]
    """Fields of `RetouchParams` that switch it on (0 or empty: off)."""
    needs: tuple[str, ...]
    """Masks without which it does nothing."""
    apply: Callable[[np.ndarray, Masks, RetouchParams], np.ndarray]
    """Returns the picture itself when the step is off."""
    options: tuple[str, ...] = ()
    """Fields of `RetouchParams` that only steer it."""
    halo: Callable[[RetouchParams, Masks, int, int], float] | None = None
    """Pixels round a tile it reads, for a photo of height and width; None: none."""
    field: str | None = None
    """What it measures once on the whole photo, so that all tiles agree (`Region.fields`)."""
    field_for: str | None = None
    """The one strength that needs the field; None: any of them."""

    def on(self, r: RetouchParams) -> bool:
        return any(_set(getattr(r, k)) for k in self.strengths)

    def measures(self, r: RetouchParams) -> bool:
        """Whether it needs its field for `r`."""
        if self.field is None:
            return False
        return _set(getattr(r, self.field_for)) if self.field_for else self.on(r)


def _set(v) -> bool:
    return bool(v) if isinstance(v, list) else v > 0
