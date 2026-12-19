"""Shared device selection for previews, batch export and timelapse frames."""

from __future__ import annotations

import os

from lumora.accel.device import compute_device


class RenderContext:
    """One resolved device and bounded lookup caches for a sequence of edits."""

    def __init__(self, device: str | None = None):
        name = device if device is not None else os.getenv("LUMORA_DEVICE") or "auto"
        self.auto = name.strip().lower() == "auto"
        self.device = compute_device(device)
        self.backend = None
        if self.device != "cpu" and (not self.auto or self.device == "cuda"):
            from lumora.accel.render import TorchRender

            self.backend = TorchRender(self.device, self.auto)


def context(device: str | RenderContext | None) -> RenderContext:
    return device if isinstance(device, RenderContext) else RenderContext(device)
