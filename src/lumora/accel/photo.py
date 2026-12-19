"""Device policy for photo operations benchmarked on CUDA."""

import os

from lumora.accel import device


def photo_device(requested: str | None) -> str:
    """Keep unmeasured backends opt-in. Explicit devices retain normal validation."""
    backend = device.compute_device(requested)
    choice = requested if requested is not None else os.getenv("LUMORA_DEVICE") or "auto"
    if choice.strip().lower() == "auto" and backend != "cuda":
        return "cpu"
    return backend
