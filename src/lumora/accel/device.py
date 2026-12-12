from __future__ import annotations

import platform


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def torch_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def has_mlx() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def describe() -> dict[str, str | bool]:
    return {"platform": platform.platform(), "apple_silicon": is_apple_silicon(),
            "torch_device": torch_device(), "mlx": has_mlx()}
