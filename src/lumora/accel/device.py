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


# torch device types Lumora can run on; "torch-cpu" is the torch code on the CPU (parity checks)
KNOWN = ("cpu", "auto", "cuda", "mps", "xpu", "torch-cpu")


def _available(name: str) -> bool:
    """Whether torch is installed and can use device type `name`."""
    try:
        import torch
    except ImportError:
        return False
    if name == "torch-cpu":
        return True
    if name == "cuda":  # also AMD ROCm builds
        return torch.cuda.is_available()
    if name == "mps":
        return torch.backends.mps.is_available()
    if name == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    return False


def _source(requested: str | None) -> str:
    import os

    return "LUMORA_DEVICE" if requested is None and os.environ.get("LUMORA_DEVICE") else "device"


def requested_device(requested: str | None = None) -> str:
    """Resolve the shared device preference before checking backend availability."""
    import os

    name = requested if requested is not None else os.environ.get("LUMORA_DEVICE") or "auto"
    name = name.strip().lower()
    if name not in KNOWN:
        source = _source(requested)
        raise ValueError(f"unknown device {name!r} ({source}); use one of {', '.join(KNOWN)}")
    return name


def compute_device(requested: str | None = None) -> str:
    """The device for accelerated steps: `requested`, else LUMORA_DEVICE, else "auto".

    "auto" -> the GPU torch finds, or "cpu" without torch or a GPU. A named GPU that is
    not available raises ValueError instead of silently running on the CPU."""
    name = requested_device(requested)
    if name == "auto":
        return torch_device()
    if name != "cpu" and not _available(name):
        raise ValueError(f"{_source(requested)} asks for {name!r}, which is not available here: "
                         "install torch with that backend (lumora[ml]) or use 'cpu' / 'auto'")
    return name


def has_mlx() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def torch_version() -> str | None:
    """The installed PyTorch, None without one: then "cpu" says nothing about the GPU."""
    try:
        import torch
    except ImportError:
        return None
    return str(torch.__version__)


def describe() -> dict[str, str | bool | None]:
    try:
        default = compute_device()
    except ValueError as e:
        default = f"error: {e}"
    return {"platform": platform.platform(), "apple_silicon": is_apple_silicon(),
            "torch": torch_version(), "torch_device": torch_device(),
            "mlx": has_mlx(), "default_device": default}
