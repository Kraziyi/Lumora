"""Optional ONNX Runtime backends, independent of the installed torch build."""

from __future__ import annotations

import logging
import platform
import sys
from contextlib import redirect_stdout
from pathlib import Path

from lumora.accel.device import requested_device

_CPU = "CPUExecutionProvider"
_CUDA = "CUDAExecutionProvider"
_COREML = "CoreMLExecutionProvider"
_DML = "DmlExecutionProvider"
_log = logging.getLogger(__name__)


def available_providers() -> list[str]:
    """Report compiled providers, not a guarantee their drivers can load."""
    try:
        import onnxruntime as ort

        return ort.get_available_providers()
    except (ImportError, OSError, RuntimeError):
        return []


def session(path: Path | str, device: str | None = None):
    """Use the requested provider, allowing CPU execution for unsupported operators."""
    import onnxruntime as ort

    name = requested_device(device)
    providers = available_providers()
    if name == "auto":
        choices = {"Darwin": [_COREML], "Windows": [_CUDA, _DML]}.get(platform.system(), [_CUDA])
        preferred = next((p for p in choices if p in providers), None)
    else:
        preferred = {"cuda": _CUDA, "mps": _COREML, "xpu": _DML}.get(name)

    if preferred in providers:
        kwargs = {}
        if preferred == _DML:
            options = ort.SessionOptions()
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            kwargs["sess_options"] = options
        try:
            if preferred == _CUDA and hasattr(ort, "preload_dlls"):
                # ORT prints loader diagnostics even on success. Keep CLI JSON clean.
                with redirect_stdout(sys.stderr):
                    ort.preload_dlls()
            result = ort.InferenceSession(str(path), providers=[preferred, _CPU], **kwargs)
        except Exception as exc:
            # ORT exception types vary by backend. A bad model will also fail on CPU.
            _log.warning("%s failed (%s), using CPU", preferred, type(exc).__name__)
        else:
            if preferred not in result.get_providers():
                _log.warning("%s did not load, using CPU", preferred)
            return result
    elif preferred:
        _log.warning("%s unavailable, using CPU", preferred)
    return ort.InferenceSession(str(path), providers=[_CPU])
