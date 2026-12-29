"""Default compute device (owner decision 2026-12-15: use the GPU by default when there is
one).

Contract:
- `lumora.accel.device.compute_device(requested)` resolves the device for accelerated
  steps: an explicit request wins, then the LUMORA_DEVICE environment variable, then
  "auto". "auto" is the GPU torch finds (CUDA, MPS) or "cpu" (the exact NumPy path) when
  torch or a GPU is missing. Asking for a GPU that is not there is an error, not a silent
  CPU fallback; unknown names are errors.
- Stacking with no `device` uses this default. `stack_astro` takes a `device` field and
  reports the device it used. `lumora doctor` shows the default.
"""

import sys

import numpy as np
import pytest

from lumora.accel import device as dv


@pytest.fixture
def no_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError


def test_auto_without_torch_is_cpu(no_torch, monkeypatch):
    monkeypatch.delenv("LUMORA_DEVICE", raising=False)
    assert dv.compute_device(None) == "cpu"
    assert dv.compute_device("auto") == "cpu"


def test_auto_picks_the_gpu_torch_finds(monkeypatch):
    monkeypatch.delenv("LUMORA_DEVICE", raising=False)
    monkeypatch.setattr(dv, "torch_device", lambda: "cuda")
    assert dv.compute_device(None) == "cuda"
    monkeypatch.setattr(dv, "torch_device", lambda: "cpu")
    assert dv.compute_device(None) == "cpu"


def test_environment_variable_and_explicit_request(monkeypatch):
    monkeypatch.setattr(dv, "torch_device", lambda: "cuda")
    monkeypatch.setenv("LUMORA_DEVICE", "cpu")
    assert dv.compute_device(None) == "cpu"
    monkeypatch.setattr(dv, "_available", lambda name: name == "cuda")
    assert dv.compute_device("cuda") == "cuda"  # an explicit request beats the variable


def test_missing_gpu_is_an_error(no_torch, monkeypatch):
    monkeypatch.setenv("LUMORA_DEVICE", "cuda")
    with pytest.raises(ValueError, match="LUMORA_DEVICE"):
        dv.compute_device(None)
    with pytest.raises(ValueError, match="mps"):
        dv.compute_device("mps")


def test_unknown_device_is_an_error():
    with pytest.raises(ValueError, match="unknown device"):
        dv.compute_device("gpu0")


def test_describe_shows_the_default(monkeypatch):
    monkeypatch.setenv("LUMORA_DEVICE", "cpu")
    assert dv.describe()["default_device"] == "cpu"


def test_describe_tells_a_missing_torch_from_a_missing_gpu(no_torch):
    d = dv.describe()
    assert d["torch"] is None and d["torch_device"] == "cpu"


def test_describe_names_the_installed_torch(monkeypatch):
    import sys
    from types import SimpleNamespace

    off = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        __version__="2.9.0", cuda=off, backends=SimpleNamespace(mps=off)))
    d = dv.describe()
    assert d["torch"] == "2.9.0" and d["torch_device"] == "cpu"


def test_stacking_uses_the_default_device(monkeypatch):
    from lumora.multi import astro_stack

    seen = []
    real = dv.compute_device
    monkeypatch.setattr(dv, "compute_device", lambda d=None: seen.append(d) or real(d))
    monkeypatch.setenv("LUMORA_DEVICE", "cpu")
    frames = [np.full((8, 6, 3), 0.1, np.float32) for _ in range(3)]
    astro_stack.combine(frames, "median")
    assert seen == [None]


def test_stack_astro_reports_and_accepts_a_device(tmp_path, monkeypatch):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import night_sequence

    frames, _ = night_sequence(n=4)
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    monkeypatch.setenv("LUMORA_DEVICE", "cpu")
    res = run_tool("stack_astro", {"files": files, "output_path": str(tmp_path / "a.tif")})
    assert res["device"] == "cpu"
    res = run_tool("stack_astro", {"files": files, "output_path": str(tmp_path / "b.tif"),
                                   "device": "cpu"})
    assert res["device"] == "cpu"
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="cuda"):  # before any frame is loaded
        run_tool("stack_astro", {"files": files, "output_path": str(tmp_path / "c.tif"),
                                 "device": "cuda"})
    assert not (tmp_path / "c.tif").exists()
