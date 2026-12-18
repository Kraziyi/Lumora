"""ONNX masks honour device overrides even without torch. Doctor is dependency-free."""

import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def runtime(monkeypatch):
    providers = ["CUDAExecutionProvider", "CoreMLExecutionProvider",
                 "DmlExecutionProvider", "CPUExecutionProvider"]

    def session(path, providers, **kwargs):
        return SimpleNamespace(get_providers=lambda: providers)

    ort = SimpleNamespace(get_available_providers=lambda: providers, InferenceSession=session,
                          SessionOptions=SimpleNamespace,
                          ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0))
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return ort


@pytest.mark.parametrize("system,device,expected", [
    ("Windows", "auto", "CUDA"), ("Darwin", "auto", "CoreML"),
    ("Linux", "cpu", "CPU"), ("Windows", "torch-cpu", "CPU"),
    ("Linux", "cuda", "CUDA"), ("Darwin", "mps", "CoreML"),
    ("Windows", "xpu", "Dml"),
])
def test_device(runtime, monkeypatch, system, device, expected):
    from lumora.accel import onnx

    monkeypatch.setenv("LUMORA_DEVICE", device)
    monkeypatch.setattr(onnx.platform, "system", lambda: system)
    session = onnx.session("mask.onnx")
    assert session.get_providers()[0] == expected + "ExecutionProvider"
    assert session.get_providers()[-1] == "CPUExecutionProvider"
    assert onnx.session("mask.onnx", "cpu").get_providers() == ["CPUExecutionProvider"]


@pytest.mark.parametrize("failure", ["missing", "raises", "silent"])
def test_cpu_fallback(runtime, monkeypatch, failure, caplog):
    from lumora.accel import onnx

    create = runtime.InferenceSession

    def session(path, providers, **kwargs):
        if len(providers) > 1 and failure == "raises":
            raise RuntimeError("driver unavailable")
        return create(path, ["CPUExecutionProvider"])

    runtime.InferenceSession = session
    if failure == "missing":
        runtime.get_available_providers = lambda: ["CPUExecutionProvider"]
    result = onnx.session("mask.onnx", "cuda")
    assert result.get_providers() == ["CPUExecutionProvider"]
    assert "CPU" in caplog.text


def test_doctor(runtime, monkeypatch, capsys):
    import json

    from lumora.cli import doctor

    doctor()
    info = json.loads(capsys.readouterr().out)
    assert info["onnx_providers"] == runtime.get_available_providers()
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    doctor()
    assert json.loads(capsys.readouterr().out)["onnx_providers"] == []


def test_windows_without_cuda(runtime, monkeypatch):
    from lumora.accel import onnx

    monkeypatch.setattr(onnx.platform, "system", lambda: "Windows")
    runtime.get_available_providers = lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert onnx.session("mask.onnx", "auto").get_providers() == runtime.get_available_providers()


def test_invalid_model_error_is_visible(runtime):
    from lumora.accel import onnx

    def broken(*args, **kwargs):
        raise RuntimeError("invalid model")

    runtime.InferenceSession = broken
    with pytest.raises(RuntimeError, match="invalid model"):
        onnx.session("bad.onnx", "cuda")


def test_depth_benchmark(monkeypatch):
    from benchmarks import speed
    from lumora.masks import models

    class Model:
        def __init__(self, device):
            assert device == "cuda"

        def ready(self):
            return True

        def predict(self, img):
            return {"depth": img[..., 0]}

        @property
        def providers(self):
            return ["CUDAExecutionProvider"]

    monkeypatch.setattr(models, "DepthAnythingV2Small", Model)
    monkeypatch.setitem(speed.SIZES, "tiny", (64, 48))
    rows = speed.run(["tiny"], ["onnx_depth"], {"tiny": 1}, device="cuda")
    assert rows[-1].op == "onnx_depth"
    assert rows[-1].provider == "CUDAExecutionProvider"


def test_preloaded_torch_does_not_pollute_cli_stdout(runtime, monkeypatch, capsys):
    from lumora.accel import onnx

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda="12.8")))
    runtime.preload_dlls = lambda: print("CUDA DLLs already loaded.")
    onnx.session("mask.onnx", "cuda")
    assert capsys.readouterr().out == ""


def test_native_mask_provider(tmp_path, monkeypatch):
    """Use a real provider on each equipped host and verify actual node execution."""
    import base64
    import json
    from pathlib import Path

    import numpy as np

    from lumora.accel.onnx import session

    ort = pytest.importorskip("onnxruntime")
    available = ort.get_available_providers()
    providers = {"CoreMLExecutionProvider": "mps", "DmlExecutionProvider": "xpu"}
    target = next((p for p in providers if p in available), None)
    if not target:
        pytest.skip("onnxruntime without CoreML or DirectML")
    # Static ONNX opset 17 graph, 64x64 float image -> 3x3 Gaussian Conv -> Sigmoid.
    # Inline deterministic test data avoids a build dependency on the ONNX compiler.
    model = tmp_path / "mask.onnx"
    model.write_bytes(base64.b64decode(
        "CAk6wQEKOQoBeAoBdxIBeiIEQ29udioVCgxrZXJuZWxfc2hhcGVAA0ADoAEHKhEKBHBhZHNAAUAB"
        "QAFAAaABBwoPCgF6EgF5IgdTaWdtb2lkEgRtYXNrKjMIAQgBCAMIAxABIiQAAIA9AAAAPgAAgD0A"
        "AAA+AACAPgAAAD4AAIA9AAAAPgAAgD1CAXdaGwoBeBIWChQIARIQCgIIAQoCCAEKAghACgIIQGIb"
        "CgF5EhYKFAgBEhAKAggBCgIIAQoCCEAKAghAQgQKABAR"))
    inputs = {"x": np.random.default_rng(8).standard_normal((1, 1, 64, 64), dtype=np.float32)}
    expected = session(model, "cpu").run(None, inputs)[0]
    create = ort.InferenceSession

    def profiled(*args, **kwargs):
        options = kwargs.setdefault("sess_options", ort.SessionOptions())
        options.enable_profiling = True
        options.profile_file_prefix = str(tmp_path / "provider")
        return create(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", profiled)
    runtime = session(model, providers[target])
    actual = runtime.run(None, inputs)[0]
    trace = json.loads(Path(runtime.end_profiling()).read_text(encoding="utf8"))
    assert target in {e.get("args", {}).get("provider") for e in trace}
    a, b = expected > .5, actual > .5
    assert (a & b).sum() / (a | b).sum() >= .99
    assert np.abs(actual - expected).mean() <= 1e-3
