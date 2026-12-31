import sys

import numpy as np
import pytest

from tests.golden.harness import set_update_mode
from tests.synthetic import gradient_sky_scene


def pytest_addoption(parser):
    parser.addoption("--update-golden", action="store_true",
                     help="write current outputs as new golden images")


def pytest_configure(config):
    set_update_mode(config.getoption("--update-golden"))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def scene():
    """Synthetic 96x128 linear scene: gradient sky over textured ground."""
    return gradient_sky_scene()


@pytest.fixture(autouse=True)
def _isolated_ai_config(tmp_path_factory, monkeypatch):
    """Tests never read the developer's own Lumora configuration, model chain or weights."""
    monkeypatch.setenv("LUMORA_CACHE", str(tmp_path_factory.getbasetemp() / "no-weights"))
    monkeypatch.setenv("LUMORA_CONFIG", str(tmp_path_factory.getbasetemp() / "no-config.toml"))
    monkeypatch.setenv("LUMORA_FILMS", str(tmp_path_factory.getbasetemp() / "no-films"))
    monkeypatch.delenv("LUMORA_GRADER", raising=False)
    monkeypatch.delenv("LUMORA_HOME", raising=False)
    # Nor the developer's downloaded model weights (face detector, segmenters): a cached
    # model changes what synthetic scenes give, so results differ from CI's.
    monkeypatch.setenv("LUMORA_CACHE", str(tmp_path_factory.getbasetemp() / "no-models"))
    # Exact CPU results unless a test asks for a device (the default is the GPU when present).
    monkeypatch.setenv("LUMORA_DEVICE", "cpu")


# ---- no silent skips in CI -------------------------------------------------------------
# With LUMORA_STRICT_SKIPS=1 (set in CI, where every extra but `ml` is installed) a test
# that skips because an optional dependency is missing fails the run instead: a test that
# never runs in CI protects nothing. Only the dependencies listed here may be missing.
ALLOWED_MISSING = ("torch", "torchvision", "transformers", "onnxruntime", "mlx")
if sys.version_info >= (3, 15):  # no wheels yet, see the `lens` extra in pyproject.toml
    ALLOWED_MISSING += ("lensfunpy",)
_strict_skips: list[str] = []


def pytest_runtest_logreport(report):
    import os

    if os.environ.get("LUMORA_STRICT_SKIPS") != "1" or not report.skipped:
        return
    if hasattr(report, "wasxfail"):
        return
    reason = str(report.longrepr[-1]) if isinstance(report.longrepr, tuple) else ""
    if not any(m in reason for m in ALLOWED_MISSING):
        _strict_skips.append(f"{report.nodeid}: {reason}")


def pytest_collectreport(report):
    pytest_runtest_logreport(report)


def pytest_sessionfinish(session, exitstatus):
    if _strict_skips:
        print("\nSkipped tests are not allowed in CI (LUMORA_STRICT_SKIPS=1):")
        for s in _strict_skips:
            print("  " + s)
        session.exitstatus = 1
