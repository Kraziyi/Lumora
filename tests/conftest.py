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
    """Tests never read the developer's own Lumora configuration or model chain."""
    monkeypatch.setenv("LUMORA_CONFIG", str(tmp_path_factory.getbasetemp() / "no-config.toml"))
    monkeypatch.delenv("LUMORA_GRADER", raising=False)
    monkeypatch.delenv("LUMORA_HOME", raising=False)
