import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def scene(rng):
    """Synthetic 96x128 linear scene: gradient sky over textured ground."""
    h, w = 96, 128
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    sky = np.dstack([0.2 * (1 - y), 0.3 * (1 - y), 0.6 * (1 - y)]) * np.ones((1, w, 1))
    tex = rng.uniform(0.05, 0.4, (h, w, 1)).astype(np.float32)
    ground = np.repeat(tex, 3, axis=2) * np.array([0.8, 0.7, 0.5], np.float32)
    m = (y > 0.5).astype(np.float32)[..., None]
    return (sky * (1 - m) + ground * m).astype(np.float32)
