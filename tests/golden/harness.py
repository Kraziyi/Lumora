"""Golden-image regression harness.

Usage in a test:

    from tests.golden.harness import assert_golden

    def test_render_golden(golden_scene):
        out = render(golden_scene, params)
        assert_golden("render_warm_contrast", out)

Goldens are stored as compressed float16 arrays in tests/golden/data/<name>.npz (small,
diffable in size, platform-independent). Create or refresh them with:

    pytest --update-golden            # all goldens
    pytest -k render --update-golden  # a subset

Comparison is tolerance-based so the same golden passes on macOS, Windows and Linux and on
CPU vs. accelerator backends: max abs error, mean abs error and PSNR must all be within limits.
On failure, a side-by-side PNG (expected | actual | 10x diff) is written to
tests/golden/_failures/ (git-ignored) for visual inspection, and CI uploads it as an artifact.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"
FAIL_DIR = Path(__file__).parent / "_failures"

_UPDATE = {"enabled": False}


def set_update_mode(enabled: bool) -> None:
    _UPDATE["enabled"] = enabled or os.environ.get("LUMORA_UPDATE_GOLDEN") == "1"


@dataclass(frozen=True)
class Tolerance:
    max_abs: float = 2e-2  # worst single pixel/channel, linear units
    mean_abs: float = 2e-3
    min_psnr_db: float = 45.0


DEFAULT_TOL = Tolerance()


@dataclass
class Comparison:
    max_abs: float
    mean_abs: float
    psnr_db: float

    def within(self, tol: Tolerance) -> bool:
        return (self.max_abs <= tol.max_abs and self.mean_abs <= tol.mean_abs
                and self.psnr_db >= tol.min_psnr_db)


def compare(expected: np.ndarray, actual: np.ndarray, peak: float = 1.0) -> Comparison:
    if expected.shape != actual.shape:
        raise AssertionError(f"shape mismatch: golden {expected.shape} vs actual {actual.shape}")
    diff = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
    mse = float((diff**2).mean())
    psnr = float("inf") if mse == 0 else 10 * np.log10(peak * peak / mse)
    return Comparison(float(diff.max()), float(diff.mean()), psnr)


def _path(name: str) -> Path:
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"golden name must be [A-Za-z0-9_-]: {name!r}")
    return DATA_DIR / f"{name}.npz"


def _save(name: str, arr: np.ndarray) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_path(name), image=arr.astype(np.float16))


def _load(name: str) -> np.ndarray:
    with np.load(_path(name)) as z:
        return z["image"].astype(np.float32)


def _to8(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, 0, 1)
    a = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    return (a * 255 + 0.5).astype(np.uint8)


def _write_failure(name: str, expected: np.ndarray, actual: np.ndarray) -> Path:
    import cv2

    FAIL_DIR.mkdir(parents=True, exist_ok=True)
    diff = np.clip(np.abs(expected - actual) * 10, 0, 1)
    strip = np.concatenate([_to8(expected), _to8(actual), _to8(diff)], axis=1)
    if strip.ndim == 3 and strip.shape[2] == 3:
        strip = cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)
    out = FAIL_DIR / f"{name}.png"
    cv2.imwrite(str(out), strip)
    return out


def assert_golden(name: str, actual: np.ndarray, tol: Tolerance = DEFAULT_TOL) -> None:
    """Compare `actual` (float, linear) with the stored golden, or store it in update mode."""
    actual = np.asarray(actual, dtype=np.float32)
    if not np.isfinite(actual).all():
        raise AssertionError(f"{name}: output contains NaN/inf")
    path = _path(name)
    if _UPDATE["enabled"]:
        _save(name, actual)
        return
    if not path.exists():
        raise AssertionError(
            f"golden {path.name} missing; run `pytest --update-golden -k {name}` and review it")
    expected = _load(name)
    # float16 storage adds up to ~5e-4 quantisation error at 1.0; tolerances cover it.
    res = compare(expected, actual)
    if not res.within(tol):
        png = _write_failure(name, expected, actual)
        raise AssertionError(
            f"{name}: max_abs={res.max_abs:.4g} (<= {tol.max_abs}), "
            f"mean_abs={res.mean_abs:.4g} (<= {tol.mean_abs}), "
            f"psnr={res.psnr_db:.1f} dB (>= {tol.min_psnr_db}); visual diff: {png}")
