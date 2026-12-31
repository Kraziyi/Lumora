"""Night sequences held as float16 in memory (owner decision 2026-12-15).

Contract:
- `lumora.core.frames.load_compact(files)` decodes one file at a time and keeps each frame as
  an H x W x 3 float16 array, so a sequence takes half the memory of float32 Frames; it
  returns the arrays and the source paths and refuses frames of different sizes.
- Stacking (`combine`, `sky_mask_from_motion`, `stack_sky_and_ground`, `execute_astro`)
  accepts float16 frames and computes in float32; the result matches stacking the same
  frames in float32 to within float16 rounding.
- `stack_astro` loads its frames this way; its outputs are unchanged otherwise.
"""

import numpy as np
import pytest

from lumora.multi.astro_stack import combine, sky_mask_from_motion, stack_sky_and_ground
from tests.synthetic import night_sequence


def _f16(frames):
    return [f.astype(np.float16) for f in frames]


def test_load_compact_returns_float16_arrays_and_paths(tmp_path):
    from lumora.core.frames import load_compact, load_frames
    from lumora.core.io import write_linear_tiff

    frames, _ = night_sequence(n=3)
    files = [write_linear_tiff(f, tmp_path / f"n{i}.tif") for i, f in enumerate(frames)]
    data, paths = load_compact(files)
    assert [p.name for p in paths] == ["n0.tif", "n1.tif", "n2.tif"]
    ref = [f.data for f in load_frames(files)]
    for d, r in zip(data, ref, strict=True):
        assert d.dtype == np.float16 and d.shape == r.shape
        np.testing.assert_allclose(d.astype(np.float32), r, rtol=1e-3, atol=1e-6)


def test_load_compact_refuses_mixed_sizes(tmp_path):
    from lumora.core.frames import load_compact
    from lumora.core.io import write_linear_tiff

    a = write_linear_tiff(np.full((20, 30, 3), 0.1, np.float32), tmp_path / "a.tif")
    b = write_linear_tiff(np.full((20, 31, 3), 0.1, np.float32), tmp_path / "b.tif")
    with pytest.raises(ValueError):
        load_compact([a, b])


@pytest.mark.parametrize("method", ["sigma_clip", "median", "mean"])
def test_combine_float16_frames_matches_float32(method):
    frames, _ = night_sequence(n=7, noise=0.004)
    half = _f16(frames)
    exp = combine([f.astype(np.float32) for f in half], method)
    got = combine(half, method, strip_mb=0.05)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, exp)


def test_sky_mask_from_float16_frames():
    frames, _ = night_sequence(n=6)
    a = sky_mask_from_motion(frames)
    b = sky_mask_from_motion(_f16(frames))
    assert np.mean(np.abs(a - b)) < 0.01


def test_stack_sky_and_ground_from_float16_frames():
    frames, mask = night_sequence(n=6, noise=0.004)
    exp = stack_sky_and_ground(frames, mask, 2)
    got = stack_sky_and_ground(_f16(frames), mask, 2, strip_mb=0.02)
    for k in ("sky", "ground", "composite"):
        assert got[k].dtype == np.float32
        diff = np.abs(got[k] - exp[k])
        assert diff.mean() < 2e-5 and diff.max() < 5e-3, k


def test_float16_sequence_halves_resident_memory():
    frames, _ = night_sequence(n=4)
    assert sum(f.nbytes for f in _f16(frames)) * 2 == sum(f.nbytes for f in frames)


def test_stack_astro_tool_loads_compact_frames(tmp_path, monkeypatch):
    import lumora.core.frames as fr
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff

    frames, _ = night_sequence(n=4)
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    calls = []
    real = fr.load_compact
    monkeypatch.setattr(fr, "load_compact", lambda *a, **k: calls.append(a) or real(*a, **k))
    res = run_tool("stack_astro", {"files": files, "output_path": str(tmp_path / "s.tif")})
    assert calls and (tmp_path / "s.tif").exists() and res["decided_by"] == "rule"
