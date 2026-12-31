"""Render parity and 30-frame timelapse acceptance checks. No photos or network."""

import json
import os

import numpy as np
import pytest

from benchmarks.speed import OPS, synthetic_frame
from lumora.core.io import to_display
from lumora.core.params import EditParams
from lumora.single.render import render

pytest.importorskip("torch")
DEVICE = os.getenv("LUMORA_TEST_DEVICE", "torch-cpu")


def _bytes(x):
    return (to_display(x) * 255 + 0.5).astype(np.uint8)


@pytest.mark.parametrize("op", list(OPS))
def test_render_operation(op):
    img = synthetic_frame(256, 192)
    p = EditParams.model_validate(OPS[op])
    cpu = render(img, p, device="cpu")
    got = render(img, p, device=DEVICE)
    assert np.max(np.abs(got - cpu)) <= 1e-4
    assert np.all(_bytes(cpu) == _bytes(got), axis=-1).mean() >= 0.999


CAMERA = {"base": {"profile": "camera", "per_channel": 0.7, "calm": 0.1,
                   "shift": [(0.1 * i - 0.4, 0.05 * i - 0.2, 0.3 - 0.07 * i) for i in range(9)],
                   "curve": [(0, 0), (0.1, 0.06), (0.5, 0.6), (1, 1)],
                   "color": [(1.2, -0.1, -0.1), (-0.05, 1.1, -0.05), (0, -0.2, 1.2)]}}


@pytest.mark.parametrize("tone", [{}, {"exposure_ev": -1, "highlights": -0.8},
                                  {"exposure_ev": 0.8, "contrast": -0.4}])
@pytest.mark.parametrize("tile", [0, 128])
def test_camera_look_and_white(tone, tile):
    img = synthetic_frame(410, 305)
    img[:60, :80] = 1.0  # a burnt-out sun
    img[60:80, :80] = (0.95, 0.9, 0.25)  # its glow
    p = EditParams.model_validate({**CAMERA, "tone": tone})
    cpu = render(img, p, meta={"raw": True}, device="cpu")
    got = render(img, p, meta={"raw": True}, tile=tile, device=DEVICE)
    np.testing.assert_allclose(got, cpu, atol=1e-4, rtol=0)


def test_tiled_render():
    img = synthetic_frame(410, 305)
    p = EditParams.model_validate({**OPS["tone"], **OPS["color"], **OPS["mask_linear"]})
    full = render(img, p, tile=0, device=DEVICE)
    tiled = render(img, p, tile=128, device=DEVICE)
    np.testing.assert_allclose(tiled, full, atol=1e-5, rtol=0)


def test_a_smoothed_range_mask():
    """Masks are made on the CPU: the local edit must land on the same pixels."""
    img = synthetic_frame(410, 305)
    shape = {"type": "channel", "channel": "red", "minus": "blue", "lo": 0.02, "feather": 0.01}
    p = EditParams.model_validate({"local": [{
        "mask": {"components": [{"shape": shape}], "smooth": 0.004},
        "tone": {"exposure_ev": 1}}]})
    cpu = render(img, p, device="cpu")
    assert np.abs(cpu - render(img, EditParams(), device="cpu")).max() > 0.01
    for tile in (0, 128):
        got = render(img, p, tile=tile, device=DEVICE)
        np.testing.assert_allclose(got, cpu, atol=1e-4, rtol=0)


def test_timelapse_sequence():
    from lumora.timelapse.deflicker import deflicker_gains
    from lumora.timelapse.keyframes import Keyframe, propagate
    from lumora.timelapse.stabilise import shift_frame

    img = synthetic_frame(123, 81)
    fs = [img * np.float32(1 + 0.1 * np.sin(i)) for i in range(30)]
    keys = [Keyframe(0, EditParams.model_validate(OPS["tone"])),
            Keyframe(29, EditParams.model_validate(OPS["color"]))]
    for mask in [None, img[..., 1] > 0.25]:
        cpu = deflicker_gains(fs, mask=mask, device="cpu")
        gpu = deflicker_gains(fs, mask=mask, device=DEVICE)
        np.testing.assert_allclose(gpu, cpu, atol=1e-5, rtol=0)
    for i, p in enumerate(propagate(keys, 30)):
        cpu_p = p.model_copy(update={"tone": p.tone.model_copy(update={"exposure_ev": cpu[i]})})
        gpu_p = p.model_copy(update={"tone": p.tone.model_copy(update={"exposure_ev": gpu[i]})})
        shift = (1.72 * np.sin(i), -2.6 * np.cos(i))
        ref = shift_frame(fs[i], shift, device="cpu")
        actual = shift_frame(fs[i], shift, device=DEVICE)
        np.testing.assert_allclose(actual, ref, atol=1e-5, rtol=0)
        result = render(fs[i], gpu_p, shift=shift, device=DEVICE)
        np.testing.assert_allclose(result, render(actual, gpu_p, device=DEVICE), atol=1e-4, rtol=0)
        np.testing.assert_allclose(result, render(ref, cpu_p, device="cpu"), atol=1e-4, rtol=0)


@pytest.mark.parametrize("op", ["film", "sharpen", "typical_landscape", "noise_reduction",
                                "texture", "geometry", "grading", "hsl"])
def test_tile_boundaries(op):
    img = synthetic_frame(510, 384)
    p = EditParams.model_validate(OPS[op])
    full = render(img, p, tile=0, device=DEVICE)
    tiled = render(img, p, tile=192, device=DEVICE)
    np.testing.assert_allclose(tiled, full, atol=1e-5, rtol=0)


def test_editing_goldens():
    from tests.golden.harness import assert_golden
    from tests.test_golden import _editing_cases

    for name, (img, params, meta) in _editing_cases().items():
        assert_golden(name, render(img, params, meta=meta, device=DEVICE))


def test_lut(tmp_path):
    from lumora.single.lut import LUT3D, write_cube

    cube = LUT3D.identity(9)
    cube.table = cube.table ** 1.1
    path = tmp_path / "test.cube"
    write_cube(cube, path)
    img = synthetic_frame(192, 128)
    p = EditParams.model_validate({"film": {"lut": str(path)}})
    np.testing.assert_allclose(render(img, p, device=DEVICE), render(img, p, device="cpu"),
                               atol=1e-4, rtol=0)


@pytest.mark.parametrize("stock", ["rvp", "rdp"])
def test_slide_film(stock):
    img = synthetic_frame(192, 128)
    p = EditParams.model_validate({"film": {"stock": stock, "grain": 0.5, "halation": 0.5}})
    np.testing.assert_allclose(render(img, p, device=DEVICE), render(img, p, device="cpu"),
                               atol=1e-4, rtol=0)


def test_timelapse_benchmark(monkeypatch):
    from benchmarks import speed

    monkeypatch.setitem(speed.SIZES, "tiny", (96, 64))
    rows = speed.run(["tiny"], ["timelapse"], {"tiny": 1}, stack_frames=3, device=DEVICE)
    assert rows[-1].op == "timelapse"
    assert rows[-1].fps > 0


def test_batch_and_timelapse_files(tmp_path, monkeypatch):
    import cv2

    from lumora.accel.render_context import RenderContext
    from lumora.agent.tools import run_tool
    from lumora.ai.session import EditSession
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import timelapse_sequence

    frames, ev, _ = timelapse_sequence(n=12)
    files = [str(write_linear_tiff(f, tmp_path / f"seq{i}.tif")) for i, f in enumerate(frames)]
    EditSession.open(files[0]).tweak({"tone.contrast": 0.1}, lock=False)
    EditSession.open(files[-1]).tweak({"color.vibrance": 0.3}, lock=False)
    created = []
    init = RenderContext.__init__

    def track(self, device=None):
        init(self, device)
        created.append(self.device)

    monkeypatch.setattr(RenderContext, "__init__", track)
    for d in ["cpu", DEVICE]:
        dest = tmp_path / d
        created.clear()
        res = run_tool("edit_export_many", {"files": [files[0], files[-1]],
                                            "device": d, "format": "png",
                                            "output_dir": str(dest)})
        assert not res["failed"] and len(res["exported"]) == 2
        assert created == [d]
        created.clear()
        res = run_tool("render_timelapse", {
            "files": files, "exposures_ev": list(ev), "output_dir": str(dest),
            "format": "tif", "preview": None, "device": d,
            "plan": {"keyframes": [0, 11], "stabilise": True}})
        assert res["device"] == d and res["frames"] == len(frames)
        assert created == [d]
    checks = [json.loads((tmp_path / d / "exposure_check.json").read_text(encoding="utf-8"))
              for d in ("cpu", DEVICE)]
    for curve in checks[0]:
        np.testing.assert_allclose(checks[1][curve], checks[0][curve], atol=1e-3)
    paths = [p for p in (tmp_path / "cpu").glob("*.*") if p.suffix in (".png", ".tif")]
    assert len(paths) == 14
    for path in paths:
        ref = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        got = cv2.imread(str(tmp_path / DEVICE / path.name), cv2.IMREAD_UNCHANGED)
        assert ref.shape == got.shape
        assert np.max(np.abs(got.astype(float) - ref)) <= (1 if ref.dtype == np.uint8 else 10)


def test_calibration_stage():
    from lumora.accel.render_context import context

    p = EditParams.model_validate({"calibration": {"red_hue": .3, "blue_saturation": -.2}})
    img = synthetic_frame(293, 217)
    assert context(DEVICE).backend.early(img, p, None) is not None
    np.testing.assert_allclose(render(img, p, device=DEVICE), render(img, p, device="cpu"),
                               atol=1e-4, rtol=0)


def test_shift_stage():
    from lumora.timelapse.stabilise import shift_frame

    img = synthetic_frame(291, 199)
    delta = (3.23, -2.6)
    p = EditParams.model_validate({"tone": {"exposure_ev": .3}})
    expected = render(shift_frame(img, delta, device="cpu"), p, device="cpu")
    got = render(img, p, device=DEVICE, shift=delta, tile=128)
    np.testing.assert_allclose(got, expected, atol=1e-4, rtol=0)


def test_hue_boundaries_match_reference():
    from lumora.accel.render_context import context
    from lumora.single.color import apply_hsl

    p = EditParams.model_validate(OPS["hsl"]).hsl
    img = np.random.default_rng(382).random((223, 373, 3), dtype=np.float32)
    actual = context(DEVICE).backend.hsl(img, p)
    np.testing.assert_allclose(actual, apply_hsl(img, p), atol=1e-4, rtol=0)


def test_film_with_grain_and_softness():
    img = synthetic_frame(192, 128)
    p = EditParams.model_validate({"film": {"stock": "warm-negative", "grain": 0.8,
                                            "softness": 1.0, "halation": 0.5}})
    np.testing.assert_allclose(render(img, p, device=DEVICE), render(img, p, device="cpu"),
                               atol=1e-4, rtol=0)
