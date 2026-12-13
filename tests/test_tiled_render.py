"""Tiled rendering: a large photo is rendered tile by tile (each with a halo for spatial
filters, global quantities from one analysis pass), so memory stays a small multiple of
the image whatever its size, and the result does not depend on the tile size."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from benchmarks.speed import OPS, synthetic_frame
from lumora.core.io import to_display
from lumora.core.params import EditParams
from lumora.single.render import render

EXTRA = {
    "mask_radial": {"local": [{"mask": {"components": [{"shape": {
        "type": "radial", "cx": 0.4, "cy": 0.6, "rx": 0.3, "ry": 0.2, "angle_deg": 20}}]},
        "tone": {"exposure_ev": 0.4}, "feather_px": 6}]},
    "mask_brush": {"local": [{"mask": {"components": [{"shape": {
        "type": "brush", "strokes": [{"points": [[0.1, 0.2], [0.6, 0.7]], "size": 0.05,
                                      "feather": 0.5}]}}]},
        "presence": {"clarity": 0.5}, "tone": {"exposure_ev": 0.3}}]},
    "mask_named": {"local": [{"mask": "sky", "tone": {"exposure_ev": -0.4}}]},
    "geometry_flip": {"geometry": {"rotate_deg": -3.5, "crop": [0.1, 0.0, 0.7, 0.9],
                                   "flip_h": True},
                      "effects": {"vignette": 0.3, "grain": 0.4, "grain_size": 2.0}},
}
CASES = {**OPS, **EXTRA}


def _masks(h: int, w: int) -> dict[str, np.ndarray]:
    sky = np.zeros((h // 4, w // 4), np.float32)  # AI masks come at preview size
    sky[: h // 8] = 1.0
    return {"sky": sky}


@pytest.mark.parametrize("op", sorted(CASES))
def test_tiles_match_one_tile(op):
    img = synthetic_frame(420, 300)
    p = EditParams.model_validate(CASES[op])
    masks = _masks(*img.shape[:2])
    whole = to_display(render(img, p, masks=masks, tile=0))
    tiled = to_display(render(img, p, masks=masks, tile=64))
    assert whole.shape == tiled.shape
    d = np.abs(whole - tiled)
    assert d.max() <= 2 / 255 and d.mean() <= 0.2 / 255, (op, d.max() * 255, d.mean() * 255)


@pytest.mark.parametrize("op", ["typical_landscape", "geometry_flip"])
def test_memory_stays_a_small_multiple_of_the_image(op, monkeypatch):
    import lumora.single.render as r

    # The analysis pass costs a fixed ~100 MB at its 1 MP default whatever the photo size;
    # shrink it so this 3 MP test measures what grows with the photo.
    monkeypatch.setattr(r, "ANALYSIS_PIXELS", 2.5e5)
    img = synthetic_frame(2000, 1500)
    p = EditParams.model_validate(CASES[op])
    tracemalloc.start()
    try:
        out = render(img, p, tile=256)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert out.shape[2] == 3
    # the output itself is 1x; everything else is per tile
    assert peak <= 2.5 * img.nbytes, f"peak {peak / img.nbytes:.1f}x the image"


def test_small_images_are_one_tile_by_default():
    img = synthetic_frame(160, 120)
    p = EditParams.model_validate(OPS["typical_landscape"])
    assert np.array_equal(render(img, p), render(img, p, tile=0))


def test_export_encodes_in_strips_with_the_same_values():
    from lumora.core.io import encode_display

    img = synthetic_frame(420, 300) * 1.5  # some values above 1 and out of gamut
    for dtype, scale in ((np.uint16, 65535.0), (np.uint8, 255.0)):
        whole = (to_display(img) * scale + 0.5).astype(dtype)
        assert np.array_equal(encode_display(img, dtype, rows=7), whole)


@pytest.mark.parametrize("suffix", [".tif", ".jpg"])
def test_export_memory(tmp_path, suffix):
    from lumora.core.io import write_preview, write_tiff16

    img = synthetic_frame(2000, 1500)
    tracemalloc.start()
    try:
        if suffix == ".tif":
            write_tiff16(img, tmp_path / "o.tif")
        else:
            write_preview(img, tmp_path / "o.jpg", max_side=2000, icc=True)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= 1.0 * img.nbytes, f"peak {peak / img.nbytes:.2f}x the image"
