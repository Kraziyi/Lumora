"""Per-image automatic tone (exposure, highlights, shadows, whites, blacks)."""

import numpy as np

from lumora.core.params import EditParams, ToneParams
from lumora.single.grading import auto_tone
from tests.synthetic import gradient_sky_scene, gray_ramp


def _scene(scale: float) -> np.ndarray:
    return (gradient_sky_scene() * scale).astype(np.float32)


def test_dark_image_gets_brighter_bright_image_darker():
    assert auto_tone(_scene(0.1)).tone.exposure_ev > 0.8
    assert auto_tone(_scene(4.0)).tone.exposure_ev < -0.8


def test_well_exposed_image_barely_changes():
    img = _scene(1.0)
    base = auto_tone(img).tone.exposure_ev
    # The scaled versions should land near the same rendered brightness: exposure tracks scale.
    assert abs(auto_tone(img * 2).tone.exposure_ev - (base - 1)) < 0.25
    assert abs(base) < 1.0


def test_exposure_is_bounded_for_night_scenes():
    night = np.full((64, 96, 3), 0.002, np.float32)
    night[::7, ::11] = 0.8  # stars
    ev = auto_tone(night).tone.exposure_ev
    assert 0 < ev <= 2.0  # brighten, but never turn night into day


def test_clipped_highlights_are_pulled_down():
    img = _scene(1.0)
    img[:20] = 3.0  # blown sky
    t = auto_tone(img).tone
    assert t.highlights < -0.2


def test_deep_shadows_are_lifted():
    img = _scene(1.0)
    img[60:] *= 0.02  # very dark foreground under a bright sky
    t = auto_tone(img).tone
    assert t.shadows > 0.2


def test_resolution_independent():
    import cv2


    img = _scene(0.3)
    small = cv2.resize(img, (32, 24), interpolation=cv2.INTER_AREA)
    a, b = auto_tone(img).tone, auto_tone(small).tone
    assert abs(a.exposure_ev - b.exposure_ev) < 0.15


def test_returns_only_tone_and_is_deterministic():
    img = gray_ramp()
    p1, p2 = auto_tone(img), auto_tone(img)
    assert p1 == p2
    assert p1.model_copy(update={"tone": ToneParams()}) == EditParams()


def test_cli_auto_flag(tmp_path):
    from typer.testing import CliRunner

    from lumora.cli import app
    from lumora.core.io import read_image, write_tiff16

    src = write_tiff16(_scene(0.1), tmp_path / "dark.tif")
    look = tmp_path / "look.json"
    look.write_text(EditParams().model_dump_json())
    out = tmp_path / "o.tif"
    res = CliRunner().invoke(app, ["edit", str(src), str(look), "--out", str(out), "--auto"])
    assert res.exit_code == 0, res.output
    assert read_image(out).data.mean() > 2 * read_image(src).data.mean()


def test_auto_tone_tool_registered():
    from lumora.agent.tools import REGISTRY

    assert "auto_tone" in REGISTRY
