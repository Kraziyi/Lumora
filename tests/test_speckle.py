"""Noise that speckles a range mask shows only at full size; it is measured there
(lumora.ai.speckle, issue #251)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from lumora.ai.checks import run_checks
from lumora.ai.session import EditSession
from lumora.ai.speckle import speckle_metrics
from lumora.core.color import srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import ColorParams, EditParams, LocalAdjustment, ToneParams
from lumora.masks.spec import ChannelMask, LuminanceRangeMask, MaskSpec, RadialGradientMask


def _wall(noise: float, h=900, w=1200) -> np.ndarray:
    """sRGB: a dim, slightly warm wall on the right, a neutral dark one on the left."""
    img = np.full((h, w, 3), 0.25, np.float32)
    img[:, w // 2:] = (0.272, 0.25, 0.243)
    rng = np.random.default_rng(3)
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 1).astype(np.float32)


def _windows(h=900, w=1200) -> np.ndarray:
    """A dark tower with small lit windows and leaves in front: fine detail, no noise."""
    img = np.full((h, w, 3), 0.12, np.float32)
    for y in range(40, 500, 14):
        for x in range(100, 1100, 12):
            if (x * 7 + y * 3) % 5 < 2:
                img[y:y + 6, x:x + 5] = (0.85, 0.65, 0.35)
    leaf = np.random.default_rng(1).random((h - 560, w)) > 0.5
    img[560:][leaf] = (0.35, 0.45, 0.2)
    return img


def _warm(smooth=0.0, **tone) -> LocalAdjustment:
    return LocalAdjustment(
        mask=MaskSpec.of(ChannelMask(channel="red", minus="blue", lo=0.03, feather=0.01),
                         smooth=smooth),
        tone=ToneParams(**(tone or {"exposure_ev": 0.8})), color=ColorParams(saturation=0.3))


def _measure(display, *local) -> dict:
    return speckle_metrics(srgb_to_work(srgb_to_linear(display)).astype(np.float32),
                           EditParams(local=list(local)))


def test_a_noisy_wall_at_the_limit_of_a_range_is_named_with_its_place():
    radial = LocalAdjustment(mask=MaskSpec.of(RadialGradientMask(
        cx=.5, cy=.5, rx=.3, ry=.3, feather=.5)), tone=ToneParams(exposure_ev=.3))
    m = _measure(_wall(0.012), radial, _warm())
    found = run_checks({"speckle": m})
    assert len(found) == 1 and "smooth" in found[0], m
    assert m["speckle_local"] == 1
    assert m["speckle_at"][0] > 0.5


def test_smooth_quiets_it():
    assert run_checks({"speckle": _measure(_wall(0.012), _warm(smooth=0.004))}) == []


def test_clean_photos_and_real_fine_detail_do_not_warn():
    assert run_checks({"speckle": _measure(_wall(0.0), _warm())}) == []
    lights = LocalAdjustment(mask=MaskSpec.of(LuminanceRangeMask(lo=.3, hi=1, feather=.05)),
                             tone=ToneParams(exposure_ev=.8))
    assert run_checks({"speckle": _measure(_windows(), lights)}) == []


def test_noise_far_from_the_limit_and_weak_edits_do_not_warn():
    far = LocalAdjustment(mask=MaskSpec.of(LuminanceRangeMask(lo=.7, hi=1, feather=.05)),
                          tone=ToneParams(exposure_ev=.8))
    assert run_checks({"speckle": _measure(_wall(0.012), far)}) == []
    assert run_checks({"speckle": _measure(_wall(0.012), LocalAdjustment(
        mask=_warm().mask, tone=ToneParams(exposure_ev=.05)))}) == []


def test_edits_without_a_range_cost_nothing():
    assert _measure(_wall(0.012), LocalAdjustment(mask="sky", tone=ToneParams(
        exposure_ev=1))) == {}


@pytest.mark.parametrize("smooth", [0.0, 0.004])
def test_the_session_reports_it(tmp_path, smooth):
    photo = tmp_path / "wall.png"
    cv2.imwrite(str(photo), (_wall(0.012)[..., ::-1] * 255).round().astype(np.uint8))
    s = EditSession.open(photo)
    n = s.add_node("user", EditParams(local=[_warm(smooth)]))
    said = [c for c in s.measure(n.id)["checks"] if "speck" in c]
    assert bool(said) is (smooth == 0.0)
