"""Grading and framing a bird (issue #121)."""

import cv2
import numpy as np
import pytest

from lumora.ai.framing import FRAMING_TASK, FramingRequest
from lumora.ai.prompts import user_text
from lumora.ai.request import build_request
from lumora.core.color import rgb_to_lab
from lumora.core.io import to_display
from lumora.core.params import (
    ColorParams,
    EditParams,
    GeometryParams,
    LocalAdjustment,
    ProtectParams,
    ToneParams,
)
from lumora.single.feathers import GREY, MAX_HUE_DEG
from lumora.single.render import render
from tests.synthetic import bird_scene
from tests.test_bird_detail import _masks

FEATHERS = EditParams(protect=ProtectParams(feathers=1.0))


@pytest.fixture(scope="module")
def bird():
    img, truth = bird_scene()
    return img, _masks(truth), truth


def _with(*local, **kw):
    return FEATHERS.model_copy(update={"local": list(local), **kw})


def test_background_desaturation_leaves_the_bird(bird):
    img, masks, truth = bird
    adj = LocalAdjustment(mask="background", color=ColorParams(saturation=-0.6))
    a = to_display(render(img, _with(), masks))
    b = to_display(render(img, _with(adj), masks))
    assert np.abs(a - b)[truth["bird"] > 0.99].max() <= 1 / 255
    assert np.abs(a - b)[truth["bird"] == 0].mean() > 0.005


@pytest.mark.parametrize("params", [
    {"color": ColorParams(temperature_shift=-0.9)},
    {"color": ColorParams(tint_shift=0.8)}])
def test_feather_hue_stays_within_the_limit(bird, params):
    img, masks, truth = bird
    lab0 = rgb_to_lab(render(img, EditParams(), masks))
    on = (truth["body"] > 0.99) & (np.hypot(lab0[..., 1], lab0[..., 2]) > 2 * GREY)

    def hue(p):
        lab = rgb_to_lab(render(img, p, masks))[on]
        return np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))

    def turn(p):  # of nearly every feather, not of their mean
        return np.percentile(abs((hue(p) - hue(EditParams()) + 180) % 360 - 180), 99)

    assert turn(EditParams(**params)) > MAX_HUE_DEG + 2  # what the look alone would do
    assert turn(_with(**params)) <= MAX_HUE_DEG + 1
    local = _with(LocalAdjustment(mask="bird", **params))
    assert turn(local) <= MAX_HUE_DEG + 1


def test_grey_feathers_are_not_tinted(bird):
    img, masks, truth = bird
    grey = np.where(truth["bird"][..., None] > 0, img.mean(2, keepdims=True), img)
    p = {"color": ColorParams(temperature_shift=0.8)}
    on = truth["body"] > 0.99

    def chroma(q):
        lab = rgb_to_lab(render(grey.astype(np.float32), q, masks))[on]
        return np.hypot(lab[:, 1], lab[:, 2]).mean()

    assert chroma(EditParams(**p)) > 8
    assert chroma(_with(**p)) < 3


def test_white_feathers_do_not_clip(bird):
    img, masks, truth = bird
    white = np.where(truth["bird"][..., None] > 0, img * 3.4, img).astype(np.float32)
    on = truth["bird"] > 0.99

    def clipped(p):
        return (to_display(render(white, p, masks)).max(2) >= 0.999)[on].mean()

    push = {"tone": ToneParams(exposure_ev=0.7, whites=0.4)}
    assert clipped(EditParams(**push)) > 0.2
    assert clipped(_with(**push)) <= clipped(EditParams())


def test_protection_agrees_between_tiles(bird):
    img, masks, _ = bird
    p = _with(color=ColorParams(temperature_shift=0.6))
    np.testing.assert_allclose(render(img, p, masks, tile=200), render(img, p, masks, tile=0),
                               atol=2e-4)


def test_eye_lift_stays_in_the_eye(bird):
    img, masks, _ = bird
    adj = LocalAdjustment(mask="bird_eye", tone=ToneParams(exposure_ev=0.4))
    d = np.abs(render(img, _with(adj), masks) - render(img, _with(), masks)).max(2)
    assert d[masks["bird_eye"] == 0].max() < 1e-6 and d[masks["bird_eye"] > 0].max() > 1e-3


def test_bird_instructions_only_for_birds(bird):
    img, masks, _ = bird
    small = cv2.resize(img, (360, 240))
    assert "Feathers" in user_text(build_request(small, EditParams(), masks=masks))
    plain = user_text(build_request(small, EditParams(), masks={"sky": masks["background"]}))
    assert "eather" not in plain and "bird" not in plain


def test_rule_lifts_the_eye_and_nothing_else(bird):
    from lumora.ai.providers.rule import RuleBasedProvider

    img, masks, _ = bird
    plan = RuleBasedProvider().propose(build_request(img, EditParams(), masks=masks))
    assert [e.target for e in plan.local] == ["bird_eye"]


# ---- framing ----------------------------------------------------------------------------

def _request(looks="right", eye=(0.62, 0.4), box=(0.42, 0.33, 0.24, 0.3), **kw):
    return FramingRequest(width=900, height=600, level={"rotate_deg": 0, "confidence": 0},
                          bird={"box": box, "eye": {"x": eye[0], "y": eye[1]}, "faces": looks},
                          **kw)


@pytest.mark.parametrize("looks,eye,box,third", [
    ("right", (0.55, 0.4), (0.38, 0.33, 0.2, 0.3), 1 / 3),
    ("left", (0.45, 0.4), (0.42, 0.33, 0.2, 0.3), 2 / 3)])
def test_rule_crop_puts_the_eye_on_a_third_with_room_ahead(looks, eye, box, third):
    req = _request(looks, eye, box)
    plan = FRAMING_TASK.fallback(req)
    FRAMING_TASK.check(req, plan)
    c = plan.crop
    at = (eye[0] - c.x) / c.w
    assert at == pytest.approx(third, abs=0.05)
    assert c.x <= box[0] and c.x + c.w >= box[0] + box[2]
    assert c.y <= box[1] and c.y + c.h >= box[1] + box[3]
    assert c.w == pytest.approx(c.h, abs=1e-3)  # the shape of the photo is kept


def test_rule_leaves_well_placed_locked_or_unclear_birds():
    assert FRAMING_TASK.fallback(_request(eye=(0.34, 0.4), box=(0.2, 0.3, 0.2, 0.3))).crop is None
    assert FRAMING_TASK.fallback(_request(eye=(0.5, 0.4), locked=["crop"])).crop is None
    assert FRAMING_TASK.fallback(_request("unknown")).crop is None
    done = GeometryParams(crop=(0, 0, 0.9, 0.9))
    assert FRAMING_TASK.fallback(_request(eye=(0.5, 0.4), current=done)).crop is None


def test_the_model_hears_where_the_bird_looks():
    text, _ = FRAMING_TASK.message(_request())
    assert '"looks": "right"' in text and "a third" in text
    assert "bird" not in FRAMING_TASK.message(FramingRequest(
        width=9, height=6, level={"rotate_deg": 0}))[0]


def test_advice_on_a_crop_without_looking_room():
    from lumora.ai.bird_framing import bird_advice, locate_bird

    b = locate_bird(_request().bird, 900, 600)
    assert any("in front" in a for a in bird_advice(b, (0.2, 0.2, 0.5, 0.5)))
    assert any("shaves" in a for a in bird_advice(b, (0.47, 0.2, 0.5, 0.5)))
    assert bird_advice(b, (0.0, 0.0, 0.3, 0.3)) == ["the crop leaves the bird out"]
    assert locate_bird(_request().bird, 900, 600, GeometryParams(flip_h=True))["looks"] == "left"
