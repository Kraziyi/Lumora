"""Take tracks, stains and debris off sand or snow (part of #123)."""

import cv2
import numpy as np
import pytest

from lumora.core.params import EditParams, GroundParams
from lumora.single import ground
from lumora.single.ground import clean_ground
from lumora.single.render import render

H, W = 640, 960


def dune(track=True, seed=0):
    """Pale sand with fine ripples under a flat sky; optionally a trodden, wavy track with
    dark prints. A dark hut with its shadow stands on the sand."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    sand = 0.45 + 0.08 * x / W + 0.06 * y / H
    ripples = 0.015 * np.sin((y + 6 * np.sin(x / 90)) * 1.1)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8) * 0.02
    img = sand * (1 + ripples + grain)
    where = np.zeros((H, W), np.float32)
    if track:
        line = 470 + 30 * np.sin(x / 120)
        where = np.exp(-(((y - line) / 14) ** 2)).astype(np.float32)
        prints = (np.abs(y - line) < 7) & ((x % 40) < 18)
        img = img * (1 - 0.10 * where)
        img = np.where(prints, img * 0.88, img)
    img[:300] = 0.6
    img[320:390, 420:560] = 0.05
    area = np.zeros((H, W), np.float32)
    area[300:] = 1
    return np.repeat(img[..., None], 3, 2).astype(np.float32), area, where


def low(a, s=5):
    return cv2.GaussianBlur(np.log(a[..., 1]), (0, 0), s)


def error(img, truth, where):
    return float(np.abs(low(img) - low(truth))[where > 0.5].mean())


def test_nothing_happens_at_zero():
    img, area, _ = dune()
    assert clean_ground(img, area, 0.0) is img


def test_a_track_disappears_and_the_sand_keeps_its_texture():
    img, area, where = dune()
    truth, _, _ = dune(track=False)
    out = clean_ground(img, area, 1.0)
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert error(out, truth, where) < 0.35 * error(img, truth, where)
    fine = lambda a: np.log(a[..., 1]) - low(a, 2)  # noqa: E731
    on, off = where > 0.5, (where < 0.01) & (area > 0)
    off[:450] = False
    # as rough as the sand beside it: neither a smooth smear nor the old prints
    assert 0.6 < fine(out)[on].std() / fine(truth)[off].std() < 1.4


def test_untouched_ripples_the_sky_and_things_stay():
    img, area, where = dune()
    out = clean_ground(img, area, 1.0)
    np.testing.assert_array_equal(out[:300], img[:300])
    np.testing.assert_allclose(out[330:380, 430:550], img[330:380, 430:550], rtol=1e-3)
    far = np.s_[560:630, 40:920]
    a, b = (np.log(i[..., 1]) - low(i, 3) for i in (img, out))
    assert np.corrcoef(a[far].ravel(), b[far].ravel())[0, 1] > 0.95


def test_no_pale_rim_round_a_thing():
    img, area, _ = dune(track=False)
    out = clean_ground(img, area, 1.0)
    for columns in (slice(560, 563), slice(563, 567), slice(567, 575)):  # from its edge outwards
        beside = np.s_[330:380, columns, 1]
        assert out[beside].mean() == pytest.approx(img[beside].mean(), rel=0.02)


def test_strength_goes_part_of_the_way():
    img, area, where = dune()
    truth, _, _ = dune(track=False)
    half, full = (error(clean_ground(img, area, s), truth, where) for s in (0.5, 1.0))
    assert full < half < error(img, truth, where)


def test_debris_goes_only_when_asked():
    img, area, _ = dune(track=False)
    img[520:524, 200:204] = 0.12
    area = area.copy()
    keep = clean_ground(img, np.zeros_like(area), 1.0, debris=0.0)
    assert keep[522, 202, 1] == img[522, 202, 1]
    out = clean_ground(img, area, 0.0, debris=1.0)
    assert out[522, 202, 1] == pytest.approx(img[522, 230, 1], rel=0.15)
    np.testing.assert_allclose(out[330:380, 430:550], img[330:380, 430:550], rtol=1e-3)


def test_a_large_photo_is_cleaned_like_its_small_copy(monkeypatch):
    img, area, where = dune()
    truth, _, _ = dune(track=False)
    monkeypatch.setattr(ground, "SIDE", 480)
    out = clean_ground(img, area, 1.0)
    assert out.shape == img.shape
    assert error(out, truth, where) < 0.5 * error(img, truth, where)
    np.testing.assert_array_equal(out[:290], img[:290])


def test_nothing_to_go_by_leaves_the_photo_alone():
    img, area, _ = dune()
    np.testing.assert_array_equal(clean_ground(img, area * 0, 1.0), img)
    dark = np.full_like(img, 0.001)
    assert np.isfinite(clean_ground(dark, area, 1.0)).all()


def test_render_cleans_the_named_or_drawn_area():
    img, area, where = dune()
    truth, _, _ = dune(track=False)
    p = EditParams(ground=GroundParams(clean=1.0))
    out = render(img, p, masks={"foreground": area})
    assert error(out, truth, where) < 0.35 * error(img, truth, where)
    np.testing.assert_allclose(render(img, p, masks={"foreground": area}, tile=256), out,
                               atol=2e-3)
    with pytest.warns(UserWarning, match="ground.clean skipped"):
        np.testing.assert_allclose(render(img, p), render(img, EditParams()))
    drawn = {"components": [{"shape": {"type": "linear", "x0": 0.5, "y0": 0.52, "x1": 0.5,
                                       "y1": 0.5}}]}
    out = render(img, EditParams(ground=GroundParams(clean=1.0, mask=drawn)))
    assert error(out, truth, where) < 0.35 * error(img, truth, where)


def test_a_plan_may_clean_the_ground_and_the_session_says_so(tmp_path):
    from lumora.ai.plan import EditPlan, apply_plan
    from lumora.ai.session import EditSession

    plan = EditPlan.model_validate({"adjustments": {"ground": {"clean": 0.8}}})
    params, warnings = apply_plan(EditParams(), plan)[:2]
    assert params.ground.clean == 0.8 and not warnings

    img, _, _ = dune()
    path = tmp_path / "dune.jpg"
    from lumora.core.io import to_display
    d = (np.clip(to_display(img), 0, 1) * 255).round().astype(np.uint8)
    cv2.imwrite(str(path), d[..., ::-1])
    s = EditSession.open(path)
    root = s._ensure_root()
    n = s.add_node("user", params=root.params.model_copy(
        update={"ground": GroundParams(clean=0.8)}), by="user", label="x", parent=root.id)
    assert any("ground rebuilt" in w for w in n.warnings)
    later = s.add_node("user", params=n.params, by="user", label="y", parent=n.id)
    assert not any("ground rebuilt" in w for w in later.warnings)


def test_golden():
    from tests.golden.harness import assert_golden

    img, area, _ = dune()
    assert_golden("ground_clean", clean_ground(img, area, 1.0, debris=1.0)[280:, 200:760])
