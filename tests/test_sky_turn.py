"""The lens and the turning sky fitted from the stars of a fixed camera (synthetic skies with
a known lens and pole)."""

import numpy as np
import pytest

from lumora.multi.sky_turn import RadialLens, SkyTurnError, find_stars, fit_sky_turn
from tests.synthetic import turning_sky


def _fit(sky, pick=(0, 1, 2, 4, 6, 8, 10, 13), **kw):
    stars = [find_stars(sky["frames"][i], sky["mask"]) for i in pick]
    h, w = sky["mask"].shape
    return fit_sky_turn(stars, [sky["seconds"][i] for i in pick], w, h, sky["mask"], **kw)


def _error(fit, sky, degrees):
    """Distance between predicted and true star positions after `degrees`, in the sky."""
    h, w = sky["mask"].shape
    a, b = sky["place"](sky["rays"], 0.0), sky["place"](sky["rays"], degrees)
    ok = np.all([(p > 3).all(1) & (p[:, 0] < w - 4) & (p[:, 1] < h * 0.75) for p in (a, b)], 0)
    got, seen = fit.lens.to_pixels(fit.turn(fit.lens.to_rays(a[ok]), np.radians(degrees)))
    assert ok.sum() > 100 and seen.all()
    return np.hypot(*(got - b[ok]).T)


def test_lens_goes_there_and_back():
    lens = RadialLens(200.0, 240.0, 150.0, k1=-0.05, k2=0.02, k3=-0.002)
    xy = np.random.default_rng(0).uniform(0, (480, 320), (500, 2))
    rays = lens.to_rays(xy)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1)
    back, ok = lens.to_pixels(rays)
    assert ok.all()
    np.testing.assert_allclose(back, xy, atol=1e-3)
    assert not lens.to_pixels(np.array([[0.0, 0.0, -1.0]]))[1].any()  # behind the camera


@pytest.mark.parametrize("pole", [(0.25, -0.35, 1.0), (0.9, -0.5, 0.15), (-0.3, 0.2, -1.0)],
                         ids=["pole-in-frame", "pole-outside", "turning-the-other-way"])
def test_fit_predicts_where_stars_go(pole):
    sky = turning_sky(pole=pole)
    fit = _fit(sky, focal_px=[190.0])
    err = _error(fit, sky, 13.0)
    assert np.median(err) < 0.2 and np.percentile(err, 95) < 0.6
    true = np.asarray(pole) / np.linalg.norm(pole)
    assert np.degrees(np.arccos(np.clip(fit.axis @ true, -1, 1))) < 0.5
    assert fit.residual_px < 0.4 and fit.matched_pct > 60 and fit.pairs > 200


def test_focal_length_may_be_unknown_or_from_a_smaller_sensor():
    sky = turning_sky()
    for guess in (None, [130.0, 130.0 * 1.53]):
        fit = _fit(sky, focal_px=guess)
        assert fit.lens.focal_px == pytest.approx(200, rel=0.03)


def test_wrong_input_is_refused_with_a_reason():
    sky = turning_sky()
    h, w = sky["mask"].shape
    still = [find_stars(sky["frames"][0], sky["mask"])] * 6
    seconds = [i * 480.0 for i in range(6)]
    with pytest.raises(SkyTurnError, match="tracker"):
        fit_sky_turn(still, seconds, w, h, sky["mask"], [200.0])
    others = [find_stars(turning_sky(n=1, seed=i)["frames"][0], sky["mask"]) for i in range(6)]
    with pytest.raises(SkyTurnError, match="same stars"):
        fit_sky_turn(others, seconds, w, h, sky["mask"], [200.0])
    few = [s[:12] for s in still]
    with pytest.raises(SkyTurnError, match="too few stars"):
        fit_sky_turn(few, seconds, w, h, sky["mask"], [200.0])
    with pytest.raises(SkyTurnError, match="turned only"):
        fit_sky_turn(still, [i * 20.0 for i in range(6)], w, h, sky["mask"], [200.0])


def test_a_moved_tripod_is_refused():
    sky = turning_sky()
    sky["frames"] = [np.roll(f, (0, 9), (0, 1)) if i >= 7 else f
                     for i, f in enumerate(sky["frames"])]
    with pytest.raises(SkyTurnError):
        _fit(sky, focal_px=[190.0])
