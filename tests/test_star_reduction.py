"""Star reduction by brightness (part of #95): `keep_bright` leaves the brightest stars as
they are and fades the faint ones, without touching the sky between the stars."""

import cv2
import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.single.stars import faint_star_layer, reduce_stars, star_layer
from tests.synthetic import power_law_sky


def _flux(img, sky, star, r):
    """Light of one star (per channel) above the known sky, in a square aperture."""
    x, y = int(round(star[0])), int(round(star[1]))
    box = np.s_[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    return (img - sky)[box].reshape(-1, 3).sum(axis=0)


def _kept_share(out, img, sky, stars, r=6):
    return np.array([_flux(out, sky, s, r).sum() / _flux(img, sky, s, r).sum()
                     for s in stars])


def _texture(y, free):
    """Contrast at 4-16 px scale, from the pixels where `free` is set only."""
    f = free.astype(np.float32)

    def blur(s):
        return cv2.GaussianBlur(y * f, (0, 0), s) / np.maximum(
            cv2.GaussianBlur(f, (0, 0), s), 1e-3)

    return (blur(4) - blur(16))[free]


def test_off_is_the_uniform_reduction_bit_for_bit():
    img, _, _ = power_law_sky()
    uniform = np.clip(img - 0.4 * star_layer(img, 3.0), 0, None).astype(np.float32)
    np.testing.assert_array_equal(reduce_stars(img, 0.4), uniform)
    np.testing.assert_array_equal(reduce_stars(img, 0.4, keep_bright=0.0), uniform)
    assert reduce_stars(img, 0.0, keep_bright=0.05) is img


@pytest.mark.parametrize("amount", [0.3, 0.7])
def test_faint_stars_lose_the_requested_share_and_the_brightest_keep_everything(amount):
    img, sky, stars = power_law_sky(n=100, grid=True)
    out = reduce_stars(img, amount, keep_bright=0.05)
    order = np.argsort(stars[:, 2])
    faint, bright = stars[order[:50]], stars[order[-4:]]
    share = _kept_share(out, img, sky, faint)
    assert np.median(share) == pytest.approx(1 - amount, abs=0.05)
    for s in bright:
        before, after = _flux(img, sky, s, 6), _flux(out, sky, s, 6)
        np.testing.assert_allclose(after, before, rtol=0.01)  # each channel: flux and colour


def test_the_transition_is_smooth_in_brightness():
    img, sky, stars = power_law_sky(h=480, w=640, n=400, grid=True)
    out = reduce_stars(img, 0.7, keep_bright=0.02)
    order = np.argsort(stars[:, 2])
    share = _kept_share(out, img, sky, stars[order])
    steps = np.array([np.median(p) for p in np.array_split(share, 10)])
    assert (np.diff(steps) > -0.05).all()  # brighter never loses clearly more
    assert ((share > 0.4) & (share < 0.9)).sum() >= 10  # stars in between, no hard switch


def test_sky_between_stars_is_bit_identical_and_keeps_its_texture():
    """The texture is as wide as a few stars; a broad bump must not be taken for one."""
    img, _, stars = power_law_sky(h=480, w=640, n=1200)
    layer, info = faint_star_layer(img, 3.0, keep_bright=0.02)
    out = reduce_stars(img, 0.7, keep_bright=0.02)
    yy, xx = np.mgrid[0:480, 0:640]
    near = np.zeros((480, 640), bool)
    for x, y, a in stars:
        near |= (xx - x) ** 2 + (yy - y) ** 2 < (3.0 * (1.5 + 0.2 * np.log2(1 + a / 0.02))) ** 2
    assert 0.2 < near.mean() < 0.7
    assert (out != img).any(axis=2)[~near].mean() < 0.002  # only noise taken for a star
    free = ~info["footprint"]
    np.testing.assert_array_equal(out[free], img[free])
    np.testing.assert_array_equal(layer[free], 0)
    y0, y1 = luminance(img).astype(np.float32), luminance(out).astype(np.float32)
    assert _texture(y1, ~near).std() == pytest.approx(_texture(y0, ~near).std(), rel=0.01)


def test_sky_under_a_removed_star_is_close_to_the_true_textured_sky():
    img, sky, stars = power_law_sky(h=480, w=640, n=300, grid=True)
    layer, _ = faint_star_layer(img, 3.0, keep_bright=0.02)
    yy, xx = np.mgrid[0:480, 0:640]
    under = np.zeros((480, 640), bool)
    for x, y, _ in stars[np.argsort(stars[:, 2])[:200]]:
        under |= (xx - x) ** 2 + (yy - y) ** 2 < 4**2

    def smooth(a):
        return cv2.GaussianBlur(luminance(a).astype(np.float32), (0, 0), 3)[under]

    got, true = smooth(img - layer), smooth(sky)
    assert np.corrcoef(got, true)[0, 1] > 0.9
    assert abs(got.mean() / true.mean() - 1) < 0.01
    assert np.std(got - true) < 0.25 * np.std(true)  # error against the texture itself


def test_stars_of_nearly_equal_brightness_are_treated_alike():
    """When the brightest share cuts through a group of equal stars, noise must not decide
    which of them stay."""
    img, sky, stars = power_law_sky(h=480, w=640, n=300, grid=True, max_amp=0.05)
    out = reduce_stars(img, 0.7, keep_bright=0.02)
    share = _kept_share(out, img, sky, stars[stars[:, 2] >= 0.05])
    assert len(share) > 50 and share.min() > 0.7 and np.median(share) > 0.98


def test_no_dark_holes_or_rings_around_faded_stars():
    img, sky, stars = power_law_sky(n=100, grid=True)
    out = luminance(reduce_stars(img, 0.9, keep_bright=0.02))
    local = cv2.GaussianBlur(luminance(sky).astype(np.float32), (0, 0), 3)
    touched = faint_star_layer(img, 3.0, keep_bright=0.02)[1]["footprint"]
    noise = np.std(luminance(sky) - local)
    assert np.percentile((out - local)[touched], 1) > -5 * noise
    assert (out - local)[touched].mean() > -0.2 * noise


def test_noise_is_measured_locally():
    """A stack has noisier corners; their noise must not be taken for faint stars."""
    img, _, stars = power_law_sky(h=480, w=640, n=200, grid=True, texture=0.0)
    xx = np.linspace(0, 1, 640, dtype=np.float32)[None, :, None]
    noise = np.random.default_rng(3).normal(0, 1, img.shape).astype(np.float32)
    _, info = faint_star_layer(np.clip(img + noise * 0.004 * xx**4, 0, None), 3.0, 0.02)
    assert info["stars"] <= 1.02 * len(stars)


def test_result_scales_with_star_size():
    """The same scene at twice the resolution, with its own fwhm, is treated the same."""
    shares = []
    for k in (1, 2):
        img, sky, stars = power_law_sky(240 * k, 320 * k, n=100, fwhm=3.0 * k, grid=True)
        out = reduce_stars(img, 0.7, fwhm=3.0 * k, keep_bright=0.05)
        shares.append(_kept_share(out, img, sky, stars, r=6 * k))
    assert np.median(np.abs(shares[0] - shares[1])) < 0.05
    assert np.abs(shares[0] - shares[1]).max() < 0.3


def test_a_wide_saturated_star_is_left_alone():
    """A clipped star is several times wider than `fwhm`; its rim must not be taken for a
    ring of faint stars."""
    img, _, _ = power_law_sky(n=100, grid=True, max_amp=0.3)
    yy, xx = np.mgrid[0:240, 0:320]
    d = np.hypot(xx - 160, yy - 120)
    img = np.minimum(img + (40 * np.exp(-d**2 / (2 * 3.0**2)))[..., None], 1.0).astype(np.float32)
    out = reduce_stars(img, 0.7, keep_bright=0.03)
    core = d < 9
    np.testing.assert_allclose(out[core], img[core], rtol=0.02)


def test_a_faint_star_next_to_a_bright_one_does_not_dim_it():
    base, sky, _ = power_law_sky(n=100, grid=True, max_amp=0.3)
    yy, xx = np.mgrid[0:240, 0:320]

    def star(x, y, a):
        return (a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.274**2)))[..., None]

    img = (base + star(160, 120, 1.2) + star(167, 120, 0.04)).astype(np.float32)
    out = reduce_stars(img, 0.7, keep_bright=0.03)
    core = np.hypot(xx - 160, yy - 120) < 3
    np.testing.assert_allclose(out[core].sum(axis=0), img[core].sum(axis=0), rtol=0.01)


def test_the_wing_of_a_bright_star_is_not_taken_for_its_faint_neighbour():
    """Real stars have wider wings than a Gaussian; fading a star that sits in one must not
    cut a notch into the bright star's light."""
    base, _, _ = power_law_sky(n=100, grid=True, max_amp=0.3)
    yy, xx = np.mgrid[0:240, 0:320]
    beta, alpha = 2.5, 1.5 / np.sqrt(2 ** (1 / 2.5) - 1)  # Moffat profile, fwhm 3
    bright = 1.2 * (1 + ((xx - 160) ** 2 + (yy - 120) ** 2) / alpha**2) ** -beta
    faint = 0.04 * np.exp(-((xx - 167) ** 2 + (yy - 120) ** 2) / (2 * 1.274**2))
    img = (base + (bright + faint)[..., None]).astype(np.float32)
    removed = (img - reduce_stars(img, 0.7, keep_bright=0.03)).mean(axis=2)
    around = np.hypot(xx - 167, yy - 120) < 3.5
    assert 0.4 * faint.sum() < removed[around].sum() < faint.sum()


def test_only_stars_in_the_sky_are_ranked_and_faded():
    """Lights on the ground must neither be faded nor decide which stars count as bright."""
    img, _, _ = power_law_sky(n=100, grid=True)
    lit = img.copy()
    rng = np.random.default_rng(5)
    for x, y in rng.integers((5, 185), (315, 235), (60, 2)):
        cv2.circle(lit, (int(x), int(y)), 1, (3.0, 2.5, 2.0), -1)
    mask = np.zeros(img.shape[:2], np.float32)
    mask[:180] = 1
    a = reduce_stars(img, 0.7, keep_bright=0.05, mask=mask)
    b = reduce_stars(lit, 0.7, keep_bright=0.05, mask=mask)
    np.testing.assert_array_equal(b[180:], lit[180:])
    np.testing.assert_allclose(a[:165], b[:165], atol=1e-4)


def test_a_sky_without_stars_is_returned_unchanged():
    flat = np.full((60, 80, 3), 0.05, np.float32)
    np.testing.assert_array_equal(reduce_stars(flat, 0.7, keep_bright=0.05), flat)


# ---- the milky_way_plan task and its execution ------------------------------------------------

def test_plan_default_is_off_and_the_rule_does_not_turn_it_on():
    from lumora.ai.milky_way import MILKY_WAY_TASK, MilkyWayPlan, build_milky_way_request

    assert MilkyWayPlan().keep_bright_stars == 0
    img, _, _ = power_law_sky(n=400)
    plan = MILKY_WAY_TASK.fallback(build_milky_way_request(img))
    assert plan.star_reduction > 0 and plan.keep_bright_stars == 0
    with pytest.raises(ValueError, match="keep_bright_stars"):
        MilkyWayPlan(keep_bright_stars=0.5)


def test_execute_uses_the_measured_star_size_and_reports_what_it_did():
    from lumora.ai.milky_way import MilkyWayPlan, execute_milky_way

    img, sky, stars = power_law_sky(480, 640, n=100, fwhm=5.0, grid=True)
    whole = [[0, 1], [1, 1]]
    plan = MilkyWayPlan(remove_gradient=False, star_reduction=0.7, horizon=whole)
    assert "star_reduction" not in execute_milky_way(img, plan)["report"]
    res = execute_milky_way(img, plan.model_copy(update={"keep_bright_stars": 0.05}))
    info = res["report"]["star_reduction"]
    assert info["fwhm_px"] == pytest.approx(5.0, rel=0.35)
    assert info["kept"] >= 4 and info["stars"] == pytest.approx(100, abs=15)
    assert 0 < info["footprint_pct"] < 50
    share = _kept_share(res["result"], img, sky, stars[np.argsort(stars[:, 2])], r=10)
    assert np.median(share[:50]) == pytest.approx(0.3, abs=0.07)
    assert share[-4:].min() > 0.99
    np.testing.assert_allclose(res["result"] + res["stars"], img, atol=1e-6)
