"""Star trails drawn on past the captured angle (multi/trail_extend.py)."""

from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.multi.sky_turn import SkyTurnError
from lumora.multi.trail_extend import capture_seconds, extend_star_trails, running_max
from tests.synthetic import turning_sky

TARGET = 60.0


@pytest.fixture(scope="module")
def sky():
    return turning_sky()


@pytest.fixture(scope="module")
def ground(sky):
    return np.median(sky["frames"], axis=0).astype(np.float32)


@pytest.fixture(scope="module")
def extended(sky, ground):
    return extend_star_trails(sky["frames"], sky["seconds"], TARGET, sky["mask"], ground,
                              focal_px=[190.0])


def _along(img, sky, star, degrees):
    """Brightness of `img` where star `star` stands after each of `degrees`."""
    h, w = img.shape[:2]
    y = luminance(img)
    out = []
    for d in degrees:
        (px, py), = sky["place"](sky["rays"][[star]], d)
        x, yy = round(px), round(py)
        ok = 2 <= x < w - 2 and 2 <= yy < h - 2 and sky["mask"][min(yy + 6, h - 1), x] > 0
        out.append(y[yy - 1:yy + 2, x - 1:x + 2].max() if ok else np.nan)
    return np.array(out)


def _bright_stars(sky, n=12):
    h, w = sky["mask"].shape
    p = sky["place"](sky["rays"], 6.5)
    ok = (p[:, 0] > 60) & (p[:, 0] < w - 60) & (p[:, 1] > 40) & (p[:, 1] < h * 0.6)
    return [i for i in np.argsort(-sky["amp"]) if ok[i]][:n]


def test_trails_follow_the_true_arcs_and_end_softly(sky, extended):
    img, rep = extended
    img = img / 2 ** rep["exposure_ev"]
    middle = 6.5  # half of the 13 captured degrees
    checked = 0
    for s in _bright_stars(sky):
        full = _along(img, sky, s, middle + np.arange(-8, 9))
        seen = np.isfinite(full)
        if seen.sum() < 10:
            continue
        checked += 1
        # without a break, as bright as the star was photographed
        assert full[seen].min() > 0.02 + 0.35 * sky["amp"][s]
    assert checked >= 6


def test_trail_ends_fade_out():
    # one bright star among faint ones, 15 degrees from the pole
    lone = turning_sky(brightest=0.05, extra=((0.0, -0.35, 1.0), 0.8, (1, 1, 1)))
    g = np.median(lone["frames"], axis=0).astype(np.float32)
    img, rep = extend_star_trails(lone["frames"], lone["seconds"], TARGET, lone["mask"], g,
                                  focal_px=[190.0])
    line = _along(img / 2 ** rep["exposure_ev"], lone, -1, 6.5 + np.arange(-45, 46)) - 0.025
    mid = np.nanmean(line[40:51])
    assert mid > 0.4
    assert np.nanmax([line[45 - 27], line[45 + 27]]) < 0.55 * mid  # fading near the ends
    assert np.nanmax(np.r_[line[:9], line[-9:]]) < 0.2 * mid  # nothing past them
    assert np.nanmax(np.abs(np.diff(line))) < 0.35 * mid  # no hard end


def test_sky_between_trails_and_ground_keep_their_light(sky, ground, extended):
    img, rep = extended
    gain = 2 ** rep["exposure_ev"]
    land = sky["mask"][:, :] == 0
    np.testing.assert_allclose(img[land], ground[land] * gain, rtol=1e-5)
    dark = np.percentile((img / gain)[:230], 5, axis=(0, 1))
    np.testing.assert_allclose(dark, sky["glow"][:230].mean() * np.array([0.8, 1.0, 1.2]),
                               rtol=0.3)


def test_a_soft_mask_does_not_let_trails_run_over_the_rock(sky, ground):
    """Automatic masks are soft by some pixels; drawn trails must still stop at the rock."""
    soft = cv2.GaussianBlur(sky["mask"], (0, 0), 4)
    img, rep = extend_star_trails(sky["frames"], sky["seconds"], TARGET, soft, ground,
                                  focal_px=[190.0])
    img = img / 2 ** rep["exposure_ev"]
    near = cv2.dilate(sky["mask"], np.ones((21, 21))) > 0
    rock = (cv2.dilate(sky["mask"], np.ones((5, 5))) == 0) & near
    np.testing.assert_allclose(img[rock], ground[rock], atol=0.004)
    above = (cv2.erode(sky["mask"], np.ones((5, 5)), borderValue=1) > 0) & (soft < 0.95)
    assert luminance(img[above]).mean() > 0.9 * sky["glow"].min()


def test_star_colours_stay(sky, extended):
    img, rep = extended
    img = img / 2 ** rep["exposure_ev"]
    checked = 0
    for s in _bright_stars(sky, 40):
        if abs(sky["colour"][s][0] - 1) < 0.2:
            continue
        (px, py), = sky["place"](sky["rays"][s:s + 1], 6.5)
        p = img[round(py), round(px)] - sky["glow"][round(py), 0] * np.array([0.8, 1.0, 1.2])
        checked += 1
        assert (p[0] > p[2]) == (sky["colour"][s][0] > 1)
    assert checked >= 5


@pytest.mark.parametrize("colour", [(0.6, 1.0, 1.5), (1.5, 1.0, 0.6)], ids=["blue", "gold"])
def test_burnt_out_stars_get_the_colour_of_their_halo(colour):
    night = turning_sky(brightest=0.05, extra=((0.0, -0.35, 1.0), 4.0, colour), fwhm=3.0)
    frames = [np.minimum(f, 1.0) for f in night["frames"]]  # the core is plain white
    (x, y), = night["place"](night["rays"][[-1]], 6.5)
    img, rep = extend_star_trails(frames, night["seconds"], TARGET, night["mask"],
                                  frames[0], focal_px=[190.0])
    r, g, b = img[round(y), round(x)] / 2 ** rep["exposure_ev"]
    assert max(r, b) / min(r, b) > 1.5 and (b > r) == (colour[2] > colour[0])
    assert min(r, b) < g < max(r, b)  # on the blue-white-gold line, never violet or green


def test_report_is_honest(extended):
    _, rep = extended
    assert rep["photographed_degrees"] == pytest.approx(13.0, abs=0.1)
    assert rep["extended_to_degrees"] == TARGET
    assert "13" in rep["label"] and "60" in rep["label"] and "xtended" in rep["label"]
    assert 0 < rep["own_stars_pct"] <= 100
    assert rep["own_stars_pct"] + rep["repeated_stars_pct"] == pytest.approx(100, abs=0.11)
    assert rep["lens_fit"]["residual_px"] < 0.4


def test_long_trails_do_not_burn_out(sky, ground):
    bright = [f * 6 for f in sky["frames"]]
    img, rep = extend_star_trails(bright, sky["seconds"], TARGET, sky["mask"], ground * 6,
                                  focal_px=[190.0])
    assert rep["exposure_ev"] < -0.5
    assert (img[sky["mask"] > 0].max(1) >= 1).mean() <= 0.0015


def test_a_plane_in_one_frame_draws_no_arc(sky, ground, extended):
    frames = list(sky["frames"])
    frames[6] = frames[6].copy()
    frames[6][100:103, 60:420] += 0.6
    img, rep = extend_star_trails(frames, sky["seconds"], TARGET, sky["mask"], ground,
                                  focal_px=[190.0])
    a, b = extended[0] / 2 ** extended[1]["exposure_ev"], img / 2 ** rep["exposure_ev"]
    assert np.percentile(np.abs(a - b)[:230], 99) < 0.03


def test_half_floats_and_repeats_give_the_same_picture(sky, ground, extended):
    half = [f.astype(np.float16) for f in sky["frames"]]
    img, _ = extend_star_trails(half, sky["seconds"], TARGET, sky["mask"], ground,
                                focal_px=[190.0])
    assert np.abs(img - extended[0]).mean() < 1e-3
    again, _ = extend_star_trails(sky["frames"], sky["seconds"], TARGET, sky["mask"], ground,
                                  focal_px=[190.0])
    np.testing.assert_array_equal(again, extended[0])


def test_what_cannot_be_extended_is_refused(sky, ground):
    args = (sky["mask"], ground)
    with pytest.raises(SkyTurnError, match="already"):
        extend_star_trails(sky["frames"], sky["seconds"], 12.0, *args)
    with pytest.raises(SkyTurnError, match="capture time"):
        extend_star_trails(sky["frames"], None, TARGET, *args)
    with pytest.raises(SkyTurnError, match="sky"):
        extend_star_trails(sky["frames"], sky["seconds"], TARGET, np.zeros_like(sky["mask"]),
                           ground)


def test_a_narrow_view_would_be_mostly_invented_and_is_refused():
    tele = turning_sky(focal_px=1100.0, pole=(1.0, -0.3, 0.2), step_deg=0.35, n_stars=60000,
                       distortion=(0.0, 0.0))
    with pytest.raises(SkyTurnError, match="wider lens"):
        extend_star_trails(tele["frames"], tele["seconds"], 110.0, tele["mask"],
                           tele["frames"][0], focal_px=[1100.0])


def test_seconds_from_capture_times():
    t0 = datetime(2026, 1, 1, 23, 59)
    # a steady interval of 32.6 s, written as whole seconds
    exif = [{"captured_at": t0 + timedelta(seconds=int(i * 32.6))} for i in range(40)]
    s = capture_seconds(exif)
    np.testing.assert_allclose(np.diff(s), 32.6, atol=0.05)
    gap = [*exif[:20], *exif[30:]]  # a pause stays a pause
    assert max(np.diff(capture_seconds(gap))) > 300
    assert capture_seconds([*exif, {}]) is None


@pytest.mark.parametrize("n", [1, 2, 7, 50, 120])
def test_running_max_is_a_sliding_maximum_around_the_circle(n):
    a = np.random.default_rng(1).random((3, 120)).astype(np.float32)
    want = np.stack([np.roll(a, -k, 1) for k in range(n)]).max(0)
    np.testing.assert_array_equal(running_max(a, n), want)
