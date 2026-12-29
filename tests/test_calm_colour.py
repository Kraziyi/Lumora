"""A steep camera look must not turn colour grain into specks and stripes (issue 225)."""

import cv2
import numpy as np
import pytest

from lumora.core.color import rgb_to_lab, srgb_to_work
from lumora.core.image import linear_to_srgb
from lumora.core.params import BaseParams, EditParams
from lumora.single.camera_look import fit_camera_look
from lumora.single.render import render, render_global_color

RAW = {"raw": True}
STEEP = {"profile": "camera", "color": [(1.7, -0.35, -0.35), (-0.3, 1.6, -0.3),
                                         (-0.35, -0.35, 1.7)]}


def look(img, calm, **kw):
    return render(img, EditParams(base=BaseParams(**STEEP, calm=calm)), meta=RAW, device="cpu",
                  **kw)


def grain(img):
    ab = rgb_to_lab(img)[..., 1:]
    return float(np.sqrt(((ab - cv2.GaussianBlur(ab, (0, 0), 2)) ** 2).mean()))


def shore(h=300, w=450, noise=0.012):
    """Dusk sky, grey water with waves, dark reddish rocks: (RAW with colour noise, the
    camera's calm JPEG)."""
    rng = np.random.default_rng(3)
    yy = np.mgrid[0:h, 0:w][0].astype(np.float32) / h * 300

    def waves(sigma, gain):
        g = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
        return np.clip(g * gain, -1, 1.5)[..., None]

    t = np.clip(yy / 110, 0, 1)[..., None]
    sky = (1 - t) * np.float32([0.30, 0.22, 0.20]) + t * np.float32([0.20, 0.19, 0.23])
    water = np.float32([0.082, 0.081, 0.083]) * (1 + 0.5 * waves(1.5, 3))
    rock = np.float32([0.021, 0.016, 0.0155]) * (1 + 0.6 * waves(2, 4))
    img = np.where((yy < 110)[..., None], sky, np.where((yy < 200)[..., None], water, rock))
    y = (img @ np.float32([0.2126, 0.7152, 0.0722]))[..., None]
    x = np.maximum(y + (img - y) * (1 + 1.2 * np.exp(-y / 0.04)), 0) * 2.2
    e = linear_to_srgb(np.clip(x, 0, 1))
    cam = np.clip(e + 0.10 * np.sin(2 * np.pi * (e - 0.5)), 0, 1).astype(np.float32)
    noisy = np.clip(img + rng.normal(0, 1, img.shape) * np.sqrt(img) * noise, 0, 1)
    return srgb_to_work(noisy.astype(np.float32)), cam


def test_the_start_is_as_calm_as_the_camera_and_keeps_its_colours():
    img, cam = shore()
    base, info = fit_camera_look(img, cam)
    assert base is not None and base.calm > 0
    got = render(img, EditParams(base=base), meta=RAW)
    rough = render(img, EditParams(base=base.model_copy(update={"calm": 0.0})), meta=RAW)
    water = np.s_[120:190]
    assert grain(got[water]) < 0.45 * grain(rough[water])
    assert info["grain"][1] < info["grain"][0]
    for rows in (np.s_[20:90], water, np.s_[210:290]):
        a, b = (rgb_to_lab(x[rows]).reshape(-1, 3).mean(0) for x in (got, rough))
        assert np.abs(a - b)[1:].max() < 1.0
    detail = [cv2.Laplacian(rgb_to_lab(x[water])[..., 0], cv2.CV_32F).std() for x in (got, rough)]
    assert detail[0] > 0.9 * detail[1]  # the waves are as sharp as before


def test_a_clean_raw_is_left_alone():
    img, cam = shore(noise=0.0)
    assert fit_camera_look(img, cam)[0].calm == 0


def test_colour_does_not_cross_an_edge_and_a_flower_keeps_its_own():
    img = np.full((600, 900, 3), (0.10, 0.12, 0.20), np.float32)
    img[300:] = (0.25, 0.05, 0.04)
    cv2.circle(img, (450, 150), 4, (0.30, 0.06, 0.05), -1)
    a, b = look(img, 0.2), look(img, 0.0)
    off = np.abs(rgb_to_lab(a) - rgb_to_lab(b))[..., 1:].max(axis=-1)
    assert off[290:310].max() < 8 and off[250:285].max() < 1 and off[315:350].max() < 1
    chroma = [np.hypot(*rgb_to_lab(x)[150, 450, 1:]) for x in (a, b)]
    assert chroma[0] > 0.75 * chroma[1]


def test_greys_stay_grey():
    y = np.linspace(0, 1.2, 300, dtype=np.float32)
    img = np.repeat(np.tile(y, (200, 1))[..., None], 3, axis=2)
    out = look(img, 0.2)
    assert np.ptp(out, axis=-1).max() < 2e-3


@pytest.mark.parametrize("tile", [128, 300])
def test_tiles_agree(tile):
    img = shore()[0]
    np.testing.assert_allclose(look(img, 0.15, tile=tile), look(img, 0.15, tile=0),
                               atol=1e-4)  # a table step of the curve is 2e-5


def test_a_preview_shows_what_the_full_size_gives():
    img = shore(1200, 1800)[0]
    small = cv2.resize(img, (600, 400), interpolation=cv2.INTER_AREA)
    full = cv2.resize(look(img, 0.15), (600, 400), interpolation=cv2.INTER_AREA)
    ab = [rgb_to_lab(x)[..., 1:] for x in (full, look(small, 0.15))]
    assert np.abs(ab[0] - ab[1]).mean() < 0.6
    rough = cv2.resize(look(img, 0.0), (600, 400), interpolation=cv2.INTER_AREA)
    assert grain(full) < 0.7 * grain(rough)  # the coarse grain a preview shows is gone too


def test_a_lut_has_no_neighbours():
    colours = np.random.default_rng(0).uniform(0, 1, (8, 8, 3)).astype(np.float32)
    calm, plain = (render_global_color(colours, EditParams(base=BaseParams(**STEEP, calm=c)), RAW)
                   for c in (0.2, 0.0))
    assert np.array_equal(calm, plain)
