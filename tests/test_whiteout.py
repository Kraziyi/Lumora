"""White ground under a white sky (a sandstorm, snow in fog), shot on several frames: faint
sensor dust, where the sky ends, the ridge of a pale dune, and texture next to dark things.
Part of #123, #124 and #126."""

import cv2
import numpy as np
import pytest

from lumora.core.color import srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import EditParams, PresenceParams
from lumora.masks import sky as sky_masks
from lumora.masks.segment import full_size
from lumora.single.heal import HealSpot, detect_sensor_dust, heal
from lumora.single.render import render

H, W = 600, 800
RIDGE = 330
HUT = (slice(290, 390), slice(500, 600))


def _ridge() -> np.ndarray:
    return RIDGE + 18 * np.sin(np.arange(W) / 90)


def _whiteout(seed: int = 0, hut: bool = True, turn: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A pale sky over pale rippled sand, and the share of each pixel that is sky. TURN:
    how far the camera had turned, in pixels: another frame of the same place."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sky = np.clip(_ridge()[None] - yy + 0.5, 0, 1).astype(np.float32)
    # darker corners, as from a lens, and sand hardly darker than the air
    air = 0.62 - 0.10 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2)
    ripples = np.sin(yy / 2.1 + 3 * np.sin((xx + turn) / 70)) * 0.035
    rough = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * 0.05
    y = sky * air + (1 - sky) * air * (0.93 + ripples + rough)
    if hut:
        y[HUT[0], 500 - turn: 600 - turn] = 0.03
    y *= 1 + rng.normal(0, 0.004, (H, W)).astype(np.float32)
    return np.repeat(y[..., None], 3, axis=2).astype(np.float32), sky


def _spot(img: np.ndarray, x: float, y: float, r: float, depth: float) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d2 = (xx - x * W) ** 2 + (yy - y * H) ** 2
    return img * (1 - depth * np.exp(-d2 / (2 * (r / 2) ** 2)))[..., None].astype(np.float32)


# ---- dust ------------------------------------------------------------------------------


def test_faint_dust_in_a_pale_sky_is_found_and_dark_corners_are_not():
    dust = [(0.41, 0.15), (0.72, 0.3)]
    frames = []
    for i in range(6):
        f = _whiteout(i, turn=70 * i)[0]
        for x, y in dust:
            f = _spot(f, x, y, 9, 0.03)
        frames.append(f)
    found = [s.points[0] for s in detect_sensor_dust(frames)]
    assert len(found) == len(dust)
    for x, y in dust:
        assert any(abs(a - x) < 0.01 and abs(b - y) < 0.015 for a, b in found)


def test_healing_found_dust_leaves_the_sky_smooth():
    clean = _whiteout()[0]
    img = _spot(clean, 0.41, 0.15, 9, 0.03)
    out = heal(img, [HealSpot(points=[(0.41, 0.15)], radius=16 / W, by="detect")])
    a, b = (cv2.GaussianBlur(v[..., 1], (0, 0), 3)[60:120, 298:358] for v in (out, clean))
    assert np.abs(a - b).max() < 0.004  # the dust took 0.018 away


def _speck(img: np.ndarray, x: float, y: float, r: float, depth: float) -> np.ndarray:
    """Dust as a stopped-down lens draws it: a flat disc with a short soft edge."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot(xx - x * W, yy - y * H)
    disc = np.clip((r - d) / 3 + 0.5, 0, 1)
    return img * (1 - depth * disc)[..., None].astype(np.float32)


def test_healing_sharp_edged_dust_leaves_no_ghost_ring():
    """A darkened pale sky showed the edge of a healed speck as a ring."""
    clean = _whiteout()[0]
    img = _speck(clean, 0.41, 0.15, 8, 0.12)
    out = heal(img, [HealSpot(points=[(0.4115, 0.1485)], radius=14 / W, by="detect")])
    a, b = (cv2.GaussianBlur(v[..., 1], (0, 0), 1.5)[60:120, 298:358] for v in (out, clean))
    assert np.abs(a - b).max() < 0.005  # the dust took 0.07 away
    grain = [float((v[..., 1] - cv2.GaussianBlur(v[..., 1], (0, 0), 1.5))[82:98, 320:336].std())
             for v in (out, clean)]
    assert grain[0] > 0.7 * grain[1]


def test_faint_dust_beside_a_strong_speck_is_found():
    dust = [(0.41, 0.15, 0.12), (0.445, 0.165, 0.02)]
    frames = []
    for i in range(6):
        f = _whiteout(i, turn=70 * i)[0]
        for x, y, depth in dust:
            f = _speck(f, x, y, 8, depth)
        frames.append(f)
    found = [s.points[0] for s in detect_sensor_dust(frames)]
    assert len(found) == len(dust)
    for x, y, _ in dust:
        assert any(abs(a - x) < 0.01 and abs(b - y) < 0.015 for a, b in found)


def test_found_dust_hidden_by_texture_is_left_alone():
    """Found in the sky of other frames; in this one the hut's edge lies there."""
    img = _whiteout()[0]
    out = heal(img, [HealSpot(points=[(500 / W, 340 / H)], radius=16 / W, by="detect")])
    assert np.array_equal(out, img)


# ---- where the sky ends ----------------------------------------------------------------


def test_white_ground_is_cut_from_the_sky():
    img, sky = _whiteout()
    mask = np.ones((H, W), np.float32)  # what the model says: one white piece
    mask[HUT] = 0
    out = sky_masks.without_ground(mask, img)
    yy = np.arange(H)[:, None]
    above, below = yy < _ridge()[None] - 12, yy > _ridge()[None] + 12
    assert out[above & (mask > 0)].min() > 0.95
    assert out[below].max() < 0.05


def _faint_ridge(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground that differs from the air by 1.5 % at the ridge, with ripples only nearer;
    its texture, and how far each pixel lies below the ridge."""
    rng = np.random.default_rng(seed)
    below = np.arange(H, dtype=np.float32)[:, None] - _ridge()[None].astype(np.float32)
    near = np.clip(below / 30, 0.25, 1)
    rough = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * 0.05
    y = 0.6 * np.where(below > 0, 0.985 + near * rough, 1)
    y = y * (1 + rng.normal(0, 0.003, (H, W)))
    return np.repeat(y[..., None], 3, axis=2).astype(np.float32), rough, below


@pytest.mark.parametrize("blown", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_the_cut_follows_a_far_faint_ridge_without_steps(seed, blown):
    """Also where sand blown up above the ridge has the texture of ground (#248)."""
    img, rough, below = _faint_ridge(seed)
    if blown:
        x = np.arange(W, dtype=np.float32)[None]
        cloud = np.exp(-((x - 300) / 20) ** 2 - ((below + 16) / 13) ** 2) * (below <= 0)
        img = img * (1 + rough * cloud)[..., None]
    out = sky_masks.without_ground(np.ones((H, W), np.float32), img)
    line = (out > 0.5).sum(axis=0)
    assert np.abs(line - _ridge()).max() < 4
    assert np.abs(np.diff(line)).max() <= 2


@pytest.mark.parametrize("seed", range(3))
def test_dust_that_hides_the_ridge_makes_no_bump(seed):
    """Smooth dust as bright as the ground: the ridge is gone behind it, and only the upper
    edge of the dust shows. The cut runs on beside it (a real sandstorm frame, #248)."""
    img, _, below = _faint_ridge(seed)
    x = np.arange(W)[None]
    dust = ((np.abs(x - 300) < 13) & (below > -11) & (below <= 0)).astype(np.float32)
    img = img * (1 - 0.02 * cv2.GaussianBlur(dust, (0, 0), 1.5))[..., None]
    line = (sky_masks.without_ground(np.ones((H, W), np.float32), img) > 0.5).sum(axis=0)
    assert (_ridge() - line).max() < 4  # was 11 rows up in the sky
    assert np.abs(line - _ridge()).max() < 6


@pytest.mark.parametrize("kind", ["fog", "clouds"])
def test_a_photo_of_only_sky_keeps_its_mask(kind):
    rng = np.random.default_rng(3)
    y = np.full((H, W), 0.6, np.float32) + rng.normal(0, 0.003, (H, W)).astype(np.float32)
    if kind == "clouds":
        big = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 40)
        y += 0.15 * big / np.abs(big).max()
    img = np.repeat(y[..., None], 3, axis=2)
    mask = np.ones((H, W), np.float32)
    assert sky_masks.without_ground(mask, img) is mask


def test_grainy_blue_sky_under_a_smooth_cloud_is_no_ground():
    """A plane before a blue sky with a cloud above it (a labelled photo, 2026-12-25)."""
    rng = np.random.default_rng(3)
    cloud = np.clip((_ridge()[None] - np.arange(H)[:, None]) / 60 + 0.5, 0, 1)[..., None]
    img = cloud * np.float32([0.6, 0.65, 0.75]) + (1 - cloud) * np.float32([0.1, 0.25, 0.7])
    grain = rng.normal(0, 1, (H, W, 1)) * (0.004 + 0.014 * (1 - cloud))
    mask = np.ones((H, W), np.float32)
    assert sky_masks.without_ground(mask, (img * (1 + grain)).astype(np.float32)) is mask


def test_a_mask_that_ends_above_the_ground_is_untouched():
    img, sky = _whiteout()
    assert sky_masks.without_ground(sky, img) is sky


# ---- the ridge -------------------------------------------------------------------------


def test_pale_ridge_edge_follows_the_ridge():
    """The model's mask is coarse, and the smooth dune is only a little darker than the air:
    the edge must still come from that small step, not from the coarse mask."""
    h, w = 2 * H, 2 * W
    line = np.interp(np.arange(w) / 2, np.arange(W), _ridge()) * 2
    yy = np.arange(h)[:, None]
    noise = np.random.default_rng(1).normal(0, 0.002, (h, w))
    y = np.where(yy < line[None], 0.62, 0.62 * 0.93) * (1 + noise)
    img = np.repeat(y[..., None], 3, axis=2).astype(np.float32)
    coarse = cv2.resize((yy < line[None]).astype(np.float32), (w // 16, h // 16),
                        interpolation=cv2.INTER_AREA)
    out = full_size((coarse > 0.5).astype(np.float32), img)
    off = np.abs((out > 0.5).sum(axis=0) - line)[24:-24]
    assert off.mean() < 2
    assert np.percentile(off, 90) < 4


# ---- texture ---------------------------------------------------------------------------


def test_texture_makes_no_bright_rim_round_a_dark_thing():
    img = np.full((H, W, 3), 0.6, np.float32)
    img[200:400, 300:500] = 0.03
    out = render(img, EditParams(presence=PresenceParams(texture=0.6)))
    ref = render(img, EditParams())
    outside = np.ones((H, W), bool)
    outside[196:404, 296:504] = False
    assert np.abs(out - ref).max(axis=2)[outside].max() < 0.01


def test_texture_still_brings_out_fine_relief():
    img = _whiteout(hut=False)[0]
    out = render(img, EditParams(presence=PresenceParams(texture=0.6)))
    ref = render(img, EditParams())
    assert out[400:560].std() > 1.15 * ref[400:560].std()


def _tree_line(land, noise, w=4200, h=1100):
    """(linear photo, true sky mask, what the model finds on its small copy) of a wooded ridge
    under a pale sky, with the noise of single pixels at full size."""
    rng = np.random.default_rng(0)
    x = np.arange(w)
    trees = cv2.GaussianBlur(rng.normal(0, 1, (1, w)).astype(np.float32), (0, 0), 9)[0]
    line = h * (.55 + .05 * np.sin(x / w * 7)) - np.clip(trees / trees.std(), -1, 3) * w * .0022
    sky = np.clip(line[None] - np.arange(h)[:, None] + .5, 0, 1).astype(np.float32)
    s = sky[..., None]
    d = s * np.array([.62, .63, .68], np.float32) + (1 - s) * np.array(land, np.float32)
    d = np.clip(d + rng.normal(0, noise, d.shape), 0, 1).astype(np.float32)
    small = cv2.resize(sky, (1024, round(h * 1024 / w)), interpolation=cv2.INTER_AREA)
    coarse = (cv2.GaussianBlur(small, (0, 0), 4) > .45).astype(np.float32)
    return srgb_to_work(srgb_to_linear(d)).astype(np.float32), sky, coarse


@pytest.mark.parametrize("land,noise,most", [
    ((.40, .44, .50), .03, .5), ((.40, .44, .50), .08, 1.2), ((.56, .58, .63), .03, 2.0)])
def test_the_sky_follows_the_trees_at_full_size_as_in_a_preview(land, noise, most):
    """2026-12-25: a far ridge was cut along the trees on a 2600 px copy, but in coarse steps
    above them at full size, which an export showed as a strip of snow."""
    img, sky, coarse = _tree_line(land, noise)
    h, w = sky.shape
    full = full_size(coarse, img)
    half = full_size(coarse, cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    assert np.abs(full - sky).sum() / w < most  # wrong pixels per column
    half = cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR)
    assert np.abs(full - half).sum() / w < 1.0


def _edge_scene(land):
    """A 1200 x 1600 sky down to row 600 over even land, with the noise of a real photo."""
    img = np.full((1200, 1600, 3), 0.30, np.float32)
    img[600:] = land
    return np.clip(img + 0.01 * np.random.default_rng(1).normal(size=img.shape), 0, 1
                   ).astype(np.float32)


def test_a_placed_edge_that_is_still_some_pixels_off_reaches_the_ridge():
    """A ridge seen for 3 px on the reduced photo lies 6 or 7 px off on the next size."""
    from lumora.masks.segment import _place_edge

    img, near = _edge_scene(0.15), np.zeros((1200, 1600), np.float32)
    near[:593] = 1
    out = _place_edge(near, img, placed=True)
    assert out[593:598].mean() > 0.95 and out[603:].max() < 0.1


def test_a_soft_edge_stays_soft_where_the_colours_do_not_tell():
    """Fog over a hill: hardening the edge drew a grey rim and blobs there."""
    from lumora.masks.segment import _place_edge

    soft = np.clip((640 - np.arange(1200, dtype=np.float32)) / 80, 0, 1)
    soft = np.repeat(soft[:, None], 1600, axis=1)
    out = _place_edge(soft, _edge_scene(0.30), placed=True)
    np.testing.assert_allclose(out, soft, atol=0.02)


def test_an_edge_that_moved_leaves_no_faint_streak_behind():
    from lumora.masks.segment import _place_edge

    m = np.ones((1200, 1600), np.float32)
    m[600:] = 0
    m[540:544, 300:900] = 0.7
    out = _place_edge(m, _edge_scene(0.15), placed=True)
    assert out[530:560].min() > 0.99
