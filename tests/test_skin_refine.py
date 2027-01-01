"""yi 2026-12-28: skin was not refined enough; commercial cleanup was hard to tell from the
original. retouch.skin_refine evens rough, bumpy texture toward the face's own, keeping
pores and edges of light (luminance only)."""

import numpy as np
import pytest

from lumora.core.color import luminance
from lumora.core.params import EditParams, RetouchParams
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.portrait_tone import measure_portrait_tone
from lumora.single.render import render
from tests.synthetic import portrait_scene

N = 640
FS = 0.4 * N  # the scene's face size, sqrt(face area)


def _chromaticity(x):
    return x / np.maximum(x.sum(axis=2, keepdims=True), 1e-6)


def _iod(truth):
    lm = truth["landmarks"]
    return np.hypot(lm["eye_right"][0] - lm["eye_left"][0],
                    lm["eye_right"][1] - lm["eye_left"][1]) * N


def _rough_scene(edge=False):
    """Pores all over the skin, a dense field of raised bumps (a highlight and a shadow
    each, as on 9369's temple) on the left cheek and, with `edge`, a hard light/shade
    boundary down the right cheek."""
    img, truth = portrait_scene(N, N, light_ev=0.0)
    rng = np.random.default_rng(3)
    img = img * np.exp(rng.normal(0, 0.04, (N, N)) * truth["skin"])[..., None]
    lm, iod = truth["landmarks"], _iod(truth)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    cx, cy = lm["eye_left"][0] * N, lm["eye_left"][1] * N + 0.55 * iod
    patch = np.hypot(xx - cx, yy - cy) < 0.22 * iod
    sig = 0.006 * FS  # real bumps: about 0.4-1.5 % of the face across
    shade = np.zeros((N, N), np.float32)
    for _ in range(120):
        bx, by = cx + rng.uniform(-0.2, 0.2) * iod, cy + rng.uniform(-0.2, 0.2) * iod
        g = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * sig * sig))
        shade += -((xx - bx) + (yy - by)) / sig * g * 0.25
    img = img * np.exp(shade * truth["skin"])[..., None]
    ex = None
    if edge:
        ex = lm["eye_right"][0] * N
        step = 1 / (1 + np.exp(-(xx - ex) / 1.0))
        img = img * (1 - 0.6 * step * truth["skin"])[..., None]
    img = img.astype(np.float32)
    masks = portrait_masks(img, [Face.from_landmarks(lm)])
    return img, truth, masks, patch & truth["skin"], ex, iod


def _local_rms(ly, sel):
    import cv2

    hf = ly - cv2.GaussianBlur(ly, (0, 0), 1.5)
    return float(np.sqrt((hf[sel] ** 2).mean()))


def test_default_is_identity():
    img, _, masks, *_ = _rough_scene()
    assert RetouchParams().skin_refine == 0
    np.testing.assert_array_equal(render(img, EditParams(retouch={"skin_refine": 0.0}),
                                         masks=masks), render(img, EditParams(), masks=masks))


def test_bumps_are_evened_and_pores_kept():
    img, truth, masks, patch, _, iod = _rough_scene()
    out = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    base = render(img, EditParams(), masks=masks)
    y0, y1 = np.log2(luminance(base) + 1e-6), np.log2(luminance(out) + 1e-6)
    lm = truth["landmarks"]
    yy, xx = np.mgrid[0:N, 0:N]
    plain = (np.hypot(xx - lm["eye_right"][0] * N, yy - (lm["eye_right"][1] * N
                                                          + 0.55 * iod)) < 0.15 * iod)
    plain &= truth["skin"]
    import cv2

    def bumps(y):  # the bumps' light and shade, coarser than pores
        band = cv2.GaussianBlur(y, (0, 0), 0.006 * FS) - cv2.GaussianBlur(y, (0, 0), 0.05 * FS)
        return float(band[patch].std())
    assert bumps(y1) < 0.5 * bumps(y0), "the bump field is still rough"
    # pores on plain skin stay (fine texture within 15 %)
    assert _local_rms(y1, plain) == pytest.approx(_local_rms(y0, plain), rel=0.15)
    # the skin keeps its colour (only small marks change), nothing outside the skin moves
    np.testing.assert_allclose(_chromaticity(out)[truth["skin"]].mean(0),
                               _chromaticity(base)[truth["skin"]].mean(0), atol=2e-3)
    np.testing.assert_allclose(out[truth["background"]], base[truth["background"]],
                               atol=1e-5)


def test_small_red_dots_fade_and_flush_stays():
    """The reddish dots left on a refined cheek (9369) fade toward the skin around them;
    a broad flush (larger than a bump) keeps its colour."""
    img, truth, masks, *_ = _rough_scene()
    lm, iod = truth["landmarks"], _iod(truth)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    cx, cy = lm["eye_right"][0] * N, lm["eye_right"][1] * N + 0.55 * iod
    red = np.zeros((N, N), np.float32)
    for dx in (-0.1, 0.0, 0.1):
        red = np.maximum(red, np.exp(-((xx - cx - dx * iod) ** 2 + (yy - cy) ** 2)
                                     / (2 * (0.004 * FS) ** 2)))
    fx, fy = lm["eye_left"][0] * N, lm["eye_left"][1] * N + 0.9 * iod
    flush = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * (0.12 * FS) ** 2))
    tint = 1 + (0.35 * red + 0.15 * flush)[..., None] * np.array([1, -0.3, -0.3])
    img = (img * np.where(truth["skin"][..., None], tint, 1)).astype(np.float32)
    out = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    base = render(img, EditParams(), masks=masks)

    def redness(x, sel):
        return float(np.log(x[..., 0] / x[..., 1])[sel].mean())
    ring = (np.abs(yy - cy) < 0.1 * iod) & (np.abs(xx - cx) < 0.3 * iod) & (red < 0.05)
    dots = red > 0.6
    before = redness(base, dots) - redness(base, ring & truth["skin"])
    after = redness(out, dots) - redness(out, ring & truth["skin"])
    assert after < 0.5 * before
    core = (flush > 0.8) & truth["skin"]
    assert redness(out, core) == pytest.approx(redness(base, core), abs=0.02)
    # the light was evened, not changed by the colour step
    assert float(np.log2(luminance(out)[dots]).mean()) == pytest.approx(
        float(np.log2(luminance(base)[dots]).mean()), abs=0.1)


def test_an_edge_of_light_is_kept():
    """The light/shade boundary (round 12, 9369's temple) stays where and as hard as it
    was; only the texture on either side is evened."""
    img, truth, masks, _, ex, iod = _rough_scene(edge=True)
    out = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    base = render(img, EditParams(), masks=masks)
    y0, y1 = np.log2(luminance(base) + 1e-6), np.log2(luminance(out) + 1e-6)
    lm = truth["landmarks"]
    rows = slice(int(lm["eye_right"][1] * N + 0.4 * iod), int(lm["eye_right"][1] * N
                                                               + 0.7 * iod))
    a, b = int(ex - 0.08 * iod), int(ex + 0.08 * iod)
    assert truth["skin"][rows, a].all() and truth["skin"][rows, b].all()
    step0 = float(np.median(y0[rows, a] - y0[rows, b]))
    step1 = float(np.median(y1[rows, a] - y1[rows, b]))
    assert step1 == pytest.approx(step0, rel=0.1)
    # and it stays as hard as it was, no glow beside it (coordinator, 9369 round 2: the
    # cheek's light/shade edge came out wider and softer)
    for d in (2, round(0.01 * FS), round(0.02 * FS)):
        near0 = float(np.median(y0[rows, int(ex) - d] - y0[rows, int(ex) + d]))
        near1 = float(np.median(y1[rows, int(ex) - d] - y1[rows, int(ex) + d]))
        assert near1 == pytest.approx(near0, rel=0.1), (d, near0, near1)


def test_brow_tail_and_short_hairs_stay_sharp():
    """Coordinator, 9369 round 2: the brow's tail and the short hair at the temple came out
    faded; the skin mask reaches over them. Thin dark hairs beside the brow and at the
    hairline keep their contrast."""
    img, truth, masks, *_ = _rough_scene()
    lm, iod = truth["landmarks"], _iod(truth)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    hairs = np.zeros((N, N), bool)
    by, bx = np.nonzero(truth["brows"] & (xx < N / 2))
    tx, ty = bx.min(), by[bx == bx.min()].mean()  # the brow's outer tail
    rng = np.random.default_rng(7)
    for i in range(8):  # strands of the brow's tail, out past the brow mask, side by side
        x0, y0_ = tx + rng.uniform(-2, 2), ty + 4 * (i - 3.5)
        t = np.linspace(0, 1, 40)
        px, py = x0 - t * 0.12 * iod, y0_ + t * 0.03 * iod
        hairs[np.clip(py.astype(int), 0, N - 1), np.clip(px.astype(int), 0, N - 1)] = True
    hairs &= truth["skin"]
    assert hairs.sum() > 40
    img = (img * np.where(hairs, 0.45, 1.0)[..., None]).astype(np.float32)
    masks = portrait_masks(img, [Face.from_landmarks(lm)])
    out = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    base = render(img, EditParams(), masks=masks)
    import cv2

    ring = cv2.dilate(hairs.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    ring &= ~cv2.dilate(hairs.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    def contrast(x):
        y = np.log2(luminance(x) + 1e-6)
        return float(np.median(y[ring]) - np.median(y[hairs]))
    assert contrast(out) >= 0.85 * contrast(base)


def test_tiled_matches_whole():
    img, _, masks, *_ = _rough_scene(edge=True)
    p = EditParams(retouch={"skin_refine": 0.8})
    np.testing.assert_allclose(render(img, p, masks=masks, tile=160),
                               render(img, p, masks=masks, tile=0), atol=2e-4)


def test_missing_masks_warn_and_skip():
    img, *_ = _rough_scene()
    with pytest.warns(UserWarning):
        out = render(img, EditParams(retouch={"skin_refine": 0.8}))
    np.testing.assert_array_equal(out, render(img, EditParams()))


def test_roughness_is_measured_and_falls():
    img, _, masks, *_ = _rough_scene()
    before = measure_portrait_tone(img, masks)
    out = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    after = measure_portrait_tone(out, masks)
    assert "skin_roughness" in before
    assert after["skin_roughness"] < before["skin_roughness"]


def test_refined_cleanup_is_the_strongest_level():
    """yi 2026-12-28: a very polished, high-end level; natural and commercial stay."""
    from lumora.ai.portrait_looks import RECIPES

    com, ref = RECIPES["cleanup_commercial"], RECIPES["cleanup_refined"]
    c, r = com.adjustments["retouch"], ref.adjustments["retouch"]
    assert set(c) <= set(r) and r["skin_refine"] > c["skin_refine"]
    # the approved finals of 2026-12-29: 0.85 was waxy, pores and grain do the rest
    assert r["skin_refine"] <= 0.5 and r["pore_refine"] > 0 and r["skin_grain"] > 0
    assert r["blemish_removal"] >= c["blemish_removal"]
    # where it works: rough lit cheeks and temples most, the nose (its edges shape the
    # face) and the area round the mouth little
    regions = r["skin_refine_regions"]
    assert regions["nose"] < regions.get("cheekbones", 1.0) and regions["nose"] <= 0.5
    assert regions["under_eyes"] <= 0.5  # the lower lids shape the eyes (9390)
    assert RECIPES["cleanup_natural"].adjustments["retouch"].get("skin_refine", 0) == 0
    ref.params()


def test_cleanup_strengths_stand_in_one_place():
    """The guide said 0.45, the recipe 0.85: an AI got two answers. The numbers stand in the
    library files only; the instructions quote those files and no text gives its own."""
    import re
    from pathlib import Path

    import lumora
    from lumora.ai.portrait_looks import RECIPES, cleanup_levels
    from lumora.ai.prompts import portrait_guide
    from lumora.core.params import RetouchParams

    quoted, guide = cleanup_levels(), portrait_guide()
    assert quoted in guide
    for name in ("cleanup_natural", "cleanup_commercial", "cleanup_refined", "cleanup_coarse"):
        assert name in quoted
        assert f'"skin_refine": {RECIPES[name].adjustments["retouch"]["skin_refine"]}' in quoted
    texts = {"guide": guide.replace(quoted, "")}
    for f in (Path(lumora.__file__).parent / "playbooks").rglob("*.toml"):
        texts[f.name] = f.read_text(encoding="utf-8")
    for field in ("blemish_removal", "skin_refine", "pore_refine", "skin_grain"):
        texts[field] = f"{field} " + RetouchParams.model_fields[field].description.split(
            "0..1")[0]
        for where, text in texts.items():
            own = re.findall(rf"{field}\b[^.;,\n]{{0,24}}?\b[01]\.\d+", text)
            assert not own, (where, own)
    for field in ("skin_refine", "pore_refine", "skin_grain"):
        assert not re.search(r"\d\.\d", texts[field]), field


def test_smooth_skin_is_left_alone():
    """yi 2026-12-28 (round 3): refined was one strength over the whole face and features
    ran together. Work only where the skin needs it: plain skin, as even as the face's
    own, keeps both its pores and its light and shade."""
    img, truth, masks, patch, _, iod = _rough_scene()
    out = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    base = render(img, EditParams(), masks=masks)
    y0, y1 = np.log2(luminance(base) + 1e-6), np.log2(luminance(out) + 1e-6)
    lm = truth["landmarks"]
    yy, xx = np.mgrid[0:N, 0:N]
    plain = (np.hypot(xx - lm["eye_right"][0] * N, yy - (lm["eye_right"][1] * N
                                                          + 0.55 * iod)) < 0.15 * iod)
    plain &= truth["skin"]
    import cv2

    for a, b in ((0.0, 0.006), (0.006, 0.02), (0.02, 0.08)):
        def band(y, a=a, b=b):
            lo = cv2.GaussianBlur(y, (0, 0), b * FS)
            return (y if a == 0 else cv2.GaussianBlur(y, (0, 0), a * FS)) - lo
        assert float(band(y1)[plain].std()) == pytest.approx(float(band(y0)[plain].std()),
                                                            rel=0.08), (a, b)


def test_strength_by_region():
    """The AI (or a recipe) sets the strength per region: 0 leaves a region as it is."""
    img, truth, masks, patch, *_ = _rough_scene()
    base = render(img, EditParams(), masks=masks)
    on = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    off = render(img, EditParams(retouch={"skin_refine": 0.9,
                                          "skin_refine_regions": {"cheekbones": 0.0}}),
                 masks=masks)
    cheek = (masks["cheekbones"] > 0.999) & patch
    assert cheek.sum() > 50
    assert np.abs(on[cheek] - base[cheek]).max() > 0.01
    np.testing.assert_allclose(off[cheek], base[cheek], atol=2e-3)
    elsewhere = patch & (masks["cheekbones"] < 1e-3)
    if elsewhere.any():
        np.testing.assert_allclose(off[elsewhere], on[elsewhere], atol=2e-4)


def test_rough_regions_are_measured():
    """stats.portrait says where the skin is rough, so the AI can choose regions."""
    img, truth, masks, patch, *_ = _rough_scene()
    m = measure_portrait_tone(img, masks)
    regions = m["skin_regions"]
    assert {"forehead", "cheekbones", "nose", "jaw"} <= set(regions)
    rough = regions["cheekbones"]["roughness"]
    assert rough > regions["forehead"]["roughness"]


def test_features_kept_is_measured_and_warns():
    """A second number against over-smoothing: how much of the features' definition and
    the face's modelling an edit keeps against the original (roughness alone rewards
    plastic skin)."""
    import cv2

    from lumora.ai.checks import run_checks
    from lumora.single.portrait_tone import portrait_kept

    img, truth, masks, *_ = _rough_scene()
    same = portrait_kept(img, img, masks)
    assert same["detail_lost_pct"] == pytest.approx(0, abs=0.5)
    assert same["modelling_lost_pct"] == pytest.approx(0, abs=0.5)
    soft = np.stack([cv2.GaussianBlur(img[..., k], (0, 0), 0.012 * FS) for k in range(3)], -1)
    soft = np.where(truth["skin"][..., None], soft, img).astype(np.float32)
    lost = portrait_kept(img, soft, masks)
    assert lost["detail_lost_pct"] > 40
    assert any("definition" in w for w in run_checks({"portrait": lost}))
    assert not run_checks({"portrait": same})


def test_raised_bumps_on_an_edge_of_light_flatten():
    """Mac, 9369 round 3: the claw-shaped cluster of raised bumps on the temple's
    light/shade edge stayed plainly visible; heals refuse spots on that edge. Their
    bright domes flatten, the edge stays."""
    img, truth, masks, _, ex, iod = _rough_scene(edge=True)
    lm = truth["landmarks"]
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    rng = np.random.default_rng(11)
    cy = lm["eye_right"][1] * N + 0.55 * iod
    dome = np.zeros((N, N), np.float32)
    centres = [(ex - rng.uniform(0.01, 0.06) * iod, cy + rng.uniform(-0.15, 0.15) * iod)
               for _ in range(10)]
    for bx, by in centres:  # bright, raised, lit side right by the edge
        dome = np.maximum(dome, np.exp(-((xx - bx) ** 2 + (yy - by) ** 2)
                                       / (2 * (0.012 * FS) ** 2)))
    img = (img * np.exp2(0.8 * dome * truth["skin"])[..., None]).astype(np.float32)
    base = render(img, EditParams(), masks=masks)
    out = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    y0, y1 = np.log2(luminance(base) + 1e-6), np.log2(luminance(out) + 1e-6)
    top = dome > 0.7
    ring = (dome > 0.05) & (dome < 0.2) & (xx < ex - 3)
    lift0 = float(np.median(y0[top]) - np.median(y0[ring]))
    lift1 = float(np.median(y1[top]) - np.median(y1[ring]))
    assert lift1 < 0.6 * lift0, (lift0, lift1)
    rows = slice(int(cy + 0.25 * iod), int(cy + 0.4 * iod))  # below the bumps
    a, b = int(ex - 0.08 * iod), int(ex + 0.08 * iod)
    s0 = float(np.median(y0[rows, a] - y0[rows, b]))
    s1 = float(np.median(y1[rows, a] - y1[rows, b]))
    assert s1 == pytest.approx(s0, rel=0.1)


def test_brow_tail_and_the_rest_of_the_skin_have_strengths():
    """Mac round 4 (9369): lowering forehead changed no pixel, as the temple and the brow's
    tail are in no region; the AI could not spare the brow tail without the temple. Regions
    "brow_tail" (skin by the brows) and "rest" (skin in no other region) have their own."""
    img, truth, masks, *_ = _rough_scene()
    import cv2

    on = render(img, EditParams(retouch={"skin_refine": 0.9}), masks=masks)
    base = render(img, EditParams(), masks=masks)
    fs = FS
    k = 2 * round(0.06 * fs) + 1
    near = cv2.dilate((masks["brows"] > 0.3).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    tail = near & truth["skin"] & (masks["brows"] < 0.01)
    off = render(img, EditParams(retouch={"skin_refine": 0.9,
                                          "skin_refine_regions": {"brow_tail": 0.0}}),
                 masks=masks)
    inner = cv2.erode(tail.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert np.abs(on[inner] - base[inner]).max() > 1e-3
    np.testing.assert_allclose(off[inner], base[inner], atol=3e-3)
    named = np.maximum.reduce([masks[r] for r in ("forehead", "cheekbones", "nose", "jaw",
                                                  "under_eyes", "smile_lines")])
    rest = truth["skin"] & (named < 1e-3) & ~near
    rest = cv2.erode(rest.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    off = render(img, EditParams(retouch={"skin_refine": 0.9,
                                          "skin_refine_regions": {"rest": 0.0}}),
                 masks=masks)
    assert rest.sum() > 30
    np.testing.assert_allclose(off[rest], base[rest], atol=3e-3)


def test_lashes_and_folds_do_not_read_as_rough_skin():
    """Mac round 4 (9390): skin_regions read lashes and folds as roughness (under_eyes
    1.74), which would have the AI smooth the lower lids hardest."""
    img, truth, masks, *_ = _rough_scene()
    plain = measure_portrait_tone(img, masks)["skin_regions"]["under_eyes"]["roughness"]
    lm, iod = truth["landmarks"], _iod(truth)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    lash = np.zeros((N, N), bool)
    for e in ("eye_left", "eye_right"):  # lower lashes: short dark strokes under each eye
        ex, ey = lm[e][0] * N, lm[e][1] * N
        for i in range(14):
            x0 = ex + (i - 6.5) * 0.03 * iod
            t = np.linspace(0, 1, 8)
            lash[np.clip((ey + 0.1 * iod + t * 0.05 * iod).astype(int), 0, N - 1),
                 np.clip((x0 + t * 0.01 * iod).astype(int), 0, N - 1)] = True
    img2 = (img * np.where(lash & truth["skin"], 0.4, 1.0)[..., None]).astype(np.float32)
    lashy = measure_portrait_tone(img2, masks)["skin_regions"]["under_eyes"]["roughness"]
    assert lashy < max(1.3, plain * 1.15), (plain, lashy)


def test_a_small_rough_patch_shows_in_its_region():
    """Mac round 5 (9369): every region read below 1 although the temple is the roughest
    skin: a median hides a small rough patch. Shares count face skin only (9362's "rest"
    read 149 % of the face)."""
    img, truth, masks, *_ = _rough_scene()
    plain = measure_portrait_tone(img, masks)["skin_regions"]
    fh = (masks["forehead"] > 0.5) & truth["skin"]
    ys, xs = np.nonzero(fh)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    # a patch about a fifth of the forehead, at one end
    cx, cy = np.percentile(xs, 25), np.median(ys)
    r = 0.5 * np.sqrt(fh.sum() / np.pi)
    patch = (np.hypot(xx - cx, yy - cy) < r) & fh
    assert 0.1 < patch.sum() / fh.sum() < 0.3
    rng = np.random.default_rng(5)
    rough = np.exp(rng.normal(0, 0.15, (N, N)) * patch)[..., None]
    regions = measure_portrait_tone((img * rough).astype(np.float32), masks)["skin_regions"]
    assert regions["forehead"]["roughness"] > 1.3, regions["forehead"]
    assert regions["forehead"]["roughness"] > 1.3 * plain["forehead"]["roughness"]
    assert all(r["roughness"] < 1.3 for n, r in plain.items()), plain
    assert sum(r["pct_of_face"] for r in plain.values()) <= 101, plain


def test_a_fading_brow_tail_past_the_old_brow_mask_stays():
    """Mac round 5 (9369, 300 %): the brow's faint outer tail, sparse hairs on skin, lay
    past the brow mask (an ellipse placed from the eyes, below the real brow), and refine
    wiped it; brow_tail 0 moved no pixel on it. The brow mask follows the brow the photo
    shows, and the hairs past its end are kept as hairs."""
    import cv2

    img, truth = portrait_scene(N, N, light_ev=0.0, brow_arc=True)
    rng = np.random.default_rng(3)
    img = img * np.exp(rng.normal(0, 0.04, (N, N)) * truth["skin"])[..., None]
    lm, iod = truth["landmarks"], _iod(truth)
    hairs = np.zeros((N, N), bool)
    ys, xs = np.nonzero(truth["brows"] & (np.arange(N)[None, :] < N / 2))
    tx = xs.min()
    ty = ys[xs < tx + 3].mean()
    for i in range(6):  # sparse strands running on from the tail, along the brow
        t = np.linspace(0, 1, 50)
        y0_ = ty + 4 * (i - 2.5)
        px, py = tx + 6 - t * 0.12 * iod, y0_ + t * (0.02 + 0.01 * i) * iod
        hairs[np.clip(py.astype(int), 0, N - 1), np.clip(px.astype(int), 0, N - 1)] = True
    hairs &= truth["skin"]
    assert hairs.sum() > 50
    img = (img * np.where(hairs, 0.7, 1.0)[..., None]).astype(np.float32)
    masks = portrait_masks(img, [Face.from_landmarks(lm)])
    out = render(img, EditParams(retouch={"skin_refine": 1.0}), masks=masks)
    base = render(img, EditParams(), masks=masks)
    ring = cv2.dilate(hairs.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    ring &= ~cv2.dilate(hairs.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    def contrast(x):
        y = np.log2(luminance(x) + 1e-6)
        return float(np.median(y[ring]) - np.median(y[hairs]))
    assert contrast(out) >= 0.85 * contrast(base), (contrast(out), contrast(base))
