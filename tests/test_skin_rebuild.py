"""yi 2026-12-29 (9369): the temple's acne was still obvious after the refined cleanup.
Heals leave a dense field of bumps alone (healed bump by bump it reads mottled), and
skin_refine only evens texture toward the face's own. retouch.skin_rebuild takes an area
the AI marks and rebuilds the light under it from the skin round the bumps: the bumps'
relief and colour go, pores stay, an edge of light and hairs keep their place."""

import cv2
import numpy as np

from lumora.ai.plan import EditPlan, apply_plan
from lumora.core.color import luminance
from lumora.core.params import EditParams, RetouchParams, SkinRebuildArea
from lumora.masks.portrait import Face, portrait_masks
from lumora.single.render import render
from tests.synthetic import portrait_scene

N = 1024  # bumps a few px across, as on a real face; pores finer
FS = 0.4 * N  # the scene's face size, sqrt(face area)


def _iod(truth):
    lm = truth["landmarks"]
    return np.hypot(lm["eye_right"][0] - lm["eye_left"][0],
                    lm["eye_right"][1] - lm["eye_left"][1]) * N


def _ly(x):
    return np.log2(np.maximum(luminance(x), 1e-6))


def _scene(edge=True, hairs=False):
    """Pores on the skin; on the left cheek a dense field of raised bumps (a lit side, a
    shaded side) and dark pits, with (`edge`) a soft-hard light/shade boundary through
    the middle of it, as on 9369's temple. Returns the bumpy image, the same image
    without the bumps, truth, masks, the field (centre, radius in px) and hair lines."""
    img, truth = portrait_scene(N, N, light_ev=0.0)
    rng = np.random.default_rng(5)
    clean = img * np.exp(rng.normal(0, 0.04, (N, N)) * truth["skin"])[..., None]
    lm, iod = truth["landmarks"], _iod(truth)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    cx, cy = lm["eye_left"][0] * N, lm["eye_left"][1] * N + 0.55 * iod
    r = 0.2 * iod
    if edge:
        step = 1 / (1 + np.exp(-(xx - cx) / 1.5))  # the shade side on the image right
        clean = clean * (1 - 0.55 * step * truth["skin"])[..., None]
    sig = 0.006 * FS
    relief = np.zeros((N, N), np.float32)
    for _ in range(40):  # about as dense as 9369's temple: skin between the bumps
        bx, by = cx + rng.uniform(-0.8, 0.8) * r, cy + rng.uniform(-0.8, 0.8) * r
        g = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * sig * sig))
        relief += -((xx - bx) + (yy - by)) / sig * g * 0.3 + 0.1 * g  # lit and shaded side
    for _ in range(12):  # pits: small dark dots
        bx, by = cx + rng.uniform(-0.8, 0.8) * r, cy + rng.uniform(-0.8, 0.8) * r
        relief -= 0.5 * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * (0.8 * sig) ** 2))
    field = np.hypot(xx - cx, yy - cy) < r
    relief *= field & truth["skin"]
    bumpy = clean * np.exp(relief)[..., None]
    lines = np.zeros((N, N), np.uint8)
    if hairs:  # thin dark hairs across the field (the temple's short hair)
        for k in range(3):
            x0 = int(cx - 0.6 * r + k * 0.5 * r)
            cv2.line(lines, (x0, int(cy - 0.9 * r)), (x0 + 25, int(cy + 0.9 * r)), 1, 1)
        hair = lines[..., None] > 0
        bumpy = np.where(hair, bumpy * 0.35, bumpy)
        clean = np.where(hair, clean * 0.35, clean)
    bumpy, clean = bumpy.astype(np.float32), clean.astype(np.float32)
    masks = portrait_masks(bumpy, [Face.from_landmarks(lm)])
    return bumpy, clean, truth, masks, (cx, cy, r), lines > 0


def _area(cx, cy, r, strength=1.0):
    return SkinRebuildArea(x=cx / N, y=cy / N, radius=1.1 * r / N, strength=strength)


def _rebuilt(img, masks, *areas):
    return render(img, EditParams(retouch=RetouchParams(skin_rebuild=list(areas))),
                  masks=masks)


def test_default_is_identity():
    assert RetouchParams().skin_rebuild == []
    img, _, _, masks, (cx, cy, r), _ = _scene()
    base = render(img, EditParams(), masks=masks)
    np.testing.assert_array_equal(_rebuilt(img, masks, _area(cx, cy, r, 0.0)), base)


def test_a_bump_field_is_rebuilt_from_the_skin_round_it():
    img, clean, truth, masks, (cx, cy, r), _ = _scene()
    out = _rebuilt(img, masks, _area(cx, cy, r))
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    inner = (d < 0.7 * r) & truth["skin"]  # inside the area's fade
    on_edge = np.abs(xx - cx) < 0.01 * FS  # the edge of light through the field

    def low(x):  # the bumps' scale and up: relief, light, the edge
        return cv2.GaussianBlur(_ly(x), (0, 0), 0.004 * FS)

    before = np.abs(low(img) - low(clean))
    after = np.abs(low(out) - low(clean))
    p95 = lambda e, sel: float(np.percentile(e[sel], 95))  # noqa: E731
    assert p95(after, inner & ~on_edge) < 0.35 * p95(before, inner & ~on_edge), "bumps stay"
    # on the edge itself bumps are only partly taken out, and nothing gets worse
    assert p95(after, inner & on_edge) < 0.9 * p95(before, inner & on_edge)

    def pores(x):
        y = _ly(x)
        return y - cv2.GaussianBlur(y, (0, 0), 1.0)

    kept = np.sqrt((pores(out)[inner] ** 2).mean()) / np.sqrt((pores(clean)[inner] ** 2).mean())
    assert kept > 0.6, "pores were wiped"
    far = d > 1.1 * r + 0.06 * FS
    assert np.abs(_ly(out) - _ly(img))[far].max() < 1e-4


def test_the_edge_of_light_through_it_keeps_its_place_and_hardness():
    img, clean, truth, masks, (cx, cy, r), _ = _scene()
    out = _rebuilt(img, masks, _area(cx, cy, r))
    rows = slice(int(cy - 0.5 * r), int(cy + 0.5 * r))
    cols = slice(int(cx - 0.5 * r), int(cx + 0.5 * r))

    def profile(x):
        return np.median(_ly(x)[rows, cols], axis=0)

    want, got = profile(clean), profile(out)
    mid = (want[:5].mean() + want[-5:].mean()) / 2
    at = lambda p: float(np.interp(mid, -p, np.arange(p.size)))  # noqa: E731 (falls)
    assert abs(at(got) - at(want)) < 1.0
    slope = lambda p: float(np.abs(np.diff(p)).max())  # noqa: E731
    assert slope(got) > 0.7 * slope(want), "the edge went soft"


def test_hairs_across_it_stay():
    img, clean, truth, masks, (cx, cy, r), lines = _scene(edge=False, hairs=True)
    out = _rebuilt(img, masks, _area(cx, cy, r))
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    on = lines & (np.hypot(xx - cx, yy - cy) < 0.8 * r)
    beside = cv2.dilate(lines.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    beside &= ~cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    beside &= np.hypot(xx - cx, yy - cy) < 0.8 * r

    def depth(x):
        y = _ly(x)
        return float(np.median(y[beside]) - np.median(y[on]))

    assert depth(out) > 0.8 * depth(clean)


def test_the_area_is_skin_only():
    """Nothing off the skin moves: an area reaching over the eye leaves the eye."""
    img, _, truth, masks, (cx, cy, r), _ = _scene()
    lm = truth["landmarks"]
    ex, ey = lm["eye_left"][0] * N, lm["eye_left"][1] * N
    out = _rebuilt(img, masks, SkinRebuildArea(x=ex / N, y=ey / N, radius=0.06))
    eye = truth["eyes"]
    assert np.abs(_ly(out) - _ly(img))[eye].max() < 0.02


def test_a_model_marks_areas_through_the_plan():
    plan = EditPlan.model_validate({"adjustments": {"retouch": {"skin_rebuild": [
        {"x": 0.3, "y": 0.4, "radius": 0.5},  # too wide: clamped
        {"x": 1.4, "y": -0.2, "radius": 0.02, "strength": 2},  # clamped into range
        "not an area",
    ] + [{"x": 0.5, "y": 0.5, "radius": 0.01}] * 10}}})
    params, warns = apply_plan(EditParams(), plan)
    areas = params.retouch.skin_rebuild
    from lumora.core.params import MAX_REBUILD_AREAS, MAX_REBUILD_RADIUS

    assert len(areas) == MAX_REBUILD_AREAS
    assert areas[0].radius == MAX_REBUILD_RADIUS
    assert (areas[1].x, areas[1].y, areas[1].strength) == (1.0, 0.0, 1.0)
    assert any("skin_rebuild" in w for w in warns)


def test_coverage_says_how_much_of_an_area_is_on_the_skin():
    """e0e73: the fitted brow band ran across the temple and cut the skin there out of
    the skin mask, so the rebuild left the bumps without a word."""
    from lumora.single.retouch.skin_rebuild import ON_SKIN, rebuild_coverage

    img, _, truth, masks, (cx, cy, r), _ = _scene()
    lm = truth["landmarks"]
    ex, ey = lm["eye_left"][0] * N, lm["eye_left"][1] * N
    cheek, eye = _area(cx, cy, r), SkinRebuildArea(x=ex / N, y=ey / N, radius=0.02)
    on_cheek, on_eye = rebuild_coverage([cheek, eye], masks, N, N)
    assert on_cheek > 0.95 and on_eye < ON_SKIN
    cut = dict(masks, skin=np.where(np.hypot(*np.mgrid[0:N, 0:N][::-1] - np.array(
        [cx, cy])[:, None, None]) < r, 0.3, masks["skin"]).astype(np.float32))
    assert rebuild_coverage([cheek], cut, N, N)[0] < ON_SKIN
    assert rebuild_coverage([cheek], None, N, N) == [None]


def test_a_lit_fields_sparkle_keeps_its_colour_and_texture():
    """e0e73 temple (2026 batch): an area on the light/shade edge over a pit, the lit side
    sparkling, left a flat grey-pink disc with the median's cells in it. The colour was
    rebuilt from the median everywhere, not only under the bumps, so the skin's own
    fine colour went, and one texture spread for both sides of the edge (the shade's
    calm one) clipped the lit sparkle. Skin between the bumps keeps its colour, and each
    side keeps its own texture."""
    img, clean, truth, masks, (cx, cy, r), _ = _scene()
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    skin = truth["skin"]
    lit = (xx < cx - 0.03 * FS) & skin
    # the skin's own colour at pore scale, and a coarse sparkle on the lit side only
    hue = cv2.GaussianBlur(rng.normal(0, 1, (N, N)).astype(np.float32), (0, 0), 1.0)
    hue = 0.04 * hue / hue.std() * skin
    spark = cv2.GaussianBlur(rng.normal(0, 1, (N, N)).astype(np.float32), (0, 0), 1.0)
    spark = 0.25 * spark / spark.std() * lit
    tint = np.stack([np.exp(hue + spark), np.exp(spark), np.exp(-hue + spark)], -1)
    img, clean = (img * tint).astype(np.float32), (clean * tint).astype(np.float32)
    out = _rebuilt(img, masks, _area(cx, cy, r))
    d = np.hypot(xx - cx, yy - cy)
    inner = (d < 0.7 * r) & skin & (np.abs(xx - cx) > 0.03 * FS)

    def fine(x):
        return x - cv2.GaussianBlur(x, (0, 0), 0.003 * FS)

    def rg(x):
        return np.log(np.maximum(x[..., 0], 1e-6) / np.maximum(x[..., 1], 1e-6))

    colour = float(fine(rg(out))[inner].std()) / float(fine(rg(clean))[inner].std())
    assert colour > 0.7, "the skin's own colour went flat"
    on = inner & lit
    texture = float(fine(_ly(out))[on].std()) / float(fine(_ly(clean))[on].std())
    assert texture > 0.7, "the lit sparkle was clipped"
