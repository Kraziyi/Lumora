"""Finding and cutting out things (#118, #124): detector decoding, points to masks, the sky,
and named masks in an edit. The models are replaced by simple stand-ins; no weights needed."""

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.core.color import srgb_to_work
from lumora.core.image import srgb_to_linear
from lumora.core.params import GeometryParams
from lumora.masks import objects, segment, sky


def lin(srgb):
    return srgb_to_work(srgb_to_linear(np.asarray(srgb, np.float32))).astype(np.float32)


def discs(h=300, w=400):
    """Two red discs and a yellow one on blue-grey."""
    img = np.full((h, w, 3), (0.3, 0.35, 0.45), np.float32)
    truth = []
    for c, r, col in (((100, 150), 50, (0.8, 0.1, 0.1)), ((300, 100), 40, (0.8, 0.1, 0.1)),
                      ((300, 230), 30, (0.9, 0.8, 0.1))):
        cv2.circle(img, c, r, col, -1)
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, c, r, 1, -1)
        truth.append(m > 0)
    return lin(img), truth


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


@pytest.fixture
def flood(monkeypatch):
    """Stand-in for the segmentation model: the connected area of the same colour, a shrunken
    version of it and the whole picture; the model likes the middle one best."""
    def candidates(small, coords, labels):
        h, w = small.shape[:2]
        if labels[0] == 2:  # box: its centre
            x, y = coords[:2].mean(0)
        else:
            x, y = coords[0]
        p = (min(w - 1, int(x)), min(h - 1, int(y)))
        m = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill((small * 255).astype(np.uint8).copy(), m, p, 0, (9,) * 3, (9,) * 3,
                      4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
        m = m[1:-1, 1:-1]
        part = cv2.erode(m, np.ones((15, 15), np.uint8))
        return np.stack([part, m, np.ones_like(m)]) * 2.0 - 1.0, np.array([0.5, 0.9, 0.7])

    monkeypatch.setattr(segment, "_candidates", candidates)
    monkeypatch.setattr(segment, "ready", lambda: True)


# ---- detector -----------------------------------------------------------------------------

class FakeNet:
    """Answers with one bird box (in input pixels) per run."""

    def __init__(self, boxes):
        self.boxes = boxes

    def setInput(self, blob):
        assert blob.shape == (1, 3, 640, 640)

    def forward(self):
        out = np.zeros((1, 8400, 85), np.float32)
        for k, (cx, cy, w, h, cls, score) in enumerate(self.boxes):
            gx, gy = int(cx // 8), int(cy // 8)
            row = out[0, gy * 80 + gx + k]
            gx += k
            row[:4] = cx / 8 - gx, cy / 8 - gy, np.log(w / 8), np.log(h / 8)
            row[4], row[5 + cls] = 1.0, score
        return out


@pytest.fixture
def detector(monkeypatch, tmp_path):
    def use(boxes):
        (tmp_path / "yolox_s.onnx").write_bytes(b"x")
        monkeypatch.setattr(objects, "model_path", lambda: tmp_path / "yolox_s.onnx")
        monkeypatch.setattr(objects, "_net", lambda path: FakeNet(boxes))
    return use


def test_detections_are_mapped_back_to_the_photo(detector):
    bird = objects.COCO.index("bird")
    # 800 x 400 photo -> 640 x 320 input; the box repeats once and must be merged
    detector([(320, 160, 160, 80, bird, 0.9), (322, 161, 160, 80, bird, 0.6),
              (100, 60, 40, 40, bird, 0.2)])
    objs, by = objects.detect_objects(np.full((400, 800, 3), 0.2, np.float32))
    assert by == "model" and [o.label for o in objs] == ["bird"]
    assert objs[0].box == pytest.approx((0.375, 0.375, 0.25, 0.25), abs=0.002)


def test_without_weights_nothing_is_invented(monkeypatch, tmp_path):
    monkeypatch.setattr(objects, "model_path", lambda: tmp_path / "missing.onnx")
    img = np.full((50, 50, 3), 0.2, np.float32)
    assert objects.detect_objects(img) == ([], "none")
    assert objects.detect_objects(img, "rule") == ([], "disabled")


def test_main_subject_is_large_central_and_alive():
    F = objects.Found
    far_bird = F("bird", 0.9, (0.0, 0.0, 0.05, 0.05))
    bird = F("bird", 0.8, (0.4, 0.4, 0.2, 0.3))
    bench = F("bench", 0.9, (0.3, 0.6, 0.5, 0.3))
    assert objects.main_subject([far_bird, bird, bench]) is bird
    assert objects.main_subject([]) is None


def test_object_mask_without_the_model_cuts_out_the_object():
    img, truth = discs()
    m = objects.object_mask(img, (0.12, 0.32, 0.26, 0.36), backend="rule")
    assert m.shape == img.shape[:2] and iou(m > 0.5, truth[0]) > 0.93
    assert m[truth[1] | truth[2]].max() == 0


# ---- points to masks -------------------------------------------------------------------------

def test_points_are_joined_and_excluded_things_left_out(flood):
    img, t = discs()
    a, b, c = (0.25, 0.5), (0.75, 1 / 3), (0.75, 0.767)
    assert iou(segment.segment(img, [a]) > 0.5, t[0]) > 0.97
    assert iou(segment.segment(img, [a, c]) > 0.5, t[0] | t[2]) > 0.97
    back = segment.segment(img, [(0.5, 0.05)]) > 0.5
    assert iou(back, ~(t[0] | t[1] | t[2])) > 0.97
    assert iou(segment.segment(img, box=(0.1, 0.3, 0.3, 0.4)) > 0.5, t[0]) > 0.97
    # a point on the edge of two things: the guess holding an excluded point loses
    assert not (segment.segment(img, [a], [b]) > 0.5)[t[1]].any()


def test_points_outside_or_missing_are_errors(flood):
    img, _ = discs()
    with pytest.raises(ValueError, match="outside"):
        segment.segment(img, [(1.2, 0.5)])
    with pytest.raises(ValueError, match="at least one"):
        segment.segment(img)


@pytest.mark.parametrize("off", [-2, 2])
def test_the_edge_is_laid_on_the_photo(off):
    """A segmentation two pixels off would leave a rim once one side is darkened."""
    h, w, r = 400, 600, 120
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - 300, yy - 200)
    true = np.clip(r + 0.5 - d, 0, 1)
    img = lin(true[..., None] * (0.8, 0.7, 0.6) + (1 - true[..., None]) * (0.2, 0.3, 0.5))
    m = segment.full_size((d < r + off).astype(np.float32), img)
    assert np.abs(m - true).max() < 0.15
    flat = np.full_like(img, 0.2)  # no edge to find: stay where the model put it
    m = segment.full_size((d < r + off).astype(np.float32), flat)
    assert iou(m > 0.5, d < r + off) > 0.98


# ---- sky -------------------------------------------------------------------------------------

def tower_scene(kind="blue", h=300, w=450):
    """Sky with soft clouds, dark hills, a white tower, dark water that mirrors the sky."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    top = {"blue": (0.35, 0.5, 0.75), "grey": (0.72, 0.72, 0.75), "dusk": (0.75, 0.5, 0.4)}[kind]
    img = np.ones((h, w, 3), np.float32) * top
    cloud = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 12)
    img += np.clip(cloud / cloud.std(), 0, 2)[..., None] * 0.07
    ridge = 170 + 15 * np.sin(xx / 40)
    truth = yy < ridge
    ground = 0.16 + 0.06 * rng.normal(0, 1, (h, w)).astype(np.float32)
    img[~truth] = (ground[..., None] * (0.9, 1.1, 0.7))[~truth]
    img[260:] = np.array(top) * 0.75
    tower = (np.abs(xx - 225) < 12) & (yy > 60) & (yy < ridge)
    img[tower] = (0.9, 0.88, 0.82)
    return lin(np.clip(img, 0, 1)), truth & ~tower


@pytest.mark.parametrize("kind", ["blue", "grey", "dusk"])
def test_sky_without_a_model(kind):
    img, truth = tower_scene(kind)
    m = cv2.resize(sky.sky_rule(img), truth.shape[::-1]) > 0.5
    assert iou(m, truth) > 0.88 and not m[260:].any()


@pytest.mark.parametrize("kind", ["blue", "grey", "dusk"])
def test_sky_with_the_model(kind, monkeypatch):
    img, truth = tower_scene(kind)

    def candidates(small, coords, labels):
        t = cv2.resize(truth.astype(np.float32), small.shape[1::-1]) > 0.5
        everything = np.ones_like(t)
        cloud = np.zeros_like(t)
        cloud[:20, :20] = True
        return np.stack([cloud, t, everything]) * 2.0 - 1, np.array([0.99, 0.2, 0.9])

    monkeypatch.setattr(segment, "_candidates", candidates)
    assert iou(sky.sky_model(img) > 0.5, truth) > 0.97


def test_leaves_and_dark_rooms_have_no_sky():
    from lumora.masks.semantic import compute_masks

    rng = np.random.default_rng(0)
    leaves = np.clip(cv2.GaussianBlur(rng.normal(0.4, 0.5, (200, 300, 3)).astype(np.float32),
                                      (0, 0), 3) * (0.6, 1.1, 0.5), 0, 1)
    ms = compute_masks(lin(leaves), backend="rule")
    assert "sky" not in ms.masks and "foreground" not in ms.masks and "depth" in ms.masks
    asked = compute_masks(lin(leaves), ["sky", "foreground"], backend="rule")
    assert asked.masks["sky"].max() == 0 and asked.masks["foreground"].min() == 1


# ---- in an edit --------------------------------------------------------------------------------

@pytest.mark.parametrize("geo", [GeometryParams(), GeometryParams(rotate_deg=7.0),
                                 GeometryParams(rotate_deg=-4.0, crop=(0.1, 0.2, 0.7, 0.6),
                                                flip_h=True)])
def test_points_on_the_edited_view_reach_the_source(geo):
    from lumora.single.lens import apply_geometry, source_points

    h, w = 300, 400
    img = np.zeros((h, w, 3), np.float32)
    cv2.circle(img, (180, 140), 4, (1, 1, 1), -1)
    out = apply_geometry(img, geo)[..., 0]
    yy, xx = np.mgrid[0:out.shape[0], 0:out.shape[1]] + 0.5
    at = [(out * xx).sum() / out.sum() / out.shape[1], (out * yy).sum() / out.sum() / out.shape[0]]
    x, y = source_points(np.array([at]), geo, w, h)[0]
    assert (x * w, y * h) == (pytest.approx(180.5, abs=1), pytest.approx(140.5, abs=1))


def test_a_cut_out_mask_becomes_a_local_target(flood, tmp_path):
    from lumora.ai.session import EditSession
    from lumora.core.io import write_tiff16

    img, t = discs()
    path = tmp_path / "p.tif"
    write_tiff16(img, path)
    run_tool("set_geometry", {"input_path": str(path), "crop": [0.0, 0.25, 0.5, 0.5]})
    res = run_tool("segment_object", {"input_path": str(path), "name": "ball",
                                      "points": [[0.5, 0.5]]})
    assert res["images"] and res["coverage_pct"] == pytest.approx(100 * t[0].mean(), abs=0.5)
    s = EditSession.open(path)  # a new process finds it again
    assert iou(s.masks()["ball"] > 0.5, t[0]) > 0.97
    req = run_tool("prepare_edit", {"input_path": str(path)})
    assert '"ball"' in req["message"]
    sub = run_tool("submit_edit", {"request": req["request"], "plan": {"local": [
        {"target": "ball", "adjustments": {"tone": {"exposure_ev": 1.0}}}]}})
    assert sub["params"]["local"][0]["mask"] == "ball" if "params" in sub else sub["head"]
    assert run_tool("segment_object", {"input_path": str(path), "name": "ball",
                                       "remove": True}) == {"removed": "ball"}
    assert "ball" not in EditSession.open(path).masks()
    for bad in ({"name": "../x", "points": [[0.5, 0.5]]}, {"name": "a"},
                {"name": "a", "points": [[0.5, 1.5]]}, {"name": "gone", "remove": True}):
        assert run_tool("segment_object", {"input_path": str(path), **bad})["rejected"]


def test_a_mask_of_nearly_the_whole_photo_is_questioned(monkeypatch, tmp_path):
    """Points on two people came back as all the fog around them, and nothing said so."""
    from lumora.core.io import write_tiff16

    img, t = discs()
    path = tmp_path / "p.tif"
    write_tiff16(img, path)
    monkeypatch.setattr(segment, "ready", lambda: True)
    args = {"input_path": str(path), "name": "people", "points": [[0.3, 0.5], [0.6, 0.5]]}
    around = 1 - t[0].astype(np.float32)
    around[: around.shape[0] // 2] = 1
    for m, doubt in ((around, True), (t[0].astype(np.float32), False)):
        monkeypatch.setattr(segment, "segment", lambda *a, m=m, **k: m)
        assert ("warnings" in run_tool("segment_object", args)) == doubt


def test_missing_weights_say_how_to_get_them(tmp_path, monkeypatch):
    from lumora.core.io import write_tiff16

    path = tmp_path / "p.tif"
    write_tiff16(discs()[0], path)
    monkeypatch.setenv("LUMORA_CACHE", str(tmp_path / "none"))
    res = run_tool("segment_object", {"input_path": str(path), "name": "a",
                                      "points": [[0.5, 0.5]]})
    assert res["rejected"] and "models: true" in res["reason"]
    assert "models: true" in run_tool("detect_objects", {"input_path": str(path)})["reason"]


def test_a_wrong_download_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(segment.urllib.request, "urlretrieve",
                        lambda url, p: p.write_bytes(b"not the model"))
    with pytest.raises(RuntimeError, match="sha256"):
        segment.fetch("https://example.com/m.onnx", "0" * 64, tmp_path / "m.onnx")
    assert not list(tmp_path.iterdir())


def test_hesitant_grid_output_becomes_a_clean_sky(monkeypatch):
    """On clouds the model flips from cell to cell, and a weak bridge leads into a lake."""
    img, truth = tower_scene("blue")

    def candidates(small, coords, labels):
        h, w = small.shape[:2]
        t = cv2.resize(truth.astype(np.float32), (w, h)) > 0.5
        out = np.where(t, 6.0, -6.0)
        yy, xx = np.mgrid[0:h, 0:w]
        cloud = t & (yy < h // 4) & (yy > h // 12) & (xx > w // 10) & (xx < w // 3)
        out[cloud & (xx % 8 < 2) & (yy % 8 < 4)] = -1.0
        out[cloud & (xx % 8 >= 2)] = 1.0
        out[int(0.85 * h):] = 1.0  # the lake
        out[:, 2:4] = 1.0  # the bridge
        return out[None], np.array([0.9])

    monkeypatch.setattr(segment, "_candidates", candidates)
    m = sky.sky_model(img) > 0.5
    h, w = truth.shape
    assert iou(m, truth) > 0.95
    assert m[h // 11:h // 4, w // 9:w // 3][truth[h // 11:h // 4, w // 9:w // 3]].mean() > 0.99
    assert not m[int(0.87 * h):, w // 10:].any()


def cloudy_scene(kind, h=300, w=450):
    """An overcast sky, dark but for a bright break, over a hazy ridge and rough ground."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.ones((h, w, 3), np.float32) * (0.24, 0.24, 0.26)
    img += 0.02 * np.sin(yy / 9)[..., None]
    truth = yy < 200 + 12 * np.sin(xx / 50)
    img[~truth] = 0.13 * (1 + 0.5 * rng.normal(0, 1, (h, w, 1)))[~truth]
    if kind == "break":
        img[(yy > 90) & (yy < 110) & (xx < 380)] = (0.95, 0.85, 0.6)
    return lin(np.clip(img, 0, 1)), truth


def answers(monkeypatch, *shapes):
    """The model gives these shapes for every point, with its ratings."""
    def candidates(small, coords, labels):
        size = small.shape[1::-1]
        return (np.stack([cv2.resize(m.astype(np.float32), size) * 12 - 6 for m, _ in shapes]),
                np.array([r for _, r in shapes]))

    monkeypatch.setattr(segment, "_candidates", candidates)


def test_a_dark_cloudy_sky_is_found_by_its_shape(monkeypatch):
    img, truth = cloudy_scene("break")
    gap = img[..., 0] > 0.5  # the bright break the model leaves out
    strip = np.indices(truth.shape)[0] < 40
    answers(monkeypatch, (truth & ~gap, 0.8), (np.ones_like(truth), 0.6), (strip, 0.5))
    m = sky.sky_model(img) > 0.5
    assert iou(m, truth) > 0.97


def test_a_speck_below_the_ridge_draws_no_line(monkeypatch):
    img, truth = cloudy_scene("plain")
    img[205:260, 300:303] = lin(np.full((1, 1, 3), 0.4, np.float32))
    shape = truth.copy()
    shape[258:261, 300:303] = True
    answers(monkeypatch, (shape, 0.8))
    m = sky.sky_model(img)
    assert m[225:].max() < 0.05 and iou(m > 0.5, truth) > 0.97


def test_a_dark_thing_before_the_clouds_stays_out(monkeypatch):
    img, truth = cloudy_scene("plain")
    balloon = np.zeros(truth.shape, np.uint8)
    cv2.circle(balloon, (110, 80), 40, 1, -1)
    img[balloon > 0] = 0.005
    answers(monkeypatch, (truth & (balloon == 0), 0.8))
    m = sky.sky_model(img) > 0.5
    assert m[balloon > 0].mean() < 0.05 and iou(m, truth & (balloon == 0)) > 0.96


def test_shapes_that_are_no_sky_are_refused(monkeypatch):
    img, truth = cloudy_scene("plain")
    yy, xx = np.indices(truth.shape)
    behind_a_person = (np.abs(xx - 225) > 90) | (yy < 40)
    behind_a_person &= yy < 290
    for shape in (behind_a_person, ~truth, np.ones_like(truth)):
        answers(monkeypatch, (shape, 0.9))
        assert sky.sky_model(img) is None
    # the smooth part is below: a table under a rough wall
    answers(monkeypatch, (truth, 0.9))
    assert sky.sky_model(img[::-1].copy()) is None


def hazy_hills(edge, h=300, w=450):
    """Pale sky over something a little darker and just as smooth, then rough ground. With a
    sharp `edge` that is a range in the haze, otherwise a bank of cloud."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ridge = 130 + 14 * np.sin(xx / 45)
    ground = yy > 200
    depth = (yy > ridge).astype(np.float32) if edge == "sharp" else \
        np.clip((yy - ridge + 50) / 100, 0, 1)
    img = np.float32([0.68, 0.76, 0.86]) - 0.09 * depth[..., None]
    img[ground] = 0.2 * (1 + 0.5 * rng.normal(0, 1, (h, w, 1)))[ground]
    return lin(np.clip(img, 0, 1)), yy < ridge, ~ground


def test_hills_in_the_haze_are_not_sky(monkeypatch):
    img, above, smooth = hazy_hills("sharp")
    answers(monkeypatch, (smooth, 0.95), (above, 0.9))
    assert iou(sky.sky_model(img) > 0.5, above) > 0.97


@pytest.mark.parametrize("edge,rating", [("soft", 0.9), ("sharp", 0.6)])
def test_a_bank_of_cloud_stays_in_the_sky(monkeypatch, edge, rating):
    """No line where the guess stops, or a guess the model itself doubts."""
    img, above, smooth = hazy_hills(edge)
    answers(monkeypatch, (smooth, 0.95), (above, rating))
    assert iou(sky.sky_model(img) > 0.5, smooth) > 0.97


def test_one_guess_against_many_draws_no_ridge(monkeypatch):
    img, above, smooth = hazy_hills("sharp")
    answers(monkeypatch, (smooth, 0.95), (smooth, 0.9), (above, 0.9))
    assert iou(sky.sky_model(img) > 0.5, smooth) > 0.97


def test_a_low_cloud_that_most_guesses_call_sky_stays_there(monkeypatch):
    """2026-12-25: a dark cloud on the hills covers so little of the sky that guesses with
    and without it look alike, so both counted for the cut."""
    img, _, smooth = hazy_hills("sharp")
    low = smooth & (np.arange(300)[:, None] < 190)
    img[190:200] *= 0.8  # the cloud, with a clear upper line
    answers(monkeypatch, (smooth, 0.95), (smooth, 0.94), (smooth, 0.96), (low, 0.88))
    assert iou(sky.sky_model(img) > 0.5, smooth) > 0.98


@pytest.mark.parametrize("sure,cut", [(0.88, False), (0.75, True)])
def test_a_cloud_bank_with_even_votes_stays_in_the_sky(monkeypatch, sure, cut):
    """2026-12-25: a bank of cloud along the horizon, half of the guesses for and against. In
    front of hazy hills the model prefers the shape without them."""
    img, above, smooth = hazy_hills("sharp")
    puffs = 0.6 + 0.4 * np.sin(np.arange(450) / 9)[None, :, None]
    img = np.where((smooth & ~above)[..., None], img * puffs, img).astype(np.float32)
    answers(monkeypatch, *[(smooth, sure)] * 3, *[(above, 0.88)] * 3)
    assert iou(sky.sky_model(img) > 0.5, above if cut else smooth) > 0.97


@pytest.mark.parametrize("doubt,cut", [(0.6, True), (0.85, False)])
def test_a_snowy_mountain_in_haze_is_not_sky(monkeypatch, doubt, cut):
    """2026-12-25: snow with nearly the colour of the sky. Its ridge is a faint line, and only
    a model that clearly prefers the shape without it makes that line count."""
    _, above, smooth = hazy_hills("sharp")
    img = np.full((300, 450, 3), 0.5, np.float32)
    img[~above] = 0.485
    img[~smooth] = 0.1
    answers(monkeypatch, *[(smooth, doubt)] * 3, *[(above, 0.88)] * 3)
    assert iou(sky.sky_model(lin(img)) > 0.5, above if cut else smooth) > 0.97


def test_the_ridge_of_the_snow_wins_over_a_line_below_it(monkeypatch):
    """Dark hills under the snow have the stronger line, and more guesses stop there."""
    _, above, smooth = hazy_hills("sharp")
    yy = np.arange(300)[:, None]
    hills = smooth & (yy < 185)
    img = np.full((300, 450, 3), 0.5, np.float32)
    img[~above] = 0.485
    img[~hills] = 0.4
    img[~smooth] = 0.1
    answers(monkeypatch, *[(smooth, 0.6)] * 3, *[(hills, 0.82)] * 5, *[(above, 0.92)] * 3)
    assert iou(sky.sky_model(lin(img)) > 0.5, above) > 0.97


def night_scene(h=400, w=300):
    """Stars over black hills and a lake, with a greenish airglow."""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = (0.12 + 0.12 * yy / h)[..., None] * np.array([0.95, 1.05, 0.85], np.float32)
    truth = yy < 240 + 25 * np.sin(xx / 45)
    img[rng.random((h, w)) > 0.995] = 0.8
    img[330:370, 60:240] = 0.1
    land = 0.02 + 0.008 * rng.normal(0, 1, (h, w)).astype(np.float32)
    keep = truth.copy()
    keep[330:370, 60:240] = True
    img[~keep] = land[~keep][:, None]
    return lin(np.clip(img, 0, 1)), truth


def test_a_starry_sky_is_found_by_its_shape(monkeypatch):
    img, truth = night_scene()
    answers(monkeypatch, (truth, 0.95), (np.ones_like(truth), 0.6))
    assert iou(sky.sky_model(img) > 0.5, truth) > 0.97
