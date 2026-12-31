"""Reading grain from scans: known grain comes back, noise and dust do not."""

import json

import cv2
import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.filmdata import grain
from lumora.filmdata.schema import BAND_EDGES
from tests.synthetic import film_grain

POWER, CLOUD = 3e-7, 8.0


def scan(values, bits=16):
    top = 255 if bits == 8 else 65535
    return grain.Scan((np.clip(values, 0, 1) * top).round().astype(np.float32) / top, bits, "tiff")


def area(um, x=0, y=0, frame=0):
    s = grain.area_px(um)
    return grain.Area(frame, x, y, s, (0.5,) * 3, 1.0, 0.0, 0.0)


def expected(um):
    """Mean of the known spectrum over each band."""
    f = np.linspace(0, 90, 9001)
    p = POWER * np.exp(-4 * np.pi**2 * f**2 * (CLOUD / 1000) ** 2)
    out = []
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:], strict=True):
        k = (f >= lo) & (f < hi)
        out.append((p[k] * f[k]).sum() / f[k].sum() if hi <= 500 / um else None)
    return out


def measured(um, make, n=12):
    """Mean band matrices over several areas."""
    side = grain.area_px(um)
    rows = [grain.measure_area(*make(side, i)).bands for i in range(n)]
    return [None if r[0] is None else np.mean(r, 0) for r in zip(*rows, strict=True)]


@pytest.mark.parametrize("um", [6.0, 12.0])
def test_known_grain_comes_back_at_any_resolution(um):
    got = measured(um, lambda s, i: (scan(0.5 + film_grain(s, s, um, i)), area(um), um,
                                     "positive"))
    for g, e in zip(got[1:7], expected(um)[1:7], strict=True):
        assert (g is None) == (e is None)
        if e is not None:
            assert np.diag(g) == pytest.approx(e, rel=0.15)
            assert g[0, 1] / np.sqrt(g[0, 0] * g[1, 1]) == pytest.approx(0.6, abs=0.08)


def test_a_slope_of_light_does_not_count_as_grain():
    um = 8.0
    slope = np.linspace(-0.1, 0.1, grain.area_px(um))[None, :, None]
    flat = measured(um, lambda s, i: (scan(.5 + film_grain(s, s, um, i)), area(um), um,
                                      "positive"), 6)
    tilted = measured(um, lambda s, i: (scan(.5 + slope + film_grain(s, s, um, i)), area(um),
                                        um, "positive"), 6)
    for a, b in zip(flat[1:6], tilted[1:6], strict=True):
        assert np.diag(b) == pytest.approx(np.diag(a), rel=0.03)


def test_dust_does_not_count_as_grain():
    um = 8.0
    side = grain.area_px(um)
    img = 0.5 + film_grain(side, side, um)
    dusty = img.copy()
    dusty[40:46, 60:90] = 1.0
    clean, dirty = (grain.measure_area(scan(v), area(um), um, "positive").bands
                    for v in (img, dusty))
    for a, b in zip(clean[1:6], dirty[1:6], strict=True):
        assert np.diag(b) == pytest.approx(np.diag(a), rel=0.2)


def _two_scans(um, i, shift=(0, 0), other_frame=False):
    side, m = grain.area_px(um), 24
    film = 0.5 + film_grain(side + 2 * m, side + 2 * m, um, i)
    second = 0.5 + film_grain(side + 2 * m, side + 2 * m, um, 900 + i) if other_frame else film
    rng = np.random.default_rng(50 + i)
    a, b = (v + rng.normal(0, 0.05, v.shape) for v in (film, second))
    return (scan(a), area(um, m, m), um, "positive", (1, 1, 1),
            scan(np.roll(b, shift, axis=(0, 1))))


def test_a_second_scan_takes_scanner_noise_out():
    um = 8.0
    both = measured(um, lambda s, i: _two_scans(um, i, (3, -5)))
    once = measured(um, lambda s, i: _two_scans(um, i)[:5])
    want = expected(um)
    for k in (1, 2, 3, 4):
        assert np.diag(both[k]) == pytest.approx(want[k], rel=0.2)
    assert np.diag(once[4]).mean() > 1.5 * want[4]


def test_a_second_scan_of_another_frame_is_noticed():
    r = grain.measure_area(*_two_scans(8.0, 1, other_frame=True))
    assert not r.noise_removed and "not the same frame" in r.note


def test_density_is_read_against_the_light():
    um = 8.0
    side = grain.area_px(um)
    d = 1.0 + film_grain(side, side, um, power=1e-6)
    r = grain.measure_area(scan(0.8 * 10**-d), area(um), um, "density", (0.8, 0.8, 0.8))
    assert r.mean == pytest.approx([1.0] * 3, abs=0.01)
    assert np.trace(r.bands[1]) / 3 == pytest.approx(1e-6, rel=0.35)


def write(path, img, quality=None):
    img8 = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    cv2.imwrite(str(path), img8, [cv2.IMWRITE_JPEG_QUALITY, quality] if quality else [])
    return str(path)


def scene(seed=0, um=10.0):
    """Smooth sky with grain above, busy leaves below."""
    img = 0.55 + film_grain(600, 800, um, seed)
    img[300:] = 0.2 + 0.5 * np.random.default_rng(seed).random((300, 800, 3))
    return img


def test_the_smooth_area_is_proposed_first_and_the_rule_keeps_only_it(tmp_path):
    from lumora.ai import external

    f = write(tmp_path / "a.png", scene())
    prep = run_tool("prepare_film_grain", {"files": [f], "um_per_px": 10.0})
    task, req, ctx = external.load(prep["request"])
    first = ctx["areas"][0]
    assert first["y"] + first["size"] <= 300
    assert 0 in task.fallback(req).keep
    assert all(ctx["areas"][i]["y"] < 300 for i in task.fallback(req).keep)


def test_a_photo_with_its_grain_compressed_away_is_turned_down(tmp_path):
    img = 0.4 + film_grain(600, 800, 10.0, power=2e-3, cloud_um=80, corr=1)  # soft leaves
    img[:300] = 0.55 + np.linspace(0, .05, 800)[None, :, None]
    f = write(tmp_path / "small.jpg", img, 40)
    got = run_tool("prepare_film_grain", {"files": [f], "um_per_px": 10.0})
    assert got["usable"] is False and "No area shows grain" in got["why"]


def args(prep, tmp_path, **more):
    return {"request": prep["request"], "output_path": str(tmp_path / "out.json"),
            "rights_confirmed": True,
            "film": {"stock": "kodak-gold-200", "identity": "box", "format": "135",
                     "process": "C-41"},
            "scan": {"device": "unknown", "kind": "lab", "resized": False,
                     "sharpening": "off", "noise_reduction": "off", "auto_correction": "on"},
            **more}


def test_nothing_is_overwritten(tmp_path):
    f = write(tmp_path / "a.png", scene())
    prep = run_tool("prepare_film_grain", {"files": [f], "um_per_px": 10.0})
    (tmp_path / "out.json").write_text("mine")
    with pytest.raises(ValueError, match="exists"):
        run_tool("submit_film_grain", args(prep, tmp_path))
    assert (tmp_path / "out.json").read_text() == "mine"


def test_without_consent_it_stays_in_the_persons_own_library(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMORA_FILMS", str(tmp_path / "films"))
    f = write(tmp_path / "a.png", scene())
    prep = run_tool("prepare_film_grain", {"files": [f], "um_per_px": 10.0})
    film = args(prep, tmp_path)["film"] | {"stock": "柯达 Gold 200"}  # the tool finds the id
    got = run_tool("submit_film_grain", args(prep, tmp_path, output_path=None, film=film,
                                             rights_confirmed=False))
    assert got["place"] == "kodak-gold-200/undescribed-unknown-light.json"
    assert got["ok"] and not got["publishable"]
    assert got["id"] == "kodak-gold-200/undescribed-unknown-light"
    listed = run_tool("list_film_grains", {"film": "gold 200"})["library"]
    assert [(v["id"], v["own"], v["default"]) for v in listed] == [(got["id"], True, True)]
    opened = run_tool("list_film_grains", {"film": got["id"]})["version"]
    assert opened["id"] == got["id"] and opened["confidence"]["grain"]["why"]
    more = args(prep, tmp_path, output_path=None)
    again = run_tool("submit_film_grain", more)
    assert again["rejected"] and got["id"] in again["reason"]  # the same scans
    fixed = run_tool("submit_film_grain", more | {"replaces": got["id"]})
    assert fixed["id"] == got["id"] + "-2"


def test_the_ai_describes_the_roll_and_may_not_claim_too_much(tmp_path):
    from lumora.ai import external

    files = [write(tmp_path / f"{i}.png", scene(i)) for i in range(2)]
    prep = run_tool("prepare_film_grain", {"files": files, "um_per_px": 10.0})
    task, req, _ = external.load(prep["request"])
    plan = {"keep": task.fallback(req).keep, "reason": "Clear sky in both frames.",
            "about": {"summary": "Cool, clean, fine grain.", "light": "Sun", "cast": "cool",
                      "grain": "fine"},
            "name": {"scene": "seaside", "light": "sunny"}, "confidence": 1.0}
    scanned = args(prep, tmp_path)["scan"] | {"device": "Noritsu HS-1800"}
    got = run_tool("submit_film_grain", args(prep, tmp_path, plan=plan, scan=scanned))
    doc = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert doc["about"]["summary"] == "Cool, clean, fine grain."
    assert got["place"] == "kodak-gold-200/seaside-sunny-noritsu.json"
    top = got["grades"]["grain"]["at_most"]
    assert doc["confidence"]["grain"] == {"value": top, "why": "Clear sky in both frames."}


@pytest.mark.parametrize("mean", [0.3, 0.5, 0.7])
def test_grain_drawn_from_a_version_is_the_grain_that_was_measured(mean, tmp_path, monkeypatch):
    """The whole way: scans -> version -> grain on a photo -> measured again."""
    from lumora.core.color import SRGB_TO_WORK, apply_matrix, work_to_srgb
    from lumora.core.image import linear_to_srgb, srgb_to_linear
    from lumora.core.params import FilmParams
    from lumora.single.film import add_grain, photo_scale

    monkeypatch.setenv("LUMORA_FILMS", str(tmp_path / "films"))
    um = 6.0
    files = [write(tmp_path / f"{i}.tif", mean + film_grain(900, 900, um, i, cloud_um=5.0))
             for i in range(2)]
    prep = run_tool("prepare_film_grain", {"files": files, "um_per_px": um})
    got = run_tool("submit_film_grain", args(prep, tmp_path, output_path=None))
    side = 2 * grain.area_px(um)
    grey = np.full((side, side, 3), float(srgb_to_linear(np.float32(mean))), np.float32)
    with photo_scale(36000 / um):
        out = add_grain(apply_matrix(grey, SRGB_TO_WORK),
                        FilmParams(grain=1, grain_film=got["id"]))
    seen = np.asarray(linear_to_srgb(np.clip(work_to_srgb(out), 0, 1)))
    want = film_grain(900, 900, um, 7, cloud_um=5.0)
    assert seen.std((0, 1)) == pytest.approx(want.std((0, 1)), rel=0.15)
    assert np.corrcoef(seen.reshape(-1, 3).T)[0, 1] == pytest.approx(0.6, abs=0.1)


def test_two_frames_that_disagree_are_named(tmp_path):
    files = [write(tmp_path / "a.png", scene(0)),
             write(tmp_path / "b.png", 0.55 + 2.5 * (scene(1) - 0.55))]
    prep = run_tool("prepare_film_grain", {"files": files, "um_per_px": 10.0})
    from lumora.ai import external

    ctx = external.load(prep["request"])[2]
    keep = [i for i, a in enumerate(ctx["areas"]) if a["y"] + a["size"] <= 300]
    got = run_tool("submit_film_grain", args(prep, tmp_path, plan={"keep": keep}))
    assert any("frame 1" in w for w in got["warnings"])
    assert got["grades"]["grain"]["grade"] == "hint"
    text = (tmp_path / "out.json").read_text(encoding="utf-8")
    assert "a.png" not in text and str(tmp_path) not in text
    assert json.loads(text)["scan"]["bits"] == 8


def test_an_eight_bit_picture_in_a_sixteen_bit_file_is_told(tmp_path):
    img = (np.clip(scene(), 0, 1) * 255).round().astype(np.uint16) * 257
    cv2.imwrite(str(tmp_path / "a.tif"), img)
    assert grain.read_scan(tmp_path / "a.tif").bits == 8
