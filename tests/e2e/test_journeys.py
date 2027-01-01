"""End-to-end journeys through the `lumora` command, one per real way of using Lumora.

Each test runs the installed CLI as a subprocess on synthetic files and checks what a user
would see: exit codes, JSON output, the edit tree and the files written. Keep each journey
short; add a step to an existing journey before adding a new one.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.e2e.conftest import jpeg_with_exif, plan_answer, scene_rgb, write_dng

pytestmark = pytest.mark.e2e


def _session(photo):
    from lumora.ai.session import EditSession

    return EditSession.open(photo)


def test_two_finishes_side_by_side(cli, photo, answer):
    """The same photo once with its own look and once with rebuilt light."""
    light = {"light": {"sculpt": 0.5, "glow": 0.3}, "tone": {"exposure_ev": -0.4}}
    req = cli("ai", "prepare", photo).json()
    assert "Finish: natural" in req["message"]
    res = cli("ai", "submit", req["request"], answer(light)).json()
    assert any("crafted" in w for w in res["warnings"])
    assert _session(photo).node("n1").params.light.is_identity()

    req = cli("ai", "prepare", photo, "--finish", "crafted", "--from", "n0").json()
    assert "light_design" in req["message"]
    r = cli("ai", "submit", req["request"], answer(light), check=False)
    assert r.code != 0 and "light_design" in r.out + r.err
    plan = json.loads(Path(answer(light)).read_text())
    plan["plan"]["light_design"] = {"light": "low sun at the left", "first_look": "the sun",
                                    "quiet": "the upper sky"}
    path = photo.with_name("crafted.json")
    path.write_text(json.dumps(plan))
    res = cli("ai", "submit", req["request"], path).json()
    s = _session(photo)
    assert s.finish("n1") == "natural" and s.finish(res["head"]) == "crafted"
    assert s.node(res["head"]).parent == "n0" and s.node(res["head"]).params.light.sculpt == 0.5
    assert cli("ai", "prepare", photo, "--finish", "wild", check=False).code != 0


def test_taste_learned_from_finished_photos(cli, tmp_path):
    """Finished versions of a few photos, then a new photo: the edit goes the same way."""
    from tests.test_habits import graded, picture, save

    for i in range(5):
        save(picture(i), tmp_path / "raw" / f"P{i}.png")
        save(graded(picture(i), ev=-0.5), tmp_path / "done" / f"P{i}-Edit.jpg")
    res = cli("ai", "taste", tmp_path / "raw", "--learn-from", tmp_path / "done").json()
    assert res["learned_from"] == 5 and "darker" in res["message"]
    assert not (tmp_path / "raw" / ".lumora").exists()  # the photo folders stay clean
    new = save(picture(9), tmp_path / "new" / "x.jpg")
    assert "darker by" in cli("ai", "prepare", new).json()["message"]
    assert "darker by" not in cli("ai", "prepare", new, "--finish", "crafted").json()["message"]
    cli("ai", "taste", tmp_path / "raw", "--scene", "P1=dunes at dusk")
    assert "dunes at dusk (1 photo): darker" in cli("ai", "prepare", new).json()["message"]
    cli("ai", "taste", tmp_path / "raw", "--forget")
    assert "darker by" not in cli("ai", "prepare", new).json()["message"]


def test_j1_scenario1_cli(cli, photo, answer, tmp_path):
    """prepare -> answer -> submit --out -> prompt turn -> render: the chat/Claude Code loop."""
    req = cli("ai", "prepare", photo, "--guide", "landscape/general").json()
    assert "Portrait controls" not in req["message"]  # no face, no portrait text
    rdir = tmp_path / req["request"]
    for f in ("image_0.jpg", "instructions.md", "message.md", "schema.json"):
        assert (rdir / f).is_file(), f
    out = tmp_path / "turn1.jpg"
    res = cli("ai", "submit", req["request"],
              answer({"tone": {"contrast": 0.3}}, {"tone": {"exposure_ev": -0.2}}),
              "--by", "claude-chat", "--out", out).json()
    assert res["head"] == "n1" and out.is_file()
    # numbers first (#73), then the close look that `next` asks for
    assert {"p50", "highlights_clipped_pct", "delta"} <= set(res["metrics"]["tone"])
    assert isinstance(res["checks"], list)
    assert any("prepare_review" in n for n in res["next"])  # what is left before export

    req2 = cli("ai", "prepare", photo, "--prompt", "warmer").json()
    res2 = cli("ai", "submit", req2["request"], answer({"color": {"temperature_shift": 0.3}}),
               "--by", "claude-chat").json()
    assert res2["head"] == "n2" and res2["nodes"][0]["parent"] == "n1"

    # a plan that pushes saturation into clipping is scaled back and says so (#63)
    req3 = cli("ai", "prepare", photo, "--prompt", "much more saturated").json()
    res3 = cli("ai", "submit", req3["request"], answer(
        {"color": {"saturation": 1.0, "vibrance": 1.0},
         "hsl": {b: {"saturation": 1.0} for b in ("red", "orange", "yellow", "green",
                                                  "aqua", "blue", "purple", "magenta")}}),
        "--by", "claude-chat").json()
    assert res3["head"] == "n3"
    assert res3["clamped"] and "color.saturation" in res3["clamped"][0]["fields"]
    assert any(w.startswith("clamped ") for w in res3["warnings"])
    assert _session(photo).node("n3").params.color.saturation < 1.0
    cli("ai", "undo", photo)

    final = tmp_path / "final.jpg"
    cli("ai", "render", photo, final, "--max-side", "100")
    assert final.is_file()
    log = cli("ai", "log", photo).out
    assert "n2" in log and "HEAD" in log


def test_j3_export_files(cli, photo, tmp_path):
    """Exported files carry the capture metadata and a colour profile; inputs keep their
    orientation."""
    import exifread
    import tifffile

    params = tmp_path / "p.json"
    params.write_text('{"tone": {"contrast": 0.2}}', encoding="utf-8")
    jpg, tif = tmp_path / "out.jpg", tmp_path / "out.tif"
    cli("edit", photo, params, "--out", jpg)
    cli("edit", photo, params, "--out", tif)

    for p in (jpg, tif):
        with open(p, "rb") as fh:
            tags = exifread.process_file(fh, details=False)
        assert str(tags.get("Image Make")) == "Lumora", p
        assert str(tags.get("Image Model")) == "Synthetic", p
    assert b"ICC_PROFILE" in jpg.read_bytes()[:4096]
    with tifffile.TiffFile(tif) as t:
        page = t.pages[0]
        assert 34675 in page.tags  # InterColorProfile
        assert page.compression != 1  # compressed

    # a portrait JPEG stored sideways with EXIF orientation 6 (rotate 90 CW to display)
    rgb8 = (np.clip(scene_rgb(80, 120), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    src = jpeg_with_exif(tmp_path / "portrait.jpg", rgb8, [(0x0112, 3, 6)])
    rot = tmp_path / "portrait_out.jpg"
    cli("edit", src, params, "--out", rot)
    import cv2

    h, w = cv2.imread(str(rot)).shape[:2]
    assert h > w

    # GPS is kept by default and left out with --strip-gps
    from lumora.core.metadata import exif_tiff, jpeg_add

    gps = {1: "N", 2: [(47, 1), (36, 1), (0, 1)], 3: "W", 4: [(122, 1), (19, 1), (0, 1)]}
    ok, enc = cv2.imencode(".jpg", rgb8)
    geo = tmp_path / "geo.jpg"
    geo.write_bytes(jpeg_add(enc.tobytes(), exif_tiff({"make": "Phone"}, gps), None))
    for flag, has_gps in (([], True), (["--strip-gps"], False)):
        o = tmp_path / f"geo_out{len(flag)}.jpg"
        cli("edit", geo, params, "--out", o, *flag)
        with open(o, "rb") as fh:
            tags = exifread.process_file(fh, details=False)
        assert ("GPS GPSLatitude" in tags) is has_gps
        assert str(tags.get("Image Make")) == "Phone"

    # an Adobe RGB JPEG is read with its profile: identity edit -> same colours as LittleCMS
    from lumora.core.metadata import jpeg_add as _add
    from tests.test_icc import PATCHES, _lcms_to_srgb, adobe_icc

    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(np.repeat(np.repeat(PATCHES, 16, 0), 16, 1),
                                                cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 100])
    adobe = tmp_path / "adobe.jpg"
    adobe.write_bytes(_add(enc.tobytes(), None, adobe_icc()))
    ident = tmp_path / "ident.json"
    ident.write_text("{}", encoding="utf-8")
    out16 = tmp_path / "adobe_out.tif"
    cli("edit", adobe, ident, "--out", out16)
    got = tifffile.imread(out16)[8, 8::16].astype(np.float64) / 257
    assert np.abs(got - _lcms_to_srgb(PATCHES, adobe_icc())[0]).max() <= 3.0

    # an iPhone HEIC: read with its profile, exported with its EXIF
    from tests.test_heic import _big, _exif, _heic
    from tests.test_icc import p3_icc

    heic = _heic(tmp_path / "IMG_0001.HEIC", _big(PATCHES), icc=p3_icc(), exif=_exif())
    heic_out = tmp_path / "heic_out.jpg"
    cli("edit", heic, params, "--out", heic_out)
    with open(heic_out, "rb") as fh:
        assert str(exifread.process_file(fh, details=False).get("Image Make")) == "Apple"

    # the embedded profile is a valid sRGB profile
    import io

    from PIL import Image, ImageCms

    icc = Image.open(jpg).info["icc_profile"]
    assert "sRGB" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc)))


def test_j4_stale_request(cli, photo, answer):
    """An AI answers a request prepared before the photographer changed things by hand."""
    cli("ai", "submit", cli("ai", "prepare", photo).json()["request"], answer())
    stale = cli("ai", "prepare", photo, "--prompt", "brighter").json()["request"]  # at n1
    cli("ai", "tweak", photo, "tone.exposure_ev+=0.3")  # n2, locked
    assert _session(photo).state.head == "n2"

    r = cli("ai", "submit", stale, answer({"tone": {"exposure_ev": 1.5}}), check=False)
    assert r.code != 0 and "locked" in r.err  # the newer lock applies

    res = cli("ai", "submit", stale, answer({"tone": {"contrast": 0.2}})).json()
    assert res["branched"] is True and res["nodes"][0]["parent"] == "n1"
    assert res["warnings"]  # says why it became a branch
    assert _session(photo).state.head == "n2"  # the photographer's state stays current

    again = cli("ai", "submit", stale, answer({"tone": {"contrast": 0.1}}), check=False)
    assert again.code != 0 and "already" in again.err


def test_j5_headless_provider_failure(cli, photo):
    """`ai auto` with a provider that cannot run (no API key) says so; no empty states."""
    pytest.importorskip("anthropic")
    r = cli("ai", "auto", photo, "--provider", "claude")
    assert "claude" in r.err and "rule" in r.err  # told on stderr, not only buried in JSON
    assert any("claude" in w for w in r.json()["warnings"])
    n = len(_session(photo).state.nodes)
    cli("ai", "auto", photo, "--prompt", "xyzzy", "--provider", "claude")  # no rule matches
    assert len(_session(photo).state.nodes) == n


def test_j6_merge_then_grade(cli, tmp_path):
    """HDR merge of a bracket, then an AI grading turn on the result."""
    d = tmp_path / "bracket"
    d.mkdir()
    rgb = scene_rgb()
    files = [write_dng(d / f"b{i}.dng", rgb, g) for i, g in enumerate((0.25, 1.0, 4.0))]
    merged = tmp_path / "hdr.tif"
    cli("hdr", *files, "--out", merged)
    msg = cli("ai", "prepare", merged).json()["message"]
    capture = json.loads(msg.split("Capture: ", 1)[1].split("\n", 1)[0])
    assert capture.get("camera") == "Synthetic"


def test_j6_long_exposure_from_a_series_then_grade(cli, tmp_path):
    """Short exposures of a still scene blended into one, then graded; another view refused."""
    from lumora.core.io import read_image, write_linear_tiff
    from tests.synthetic import detail_scene

    still = detail_scene(160, 240)
    rng = np.random.default_rng(0)
    files = [str(write_linear_tiff((still + rng.normal(0, 0.01, still.shape)).astype(np.float32),
                                   tmp_path / f"w{i}.tif")) for i in range(4)]
    out = tmp_path / "long.tif"
    res = cli("tool", "run", "blend_frames", json.dumps(
        {"files": files, "output_path": str(out)})).json()
    assert res["decided_by"] == "rule" and res["combined"] == 4
    assert np.std(read_image(out).data - still) < 0.007
    assert cli("ai", "prepare", out).json()["request"]
    other = write_linear_tiff(detail_scene(160, 240, seed=5), tmp_path / "other.tif")
    res = cli("tool", "run", "blend_frames", json.dumps(
        {"files": [files[0], str(other)], "output_path": str(tmp_path / "bad.tif"),
         "plan": {"base": 0, "areas": [{"area": "all", "source": "mean"}]}}), check=False).json()
    assert res["rejected"] and not (tmp_path / "bad.tif").exists()


def test_j6_light_painting_keeps_one_light_and_one_person(cli, tmp_path):
    """A lamp moves through a night burst: one frame's light with the detail of all of them,
    the person from that frame alone, through a prepared request, then graded."""
    from lumora.core.io import read_image, write_linear_tiff
    from tests.synthetic import lamp_burst

    noisy, clean, _ = lamp_burst(10, h=140, w=200, figure={4: (60, 90)})
    files = [str(write_linear_tiff(f, tmp_path / f"l{i}.tif")) for i, f in enumerate(noisy)]
    req = cli("tool", "run", "prepare_frame_blend", json.dumps({"files": files})).json()
    out = tmp_path / "light.tif"
    body = [[0.44, 0.41], [0.53, 0.41], [0.53, 0.73], [0.44, 0.73]]
    res = cli("tool", "run", "blend_frames", json.dumps(
        {"request": req["request"], "output_path": str(out), "plan": {"base": 4, "areas": [
            {"area": "all", "source": {"light": 4}}, {"area": body, "source": 4}]}})).json()
    assert res["combined"] == 10 and res["borrowed"][0]["light"] == [4]
    assert res["borrowed"][0]["noise_lowered"] > 1.5
    got = read_image(out).data
    err = lambda a: np.std((a - clean[4])[:50])  # noqa: E731 - above the person
    assert err(got) < 0.7 * err(noisy[4])
    assert abs(got[:50].mean() / clean[4][:50].mean() - 1) < 0.02  # the same light
    assert cli("ai", "prepare", out).json()["request"]


def test_j6_night_focus_stack_then_grade(cli, tmp_path):
    """A night pair (moved stars, a lamp and a person in one frame) focus-stacked with masks
    through a prepared request, refused when the frames do not line up, then graded."""
    from lumora.core.frames import save_mask
    from lumora.core.io import read_image, write_linear_tiff
    from tests.synthetic import night_focus_pair

    frames, t = night_focus_pair()
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    ground, shared, person = (str(save_mask(t[k], tmp_path / f"{k}.png"))
                              for k in ("ground", "shared", "subject"))
    areas = {"align": {"path": ground}, "exposure": {"path": shared},
             "take": [{"frame": 0, "path": ground, "invert": True},
                      {"frame": 1, "path": person}]}
    req = cli("tool", "run", "prepare_focus", json.dumps(
        {"files": files, "areas": areas})).json()["request"]
    out = tmp_path / "night.tif"
    res = cli("tool", "run", "stack_focus", json.dumps(
        {"request": req, "plan": {"reference": 1}, "output_path": str(out)})).json()
    assert res["warnings"] == [] and res["alignment"][0]["residual_px"] < 1
    mask = t["subject"] > 0.5  # frame 1 is the reference: its person is untouched
    np.testing.assert_array_equal(read_image(out).data[mask], frames[1][mask])
    assert cli("ai", "prepare", out).json()["request"]

    other = write_linear_tiff(night_focus_pair(parallax=4.0)[0][1], tmp_path / "moved.tif")
    bad = tmp_path / "bad.tif"
    res = cli("tool", "run", "stack_focus", json.dumps(
        {"files": [files[0], str(other)], "areas": areas, "output_path": str(bad)}),
        check=False).json()
    assert res["rejected"] and "does not align" in res["reason"] and not bad.exists()


@pytest.mark.parametrize("case", ["missing", "corrupt", "bad_json", "bad_request",
                                  "bad_tool_args"])


def test_j7_errors_are_one_line(cli, photo, tmp_path, case):
    if case == "missing":
        r = cli("ai", "prepare", tmp_path / "nope.dng", check=False)
    elif case == "corrupt":
        bad = tmp_path / "bad.dng"
        bad.write_bytes(b"not a raw file")
        r = cli("ai", "prepare", bad, check=False)
    elif case == "bad_json":
        req = cli("ai", "prepare", photo).json()["request"]
        bad = tmp_path / "a.json"
        bad.write_text("{not json", encoding="utf-8")
        r = cli("ai", "submit", req, bad, check=False)
    elif case == "bad_request":
        r = cli("ai", "submit", tmp_path / "no-such-request", tmp_path / "a.json", check=False)
    else:
        r = cli("tool", "run", "render_image",
                json.dumps({"image_path": str(photo), "output_path": "o.jpg", "params": {}}),
                check=False)
        assert "did you mean 'input_path'" in r.err
    assert r.code != 0
    assert r.err.startswith("error:") and len(r.err.strip().splitlines()) == 1, r.err
    assert "Traceback" not in r.err


def test_j8_state_dir_keeps_photo_folder_clean(cli, photo, answer, tmp_path):
    env = {"LUMORA_HOME": str(tmp_path / "state")}
    req = cli("ai", "prepare", photo, extra_env=env).json()["request"]
    cli("ai", "submit", req, answer({"tone": {"contrast": 0.2}}), extra_env=env)
    assert not (photo.parent / ".lumora").exists()
    assert (tmp_path / "state").is_dir()


def test_j9_cull_keeps_lightroom_sidecar(cli, photo):
    side = photo.with_suffix(".xmp")
    side.write_text(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
        'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
        'xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" xmp:Rating="-1" '
        'crs:Exposure2012="+0.35"/></rdf:RDF></x:xmpmeta>', encoding="utf-8")
    r = cli("cull", photo.parent, "--write-xmp")
    assert "photo.dng" in r.out and "kept" in r.err
    text = side.read_text(encoding="utf-8")
    assert 'crs:Exposure2012="+0.35"' in text and 'xmp:Rating="-1"' in text
    r = cli("cull", photo.parent, "--write-xmp", "--overwrite-ratings")
    score = float(r.out.split()[0])
    assert f'xmp:Rating="{max(1, round(score * 5))}"' in side.read_text(encoding="utf-8")
    assert "kept" not in r.err
    assert 'crs:Exposure2012="+0.35"' in side.read_text(encoding="utf-8")


def test_j9b_cull_a_shoot(cli, tmp_path):
    """Scan, let an outside AI choose, overrule it by hand, write ratings, get the jobs."""
    from tests.synthetic import detail_scene, landscape_scene
    from tests.test_cull_workflow import blur, write

    d = tmp_path / "trip"
    d.mkdir()
    for i, sigma in enumerate((0.5, 2.0)):
        write(d / f"b{i}.jpg", blur(detail_scene(300, 400), sigma), i)
    write(d / "z.jpg", landscape_scene(300, 400)[0], 900)

    def tool(name, **args):
        return cli("tool", "run", name, json.dumps(args)).json()

    groups = tool("cull_scan", folder=str(d))["group_list"]
    assert [g["kind"] for g in groups] == ["burst", "single"]
    req = tool("prepare_cull_group", folder=str(d))["request"]
    plan = {"groups": [
        {"group": "g1", "frames": [{"id": "f1", "keep": False, "rating": 1, "reason": "blink"},
                                   {"id": "f2", "keep": True, "rating": 4, "reason": "smile"}]},
        {"group": "g2", "frames": [{"id": "f3", "keep": True, "rating": 3}]}]}
    assert tool("cull_group", request=req, plan=plan, decided_by="claude")["remaining"] == 0
    tool("cull_set", folder=str(d), photos=["b0.jpg"], rating=5)
    r = cli("cull", d, "--write-xmp", "--plan")
    assert 'xmp:Rating="5"' in (d / "b0.xmp").read_text(encoding="utf-8")
    assert 'xmp:Rating="4"' in (d / "b1.xmp").read_text(encoding="utf-8")
    assert r.out.count('"prepare_edit"') == 3


def test_j10_batch_sync_and_export(cli, tmp_path, answer):
    d = tmp_path / "night"
    d.mkdir()
    files = [write_dng(d / f"f{i}.dng", scene_rgb(seed=i)) for i in range(3)]
    req = cli("ai", "prepare", files[0]).json()["request"]
    cli("ai", "submit", req, answer({"tone": {"contrast": 0.25}}))
    synced = cli("ai", "sync", files[0], *files[1:], "--only", "tone").json()
    assert len(synced) == 2 and all(s["node"] for s in synced)
    hist = cli("ai", "history", files[2]).out
    assert "sync" in hist
    # skin matching says why it did nothing on photos without faces (#136)
    skin = cli("ai", "sync", files[0], files[1], "--only", "tone", "--match-skin").json()
    assert skin[0]["skin"]["matched"] is False and skin[0]["skin"]["note"]
    # colour looks for the set on one sheet; one picked on a photo, its dose lowered later
    looks = cli("ai", "looks", *files, "--look", "violet_gold", "--strength", "0.4",
                "--strength", "0.7").json()
    assert Path(looks["images"][0]).is_file()
    assert [len(p["variants"]) for p in looks["photos"]] == [2, 2, 2]
    bold = looks["photos"][0]["variants"][1]["node"]
    cli("ai", "select", files[0], bold)
    cli("ai", "strength", files[0], bold, "0.5")
    assert cli("ai", "looks", files[0], "--look", "mauve", check=False).code != 0
    out = tmp_path / "export"
    r = cli("ai", "export", *files, "--out-dir", out, "--format", "jpg", "--max-side", "64",
            "--device", "cpu")
    assert sorted(p.name for p in out.iterdir()) == ["f0.jpg", "f1.jpg", "f2.jpg"]
    assert len(r.json()) == 3
    # headless grading of several photos at once, rule fallback, one file each
    auto_out = tmp_path / "auto"
    cli("ai", "auto", *files[1:], "--out-dir", auto_out, "--local-only")
    assert sorted(p.name for p in auto_out.iterdir()) == ["f1.tif", "f2.tif"]


def test_j11_night_sky_cleanup_is_sky_only(cli, tmp_path):
    """A night landscape with a light-pollution dome: the CLI tool corrects the sky, leaves
    the ground untouched, and reports where; a frame with no sky is left alone (#77); a
    stack's background is removed from the sky only (#64)."""
    from lumora.core.io import read_image, write_linear_tiff
    from tests.synthetic import night_landscape

    img, sky, _ = night_landscape()
    src = write_linear_tiff(img, tmp_path / "night.tif")
    out = tmp_path / "clean.tif"
    res = cli("tool", "run", "process_milky_way", json.dumps(
        {"input_path": str(src), "output_path": str(out), "save_layers": True})).json()
    assert res["sky"]["source"] == "auto" and res["warnings"] == []
    assert res["foreground"]["mean_change_pct"] < 1.0
    assert {"sky", "ground"} <= set(res["metrics"]["regions"])
    assert res["metrics"]["mask"]["mask_coverage_pct"] > 30
    assert isinstance(res["checks"], list)
    assert (tmp_path / "clean_mask.png").is_file()
    got = read_image(out).data
    low = slice(int(0.8 * img.shape[0]), None)
    np.testing.assert_array_equal(got[low], img[low])
    assert not np.array_equal(got[:100], img[:100])

    # fade the faint stars only: the brightest stay as they are, and so does the ground
    faded = cli("tool", "run", "process_milky_way", json.dumps(
        {"input_path": str(src), "output_path": str(tmp_path / "faded.tif"), "plan": {
            "remove_gradient": False, "star_reduction": 0.7, "keep_bright_stars": 0.05}})).json()
    stars = faded["star_reduction"]
    assert 0 < stars["kept"] < stars["stars"] and 0 < stars["footprint_pct"] < 60
    got = read_image(tmp_path / "faded.tif").data
    np.testing.assert_array_equal(got[low], img[low])
    assert (got <= img).all() and not np.array_equal(got, img)

    diffused = tmp_path / "diffused.tif"
    cli("tool", "run", "process_milky_way", json.dumps(
        {"input_path": str(src), "output_path": str(diffused), "plan": {
            "remove_gradient": False, "soft_star_glow": {"glow_strength": .6,
                                                        "bright_fraction": .1}}}))
    got = read_image(diffused).data
    np.testing.assert_array_equal(got[low], img[low])
    assert (got > img).any()

    # optional H-alpha step on the cleaned sky, with a guide image and the sky mask
    guide = tmp_path / "guide.png"
    from lumora.core.frames import save_mask

    save_mask(np.ones(img.shape[:2], np.float32), guide)
    ha = cli("tool", "run", "enhance_emission_nebulae", json.dumps(
        {"input_path": str(out), "output_path": str(tmp_path / "ha.tif"), "guide": "file",
         "guide_path": str(guide), "mask_path": str(tmp_path / "clean_mask.png"),
         "strength": 4.0})).json()
    assert ha["decided_by"] == "user" and len(ha["clip_pct"]) == 3
    np.testing.assert_array_equal(read_image(tmp_path / "ha.tif").data[low], img[low])

    # star separation (#65): the two layers add back to the cleaned image
    sep = cli("tool", "run", "separate_stars", json.dumps(
        {"input_path": str(out), "output_path": str(tmp_path / "starless.tif")})).json()
    starless = read_image(sep["output_path"]).data
    stars = read_image(sep["stars_path"]).data
    np.testing.assert_allclose(starless + stars, read_image(out).data, atol=1e-4)
    assert 0 < sep["star_flux_pct"] < 50
    # a stack with a dome in one corner: remove_background flattens the sky only (#64)
    from tests.synthetic import background_scene

    scene = background_scene(ground=0.01, band=0.0)
    stack = write_linear_tiff(scene["image"], tmp_path / "stack.tif")
    bg = cli("tool", "run", "remove_background", json.dumps(
        {"input_path": str(stack), "output_path": str(tmp_path / "stack_clean.tif"),
         "plan": {"horizon": [[0, 0.8], [1, 0.8]]}, "preview": None})).json()
    assert bg["removed"] and bg["residual_gradient_pct"]["after"] < 5
    ground = slice(200, None)  # the foreground below the horizon's feather
    np.testing.assert_array_equal(read_image(tmp_path / "stack_clean.tif").data[ground],
                                  scene["image"][ground])

    flat = np.full((120, 160, 3), 0.02, np.float32)
    src2 = write_linear_tiff(flat, tmp_path / "flat.tif")
    res2 = cli("tool", "run", "process_milky_way", json.dumps(
        {"input_path": str(src2), "output_path": str(tmp_path / "flat_out.tif")})).json()
    assert res2["sky"]["source"] == "none" and res2["warnings"]
    np.testing.assert_array_equal(read_image(tmp_path / "flat_out.tif").data, flat)


def test_j12_meteor_radiant_from_a_plate_solution(cli, tmp_path):
    """Meteor detection with the user's own plate solution (.wcs): the shower radiant is
    placed and every candidate gets its radiant offset (#79); a shower-only composite keeps
    just the members (#62)."""
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import shower_sequence
    from tests.test_radiant import _gem_wcs_and_radiant

    wcs, rxy = _gem_wcs_and_radiant()
    frames, segs, member = shower_sequence(rxy, n_members=4, n_sporadic=1)
    files = [str(write_linear_tiff(f, tmp_path / f"m{i}.tif")) for i, f in enumerate(frames)]
    (tmp_path / "night.wcs").write_bytes(wcs.to_header())
    info = cli("tool", "run", "detect_meteors", json.dumps(
        {"files": files, "shower": "geminids", "wcs_path": str(tmp_path / "night.wcs"),
         "capture_time": "2026-12-14T02:00:00"})).json()
    assert info["radiant"]["source"] == "wcs_file" and info["radiant"]["shower"] == "GEM"
    offsets = {c["frame"] - 1: c["radiant_offset_deg"] for c in info["candidates"]}
    assert [offsets[k] <= 15 for k in range(len(segs))] == member

    # a shower-only composite keeps the members and says why each sporadic was dropped (#62)
    base = write_linear_tiff(np.median(np.stack(frames), axis=0), tmp_path / "base.tif")
    comp = cli("tool", "run", "composite_meteors", json.dumps(
        {"review_request": info["request"], "base_path": str(base), "preview": None,
         "output_path": str(tmp_path / "shower.tif"),
         "layers_path": str(tmp_path / "shower.psd"),
         "filters": {"shower_only": True, "radiant_tolerance_deg": 15}})).json()
    assert len(comp["included"]) == sum(member)
    assert [d["reason"] for d in comp["dropped"]] == ["off_radiant"] * (len(member) - sum(member))
    assert comp["locked_filters"] == ["radiant_tolerance_deg", "shower_only"]
    # and every member is a layer of its own for Photoshop (#13)
    psd = pytest.importorskip("psd_tools").PSDImage.open(comp["layers_path"])
    assert [x.name for x in psd] == ["Base", "Meteors"]
    assert [x.name for x in psd[1]] == comp["included"]

def test_j13_compute_device(cli, tmp_path):
    """`lumora doctor` shows the default device; stack_astro reports the device it used and
    refuses a GPU that is not there before loading anything (owner decision 2026-12-15)."""
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import night_sequence

    doc = cli("doctor", extra_env={"LUMORA_DEVICE": "cpu"}).json()
    assert doc["device"]["default_device"] == "cpu" and "torch" in doc["device"]
    assert isinstance(doc["onnx_providers"], list)
    frames, _ = night_sequence(n=4)
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    out = tmp_path / "stack.tif"
    res = cli("tool", "run", "stack_astro", json.dumps(
        {"files": files, "output_path": str(out)}), extra_env={"LUMORA_DEVICE": "cpu"}).json()
    assert res["device"] == "cpu" and out.is_file()
    bad = cli("tool", "run", "stack_astro", json.dumps(
        {"files": files, "output_path": str(tmp_path / "x.tif"), "device": "gpu0"}),
        check=False)
    assert bad.code != 0 and "unknown device" in bad.err and not (tmp_path / "x.tif").exists()


def test_j14_tracked_sky_joins_its_own_foreground(cli, tmp_path):
    """A sky stacked on the stars and a foreground shot on its own, the camera pointed slightly
    elsewhere: joined through a prepared request, cleaned with the matte, then graded."""
    from lumora.core.io import read_image, write_linear_tiff
    from tests.synthetic import sky_and_foreground

    t = sky_and_foreground(move=(30, -12))
    sky = str(write_linear_tiff(t["sky"], tmp_path / "sky.tif"))
    land = str(write_linear_tiff(t["ground"], tmp_path / "land.tif"))
    req = cli("tool", "run", "prepare_sky_join", json.dumps(
        {"sky_path": sky, "ground_path": land})).json()
    out = tmp_path / "joined.tif"
    res = cli("tool", "run", "join_sky", json.dumps(
        {"request": req["request"], "plan": {"sky_ev": -0.3}, "output_path": str(out)})).json()
    x0, y0, x1, y1 = res["join"]["crop"]
    got = read_image(out).data
    assert got.shape[:2] == (y1 - y0, x1 - x0) and 25 < res["join"]["moved_px"] < 36
    np.testing.assert_array_equal(got[-60:], t["ground"][y0:y1, x0:x1][-60:])
    clean = cli("tool", "run", "remove_background", json.dumps(
        {"input_path": str(out), "output_path": str(tmp_path / "clean.tif"),
         "mask_path": res["matte_path"]})).json()
    assert cli("ai", "prepare", clean["output_path"]).json()["request"]


def test_j18_star_trails_show_through_an_arch(cli, tmp_path):
    """Star trails behind a rock arch through a prepared request: trails run in the opening
    too, the rock around it stays free of them, and the answer to "how long for 110 degrees"
    comes with the result."""
    from lumora.core.io import read_image, write_linear_tiff
    from tests.synthetic import night_arch

    frames, truth = night_arch()
    files = [str(write_linear_tiff(f, tmp_path / f"a{i}.tif")) for i, f in enumerate(frames)]
    req = cli("tool", "run", "prepare_star_trails", json.dumps({"files": files})).json()
    out = tmp_path / "trails.tif"
    res = cli("tool", "run", "stack_star_trails", json.dumps(
        {"request": req["request"], "output_path": str(out), "target_degrees": 110,
         "plan": {"gap_steps": 1, "sky": "stars"}})).json()
    assert res["turned"]["hours_for_target"] == 7.31
    got, still = read_image(out).data, np.median(frames, axis=0)
    lit = (got - still).mean(2) > 0.05
    core = cv2.erode(truth.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    rock = cv2.dilate(truth.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    assert lit[120:][core[120:]].mean() > 0.2 and lit[rock].mean() < 0.001


def test_j14_astro_stack_follows_the_skyline(cli, tmp_path):
    """Stacking an untracked night with a tree in front of the sky: the composite takes the
    tree from the as-shot stack instead of the star-registered sky, and reports the
    skyline (#66)."""
    from lumora.core.io import read_image, write_linear_tiff
    from tests.test_skyline import _windy_tree_night

    frames, _, tree = _windy_tree_night()
    files = [str(write_linear_tiff(f, tmp_path / f"t{i}.tif")) for i, f in enumerate(frames)]
    out = tmp_path / "stack.tif"
    res = cli("tool", "run", "stack_astro", json.dumps(
        {"files": files, "output_path": str(out), "save_layers": True,
         "plan": {"reference": 4, "method": "median", "horizon": [[0, 0.62], [1, 0.62]]},
         "preview": None})).json()
    assert set(res["skyline"]) >= {"horizon_step_px", "band_px", "occluder_pct",
                                   "seam_contrast_pct"}
    assert res["skyline"]["occluder_pct"] > 0
    comp = read_image(out).data
    ground = read_image(tmp_path / "stack_ground.tif").data
    np.testing.assert_allclose(comp[tree], ground[tree], atol=1e-6)


def test_j14_dark_and_flat_frames_clean_a_raw_stack(cli, tmp_path):
    """RAW subs from a sensor with glow and hot pixels behind a shading lens: prepared with
    their darks and flats, stacked from the request, even from edge to edge."""
    from lumora.core.color import luminance
    from lumora.core.io import read_image
    from tests.test_calibration import H, Sensor, W

    s, scene = Sensor(), np.full((H, W, 3), 0.1, np.float32)
    subs = [s.write(tmp_path / f"s{i}.dng", scene) for i in range(3)]
    cal = {"darks": [s.write(tmp_path / f"d{i}.dng", 0.0) for i in range(5)],
           "flats": [s.write(tmp_path / f"f{i}.dng", 0.5, dark=0) for i in range(5)]}
    req = cli("tool", "run", "prepare_astro_stack", json.dumps(
        {"files": subs, "calibration": cal})).json()
    out = tmp_path / "stack.tif"
    res = cli("tool", "run", "stack_astro", json.dumps(
        {"request": req["request"], "output_path": str(out), "preview": None,
         "plan": {"method": "median", "separate_ground": False}})).json()
    assert res["calibration"]["darks_used"] == res["calibration"]["flats_used"] == 5
    y = luminance(read_image(out).data)[4:-4, 4:-4]
    assert np.percentile(np.abs(y / np.median(y) - 1), 99) < 0.03


def test_j14_a_folder_of_raw_files_becomes_one_night_landscape(cli, tmp_path):
    """One evening in a folder: tracked sky, bracketed land at two focus distances, darks and
    flats. The AI looks at the sorting, then one call makes the picture to grade."""
    from lumora.core.io import read_image
    from tests.synthetic import night_shoot

    folder, out = tmp_path / "evening", tmp_path / "night.tif"
    folder.mkdir()
    night_shoot(folder, h=300, w=450, subs=4)
    req = cli("tool", "run", "prepare_night_sets", json.dumps({"files": [str(folder)]})).json()
    assert req["task"] == "night_sets" and req["images"]
    res = cli("tool", "run", "run_pipeline", json.dumps(
        {"recipe": "night_landscape", "files": [str(folder)], "output_path": str(out),
         "plans": {"night_sets": {"sky": ["0-3"], "foreground": [["4-6"], ["7-9"]],
                                  "darks": ["10-15"], "flats": ["16-21"]}}})).json()
    assert res["status"] == "done" and not res["sets"]["unused"]
    assert Path(res["matte_path"]).is_file() and read_image(out).data.shape[2] == 3
    assert cli("ai", "prepare", str(out)).json()["request"]


def test_j15_astro_stack_self_check_and_frame_mask(cli, tmp_path):
    """Stacking a night with a wrong exposure, a bumped tripod and a car light: the rule
    plan rejects those frames with a reason each; a frame mask hides the car light in its
    own frame only, so that frame stays in the stack (#83)."""
    from lumora.core.io import read_image, write_linear_tiff
    from tests.test_frame_checks import _bad_night

    frames, _ = _bad_night()
    files = [str(write_linear_tiff(f, tmp_path / f"n{i}.tif")) for i, f in enumerate(frames)]
    out = tmp_path / "stack.tif"
    res = cli("tool", "run", "stack_astro", json.dumps(
        {"files": files, "output_path": str(out), "preview": None})).json()
    reasons = {int(k): v for k, v in res["plan"]["exclude_reasons"].items()}
    assert sorted(reasons) == [2, 4, 6] and "tripod" in reasons[4]
    assert read_image(out).data.shape == frames[0].shape

    light = [[[0.15, 0.8], [0.45, 0.8], [0.45, 1.0], [0.15, 1.0]]]
    plan = {**res["plan"], "exclude": [2, 4], "exclude_reasons": {}}
    res2 = cli("tool", "run", "stack_astro", json.dumps(
        {"files": files, "output_path": str(tmp_path / "masked.tif"), "plan": plan,
         "frame_masks": [{"frame": 6, "polygons": light}], "preview": None})).json()
    assert res2["plan"]["exclude"] == [2, 4]
    lit = read_image(out).data[195:235, 70:110].mean()
    assert abs(read_image(tmp_path / "masked.tif").data[195:235, 70:110].mean() - lit) < 0.01


def test_j16_straight_buildings_and_clean_edges(cli, tmp_path):
    """Measure, make a leaning house upright, take the purple off its edges, export (#131, #127)."""
    from lumora.core.io import write_output
    from tests.test_upright import facade, looked_up

    img = facade()
    dark = img[..., 0] < 0.3
    img[:, 1:][dark[:, :-1] & ~dark[:, 1:]] = (0.30, 0.08, 0.60)
    photo = tmp_path / "house.tif"
    write_output(looked_up(img, 0.4), photo)

    def run(name, **args):
        return cli("tool", "run", name, json.dumps({"input_path": str(photo), **args})).json()

    assert "no lens correction" in run("lens_profile")["note"]  # no EXIF: says so, goes on
    assert run("measure_level")["upright"]["perspective_v"] > 0.3
    assert run("auto_framing", upright=True)["geometry"]["perspective_v"] > 0.3
    assert run("measure_fringing")["purple"]["edge_pct"] > 1
    assert run("auto_defringe")["purple"] > 0
    out = tmp_path / "house.jpg"
    cli("ai", "render", photo, out)
    assert out.is_file()
    params = _session(photo).current()
    assert params.geometry.perspective_v > 0.3 and params.lens.defringe_purple > 0


def test_j17_timelapse_with_even_light(cli, tmp_path):
    """A timelapse from the plan to numbered frames: a car lights up part of the scene for a
    moment, the rest of the picture must not get darker, and the check says how even the
    result is."""
    from lumora.core.io import read_image, write_linear_tiff
    from tests.synthetic import gradient_sky_scene

    base = gradient_sky_scene(60, 90) * 0.5
    files = []
    for i in range(10):
        f = base.astype(np.float32).copy()
        if i == 5:
            f[35:, 20:75] += 0.4
        files.append(str(write_linear_tiff(f, tmp_path / f"t{i}.tif")))
    req = cli("tool", "run", "prepare_timelapse", json.dumps({"files": files})).json()
    planned = cli("tool", "run", "plan_timelapse", json.dumps({"request": req["request"], "plan": {
        "keyframes": [0, 9], "deflicker_window": 5, "ignore_passing_lights": True,
        "limit_corrections": True}})).json()
    assert [k["index"] for k in planned["keyframes"]] == [0, 9]
    out = tmp_path / "frames"
    res = cli("tool", "run", "render_timelapse", json.dumps(
        {"request": req["request"], "output_dir": str(out), "format": "tif"})).json()
    sky = [float(read_image(out / f"{i:05d}.tif").data[:20].mean()) for i in range(10)]
    assert max(sky) / min(sky) < 1.02
    assert res["exposure"]["largest_jump_ev"]["after"] < 0.05
    assert Path(res["exposure"]["chart_path"]).is_file()
    assert len(json.loads(Path(res["exposure"]["data_path"]).read_text())["gain_ev"]) == 10


def test_j18_star_trails_drawn_on_to_a_chosen_angle(cli, tmp_path):
    """A real sequence of 13 degrees asked to 60: the real stack is written as always, the
    longer one is a second file that says in its name, in the result and inside the file (also
    after grading and export) that it is extended. A target the camera already reached is
    refused with a reason and the real stack is still there."""
    pytest.importorskip("exifread")
    from lumora.core.io import read_image
    from tests.synthetic import turning_sky, write_night_file

    sky = turning_sky()
    files = [str(write_night_file(tmp_path / f"n{i}.tif", f, s))
             for i, (f, s) in enumerate(zip(sky["frames"], sky["seconds"], strict=True))]
    out = tmp_path / "trails.tif"
    args = {"files": files, "output_path": str(out), "plan": {"horizon": [[0, 0.77], [1, 0.77]]}}
    res = cli("tool", "run", "stack_star_trails", json.dumps(
        {**args, "extend_to_degrees": 60})).json()
    ext = res["extended"]
    longer = tmp_path / "trails_extended_60deg.tif"
    assert Path(ext["output_path"]) == longer and out.is_file()
    assert ext["photographed_degrees"] == pytest.approx(13, abs=0.2)
    assert "Extended star trails" in ext["label"] and Path(ext["preview_path"]).is_file()
    real, drawn = read_image(out).data, read_image(longer).data
    lit = [(x[:200].mean(2) > 0.05).mean() for x in (real, drawn * 2 ** -ext["exposure_ev"])]
    assert lit[1] > 2 * lit[0]
    assert ext["label"].encode() in longer.read_bytes()
    assert b"Extended star trails" not in out.read_bytes()
    jpg = tmp_path / "final.jpg"
    cli("ai", "render", longer, jpg)
    assert ext["label"].encode() in jpg.read_bytes()

    short = cli("tool", "run", "stack_star_trails", json.dumps(
        {**args, "output_path": str(tmp_path / "again.tif"), "extend_to_degrees": 10})).json()
    assert short["extended"]["rejected"] and "already" in short["extended"]["reason"]
    assert (tmp_path / "again.tif").is_file()
    assert not list(tmp_path.glob("again_extended*"))


def test_j19_one_edit_for_a_scene(cli, tmp_path):
    """Three photos of one scene: one request, one plan, all three edited and on one sheet."""
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import detail_scene

    img = detail_scene()
    files = [str(write_linear_tiff(img * gain, tmp_path / f"photo{i}.tif"))
             for i, gain in enumerate((.5, .6, .7))]
    args = {"files": files}
    start = cli("tool", "run", "edit_batch", json.dumps(args)).json()
    assert len(start["requests"]) == 1
    args["answers"] = [{"request": start["requests"][0]["request"],
                        "answer": plan_answer({"tone": {"contrast": .25}})}]
    result = cli("tool", "run", "edit_batch", json.dumps(args)).json()
    assert len(result["photos"]) == 3 and Path(result["images"][0]).is_file()


def test_j21_film_strips(cli, tmp_path):
    """Six finished photos become two strips of film, toned as the film named on the edge."""
    from lumora.core.io import write_preview
    from tests.synthetic import detail_scene

    files = [write_preview(detail_scene(seed=i), tmp_path / f"p{i}.jpg") for i in range(6)]
    out = tmp_path / "out" / "strips.jpg"
    res = cli("filmstrip", *files, "--stock", "rvp", "--stock", "rdp", "--grain", "0.2",
              "--long-side", "1200", "--out", out).json()
    assert [(s["edge_text"], len(s["files"])) for s in res["strips"]] == [("RVP 50", 3),
                                                                          ("RDP III", 3)]
    assert max(cv2.imread(str(out)).shape) == 1200


def test_j20_wide_angle_night(cli, tmp_path):
    """Wide-angle frames of a turning sky: align_sky places every frame on one sky, and the
    stack registers them through the lens because the rigid warp misses the corners (#78)."""
    from lumora.core.io import read_image, write_linear_tiff
    from lumora.multi.skymap import Lens, SkyAlignment, rotation_angle_deg
    from tests.synthetic import render_sky, rotation_ypr, sky_catalog

    lens, pole, cam = Lens.from_focal_mm(14, 720, 480), rotation_ypr(0, 40), rotation_ypr(25, 35)
    cams = [cam @ pole.T @ rotation_ypr(0, 0, 2.0 * i) @ pole for i in range(3)]
    files = [str(write_linear_tiff(render_sky(lens, c, sky_catalog(), seed=i),
                                   tmp_path / f"w{i}.tif")) for i, c in enumerate(cams)]

    sky = tmp_path / "sky.json"
    res = cli("tool", "run", "align_sky", json.dumps(
        {"frames": [{"path": f, "focal_mm": 14.0} for f in files], "output_path": str(sky),
         "reference": 0})).json()
    assert res["solved"] == 3
    al = SkyAlignment.from_json(json.loads(sky.read_text()))
    assert rotation_angle_deg(al.frames[2].R(), cams[0] @ cams[2].T) < 0.05

    prep = cli("tool", "run", "prepare_astro_stack", json.dumps(
        {"files": files, "lens": {"focal_mm": 14.0}})).json()
    out = tmp_path / "stack.tif"
    res = cli("tool", "run", "stack_astro", json.dumps(
        {"request": prep["request"], "output_path": str(out)})).json()
    assert res["plan"]["registration"] == "wide"
    reg = res["registration"]
    assert reg["frames"] == reg["through_lens"] == 2
    assert reg["residual_px"]["corner"] < 1.0 < reg["rigid_px"]["corner"]
    assert read_image(out).data.shape == (480, 720, 3)


def test_j22_film_scans_become_a_version_that_photos_can_use(cli, tmp_path, monkeypatch):
    """Scans of a roll: areas are proposed, chosen and measured into the person's own film
    library, found there by the film's name, and its grain goes on a photo. A file with a
    mistake gets reasons."""
    import cv2

    from tests.synthetic import film_grain

    monkeypatch.setenv("LUMORA_FILMS", str(tmp_path / "films"))
    files = []
    for i in range(2):
        img = 0.55 + film_grain(700, 900, 10.0, seed=i) + (0.04, 0, 0.02)  # a wall
        img[350:] = 0.3 + 0.2 * np.random.default_rng(i).random((350, 900, 3))  # leaves
        files.append(str(tmp_path / f"secret-name-{i}.png"))
        cv2.imwrite(files[-1], (np.clip(img, 0, 1) * 255).round().astype(np.uint8))
    prep = cli("tool", "run", "prepare_film_grain",
               json.dumps({"files": files, "um_per_px": 10.0})).json()
    assert prep["usable"] and len(prep["images"]) == 2
    from lumora.ai import external

    task, req, _ = external.load(prep["request"])
    keep = task.fallback(req).keep
    args = {"request": prep["request"],
            "plan": {"keep": keep, "reason": "Even wall in both frames.", "confidence": 0.6,
                     "name": {"scene": "forest-path", "light": "overcast"},
                     "about": {"summary": "Fine grain."}},
            "film": {"id": "kodak-gold-200", "identity": "box", "format": "135",
                     "process": "C-41"}}
    got = cli("tool", "run", "submit_film_grain", json.dumps(args)).json()
    out = Path(got["output_path"])
    assert got["ok"] and got["grades"]["grain"]["grade"] == "usable"
    assert got["levels"][0]["frames"] == 2 and got["levels"][0]["frames_agree"] < 1.3
    assert "secret-name" not in out.read_text(encoding="utf-8")

    found = cli("tool", "run", "list_film_grains", json.dumps({"film": "gold 200"})).json()
    assert [v["id"] for v in found["library"]] == ["kodak-gold-200/forest-path-overcast"]
    plain, grainy = tmp_path / "plain.png", tmp_path / "grainy.png"
    cv2.imwrite(str(tmp_path / "photo.png"), np.full((400, 600, 3), 128, np.uint8))
    for path, amount in ((plain, 0), (grainy, 1)):
        cli("tool", "run", "render_image", json.dumps({
            "input_path": str(tmp_path / "photo.png"), "output_path": str(path),
            "params": {"film": {"grain": amount, "grain_film": found["library"][0]["id"]}}}))
    assert cv2.imread(str(grainy)).std() > cv2.imread(str(plain)).std() + 0.5

    prep = cli("tool", "run", "prepare_film_look",
               json.dumps({"files": files, "um_per_px": 10.0})).json()
    seen = [{"photo": i, "light": "overcast",
             "things": [{"kind": "concrete", "box": [0.1, 0.1, 0.5, 0.4]}]} for i in range(2)]
    look = cli("tool", "run", "submit_film_look", json.dumps({
        "request": prep["request"], "add_to": got["id"],
        "plan": {"photos": seen, "reason": "One wall.", "confidence": 0.3}})).json()
    assert look["ok"] and look["id"] == got["id"] and look["reads"]["greys"] == 2
    tinted = tmp_path / "tinted.png"
    cli("tool", "run", "render_image", json.dumps({
        "input_path": str(tmp_path / "photo.png"), "output_path": str(tinted),
        "params": {"film": {"look_film": look["id"]}}}))
    blue, green, red = cv2.imread(str(tinted)).mean((0, 1))
    assert red > green + 3 and blue > green  # the wall's pink cast, on a grey photo

    doc = json.loads(out.read_text(encoding="utf-8"))
    doc["confidence"]["grain"]["value"] = 0.99
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps(doc), encoding="utf-8")
    got = cli("tool", "run", "check_film_version", json.dumps({"path": str(wrong)})).json()
    assert not got["ok"] and "confidence.grain" in got["errors"][0]
