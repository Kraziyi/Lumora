"""Exports for a purpose (#128, #130, #134): colour space, size, sharpening, HDR gain map,
recipes, credit text and protection of sensitive positions. None of it touches the edit."""

from __future__ import annotations

import io
import json
import re
import struct
from pathlib import Path

import cv2
import exifread
import numpy as np
import pytest
import tifffile

from lumora.agent.tools import run_tool
from lumora.ai.session import EditSession
from lumora.core.export import ExportOptions, load_export_config, output_sharpen, upscale
from lumora.core.io import SPACES, read_image, write_linear_tiff, write_tiff16
from lumora.core.metadata import exif_tiff, jpeg_add
from tests.synthetic import detail_scene, landscape_scene

Image = pytest.importorskip("PIL.Image")
ImageCms = pytest.importorskip("PIL.ImageCms")

GPS = {1: "N", 2: [(47, 1), (36, 1), (0, 1)], 3: "W", 4: [(122, 1), (19, 1), (0, 1)]}


@pytest.fixture
def photo(tmp_path):
    """A JPEG with a position, in its own folder."""
    img = landscape_scene()[0]
    from lumora.core.io import encode_display

    ok, enc = cv2.imencode(".jpg", encode_display(img, np.uint8)[..., ::-1])
    p = tmp_path / "in" / "lake.jpg"
    p.parent.mkdir()
    p.write_bytes(jpeg_add(enc.tobytes(), exif_tiff({"make": "Phone"}, GPS), None))
    return p


def config(photo, text: str) -> None:
    d = photo.parent / ".lumora"
    d.mkdir(exist_ok=True)
    (d / "config.toml").write_text(text, encoding="utf-8")


def has_gps(path) -> bool:
    with open(path, "rb") as fh:
        return "GPS GPSLatitude" in exifread.process_file(fh, details=False)


def xmp_of(path) -> str:
    data = path.read_bytes()
    parts = re.findall(rb"<x:xmpmeta.*?</x:xmpmeta>", data, re.S)
    assert len(parts) <= 1, "one packet per picture"
    return parts[0].decode() if parts else ""


# ---- colour spaces --------------------------------------------------------------------------

def _lab(rgb16: np.ndarray, icc: bytes) -> np.ndarray:
    """What LittleCMS makes of the file's pixels with the file's own profile."""
    src, lab = ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("LAB")
    t = ImageCms.buildTransform(src, lab, "RGB", "LAB",
                                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
    im = Image.fromarray((rgb16 / 257.0 + 0.5).astype(np.uint8))
    x = np.asarray(ImageCms.applyTransform(im, t))
    return np.stack([x[..., 0] * (100 / 255), x[..., 1].astype(np.int8),
                     x[..., 2].astype(np.int8)], -1).astype(np.float64)


def _reference_lab(work: np.ndarray) -> np.ndarray:
    from lumora.core.color import RGB_TO_XYZ
    from lumora.core.icc import D65_TO_D50

    white = D65_TO_D50 @ RGB_TO_XYZ @ np.ones(3)
    t = np.einsum("ij,...j->...i", D65_TO_D50 @ RGB_TO_XYZ, work.astype(np.float64)) / white
    f = np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


@pytest.mark.parametrize("space", sorted(SPACES))
def test_colours_read_back_through_the_embedded_profile(tmp_path, space):
    """An independent reader (LittleCMS) sees the colours the edit had: nothing shifts."""
    rng = np.random.default_rng(1)
    # inside every space: pull random colours towards grey
    rgb = rng.uniform(0.05, 0.8, (6, 6, 3)).astype(np.float32)
    work = rgb.mean(-1, keepdims=True) * 0.7 + rgb * 0.3
    p = write_tiff16(np.repeat(np.repeat(work, 4, 0), 4, 1), tmp_path / "x.tif", space=space)
    with tifffile.TiffFile(p) as t:
        icc, px = t.pages[0].tags[34675].value, t.pages[0].asarray()
    d = np.linalg.norm(_lab(px[::4, ::4], bytes(icc)) - _reference_lab(work), axis=-1)
    assert d.mean() < 0.7 and d.max() < 1.3  # includes the 8-bit Lab rounding of the reader


def test_wide_colours_survive_only_in_wide_spaces(tmp_path):
    green = np.zeros((8, 8, 3), np.float32)
    green[..., 1], green[..., 0] = 0.5, 0.1  # far outside sRGB
    chroma = {}
    for space in SPACES:
        p = write_tiff16(green, tmp_path / f"{space}.tif", space=space)
        with tifffile.TiffFile(p) as t:
            lab = _lab(t.pages[0].asarray(), bytes(t.pages[0].tags[34675].value))
        chroma[space] = float(np.hypot(lab[..., 1], lab[..., 2]).mean())
        back = read_image(p).data  # our own reader honours the profile too
        assert np.all(np.isfinite(back))
    assert chroma["srgb"] < chroma["display-p3"] < chroma["rec2020"]
    assert chroma["srgb"] < chroma["adobe-rgb"]


def test_png_carries_its_profile_and_credit(photo, tmp_path):
    config(photo, '[export]\nauthor = "A. Person"\n')
    r = run_tool("edit_render", {"input_path": str(photo), "color_space": "display-p3",
                                 "output_path": str(tmp_path / "x.png")})
    im = Image.open(r["output"])
    im.load()
    assert "P3" in ImageCms.getProfileDescription(
        ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"])))
    assert "A. Person" in xmp_of(tmp_path / "x.png")


# ---- size and sharpness ---------------------------------------------------------------------

def test_upscale_keeps_the_picture():
    img = cv2.GaussianBlur(detail_scene(), (0, 0), 0.8)
    big = upscale(img, 2)
    assert big.shape == (img.shape[0] * 2, img.shape[1] * 2, 3)
    back = cv2.resize(big, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    mse = float(np.mean((np.sqrt(back) - np.sqrt(img)) ** 2))
    assert 10 * np.log10(1 / mse) >= 40


@pytest.mark.parametrize("factor", [2, 4])
def test_upscale_leaves_no_rims(factor):
    yy, xx = np.mgrid[0:64, 0:64]
    edge = np.where(xx + 0.2 * yy > 38, 0.8, 0.1).astype(np.float32)
    big = upscale(np.repeat(edge[..., None], 3, 2), factor)
    assert big.max() <= 0.8 + 0.03 * 0.7 and big.min() >= 0.1 - 0.03 * 0.7


def test_sharpening_is_for_the_medium_and_leaves_flat_areas_alone():
    img = cv2.GaussianBlur(detail_scene(), (0, 0), 1.0)
    soft = np.abs(np.diff(img[..., 1], axis=1)).mean()
    gain = {m: np.abs(np.diff(output_sharpen(img, m, 0.5)[..., 1], axis=1)).mean() / soft
            for m in ("screen", "glossy", "matte")}
    assert 1.01 < gain["screen"] < gain["glossy"] < gain["matte"] < 1.8
    noise = np.random.default_rng(0).normal(0.3, 0.0015, (64, 64, 1)).astype(np.float32)
    flat = np.repeat(noise, 3, 2)
    assert output_sharpen(flat, "matte", 1.0).std() < flat.std() * 1.05
    np.testing.assert_array_equal(output_sharpen(img, "matte", 0.0), img)


@pytest.mark.parametrize("name", ["lit.jpg", "lit.tif", "lit.psd"])
def test_an_export_names_the_light_that_was_added(photo, tmp_path, name):
    """#125: some competitions restrict it, so the file itself says so, once."""
    s = EditSession.open(photo)
    plain = s.export(tmp_path / "plain.jpg")["output"]
    assert "Light reshaped" not in xmp_of(Path(plain))
    s.tweak({"light": {"glow": 0.3, "rays": [{"x": 0.5, "y": 0.1}]}})
    out = tmp_path / name
    if name.endswith(".psd"):
        s.export_layers(out)
    else:
        s.export(out)
    assert out.read_bytes().count(b"Light reshaped: glow, rays") == 1
    again = EditSession.open(out) if name != "lit.psd" else None
    if again:
        again.tweak({"light": {"glow": 0.3, "rays": [{"x": 0.5, "y": 0.1}]}})
        again.export(tmp_path / "again.jpg")
        assert xmp_of(tmp_path / "again.jpg").count("Light reshaped") == 1


def test_enlarged_export_says_so_and_leaves_the_edit_alone(photo, tmp_path):
    s = EditSession.open(photo)
    s._ensure_root()
    before = (s.dir_for(photo) / "session.json").read_text(encoding="utf-8")
    h, w = s.frame().data.shape[:2]
    r = run_tool("edit_render", {"input_path": str(photo), "upscale": 2, "sharpen": "screen",
                                 "output_path": str(tmp_path / "big.jpg")})
    assert r["upscaled"] == 2 and r["size"] == [w * 2, h * 2]
    assert Image.open(r["output"]).size == (w * 2, h * 2)
    assert "Enlarged 2x" in xmp_of(tmp_path / "big.jpg")
    assert (s.dir_for(photo) / "session.json").read_text(encoding="utf-8") == before


# ---- HDR ------------------------------------------------------------------------------------

@pytest.fixture
def bright(tmp_path):
    """A merged HDR: a sun far above white over an ordinary scene."""
    img = landscape_scene()[0].copy()
    img[10:30, 40:70] = 3.0
    return write_linear_tiff(img, tmp_path / "hdr.tif")


def test_gain_map_jpeg_is_an_ordinary_jpeg_plus_highlights(bright, tmp_path):
    a, b = tmp_path / "sdr.jpg", tmp_path / "hdr.jpg"
    run_tool("edit_render", {"input_path": str(bright), "output_path": str(a)})
    r = run_tool("edit_render", {"input_path": str(bright), "output_path": str(b), "hdr": True})
    assert r["hdr"] is True
    np.testing.assert_array_equal(np.asarray(Image.open(a).convert("RGB")),
                                  np.asarray(Image.open(b).convert("RGB")))

    data = b.read_bytes()
    length = int(re.search(rb'Item:Length="(\d+)"', data)[1])
    second = data[-length:]
    assert second[:2] == b"\xff\xd8" and b"hdrgm:GainMapMax" in second
    assert data.count(b"urn:iso:std:iso:ts:21496:-1\0") == 2

    # the multi-picture index names both pictures by size and place
    at = data.index(b"MPF\0") + 4
    _, n = struct.unpack(">II", data[at + 8 + 2 + 12 + 4:at + 8 + 2 + 12 + 12])
    assert n == 2
    entries = struct.unpack(">II", data[at + 8 + 2 + 24 + 4:at + 8 + 2 + 24 + 12])
    e = at + entries[1]
    _, size1, off1, _, _ = struct.unpack(">IIIHH", data[e:e + 16])
    _, size2, off2, _, _ = struct.unpack(">IIIHH", data[e + 16:e + 32])
    assert (size1, off1) == (len(data) - length, 0) and size2 == length
    assert data[at + off2:at + off2 + 2] == b"\xff\xd8"

    gain = cv2.imdecode(np.frombuffer(second, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert gain[8:12, 24:30].min() > 200 and gain[45:, :].max() < 10  # sun yes, ground no


def test_no_gain_map_without_brighter_highlights(photo, tmp_path):
    r = run_tool("edit_render", {"input_path": str(photo), "hdr": True,
                                 "output_path": str(tmp_path / "x.jpg")})
    assert r["hdr"] is False and "no brighter highlights" in r["notes"][0]
    assert b"MPF\0" not in (tmp_path / "x.jpg").read_bytes()
    r = run_tool("edit_render", {"input_path": str(photo), "hdr": True,
                                 "output_path": str(tmp_path / "x.tif")})
    assert r["rejected"] and ".jpg" in r["reason"]


# ---- recipes --------------------------------------------------------------------------------

def test_recipes_write_one_file_each(photo, tmp_path):
    config(photo, '[export.recipes.tiny]\nformat = "png"\nmax_side = 40\n'
                  '[export.recipes.web]\nmax_side = 60\n')
    out = tmp_path / "out"
    r = run_tool("edit_export_many", {"images": [str(photo)], "out_dir": str(out),
                                      "recipes": ["web", "print", "tiny"]})
    assert r["failed"] == []
    got = {e["recipe"]: e for e in r["exported"]}
    assert sorted(p.name for p in out.iterdir()) == ["lake_print.tif", "lake_tiny.png",
                                                     "lake_web.jpg"]
    assert max(got["web"]["size"]) == 60 and max(got["tiny"]["size"]) == 40
    assert got["print"]["color_space"] == "adobe-rgb"
    assert tifffile.imread(out / "lake_print.tif").dtype == np.uint16
    assert has_gps(out / "lake_web.jpg")
    # the folder's file only changed one field of the built-in recipe
    assert load_export_config(photo.parent).recipes["web"].sharpen == "screen"

    r = run_tool("edit_export_many", {"images": [str(photo)], "out_dir": str(out),
                                      "recipes": ["web"], "strip_gps": True})
    assert not has_gps(tmp_path / "out" / "lake_web.jpg")
    r = run_tool("edit_export_many", {"images": [str(photo)], "out_dir": str(out),
                                      "recipes": ["poster"]})
    assert r["rejected"] and "print, tiny, web, wide" in r["reason"]


# ---- credit and captions --------------------------------------------------------------------

@pytest.mark.parametrize("ext", ["jpg", "tif"])
def test_credit_and_confirmed_caption_are_written_once(photo, tmp_path, ext):
    config(photo, '[export]\nauthor = "李 & Co"\ncopyright = "(c) 2026 李"\n'
                  'contact = "https://example.org/me"\n')
    run_tool("set_caption", {"input_path": str(photo), "title": "Morning <lake>",
                             "caption": "Mist over the lake.",
                             "keywords": ["lake", " Lake", "mist", "lake"]})
    p = tmp_path / f"x.{ext}"
    for _ in range(2):  # writing again does not pile up
        run_tool("edit_render", {"input_path": str(photo), "output_path": str(p)})
    x = xmp_of(p)
    assert x.count("<rdf:li>lake</rdf:li>") == 1 and "Lake" not in x and "mist" in x
    assert "Morning &lt;lake&gt;" in x and "李 &amp; Co" in x and "example.org" in x
    import xml.dom.minidom

    xml.dom.minidom.parseString(x.encode())
    with open(p, "rb") as fh:
        tags = exifread.process_file(fh, details=False)
    assert "Image Artist" in tags and "Image Copyright" in tags
    assert str(tags["Image Make"]) == "Phone" and has_gps(p)
    if ext == "jpg":
        Image.open(p).load()
    else:
        with tifffile.TiffFile(p) as t:
            assert 700 in t.pages[0].tags and t.pages[0].asarray().shape[2] == 3


def test_a_suggestion_is_not_written_before_the_user_agrees(photo, tmp_path):
    req = run_tool("prepare_caption", {"input_path": str(photo)})
    r = run_tool("submit_caption", {"request": req["request"], "plan": {
        "title": "Quiet water", "caption": "", "keywords": ["water"]}})
    assert r["written"] is False
    p = tmp_path / "x.jpg"
    run_tool("edit_render", {"input_path": str(photo), "output_path": str(p)})
    assert "Quiet" not in p.read_bytes().decode("latin-1")

    run_tool("set_caption", {"input_path": str(photo), "use_suggestion": True,
                             "keywords": ["water", "dawn"]})
    run_tool("edit_render", {"input_path": str(photo), "output_path": str(p)})
    assert "Quiet water" in xmp_of(p) and "dawn" in xmp_of(p)
    run_tool("set_caption", {"input_path": str(photo), "clear": True})
    assert run_tool("set_caption", {"input_path": str(photo), "use_suggestion": True})["rejected"]


# ---- sensitive positions --------------------------------------------------------------------

@pytest.mark.parametrize("words, kept", [
    (["heron", "lake"], True), (["heron on its nest"], False), (["濒危物种"], False),
    (["honest work", "garden"], True)])  # whole words only
def test_positions_of_sensitive_places_stay_home(photo, tmp_path, words, kept):
    run_tool("set_caption", {"input_path": str(photo), "keywords": words})
    p = tmp_path / "x.jpg"
    r = run_tool("edit_render", {"input_path": str(photo), "output_path": str(p)})
    assert has_gps(p) is kept
    assert bool(r.get("notes")) is not kept


def test_a_suggested_nest_already_protects(photo, tmp_path):
    req = run_tool("prepare_caption", {"input_path": str(photo)})
    run_tool("submit_caption", {"request": req["request"],
                                "plan": {"keywords": ["eagle", "nest"]}})
    p = tmp_path / "x.jpg"
    r = run_tool("edit_render", {"input_path": str(photo), "output_path": str(p)})
    assert not has_gps(p) and "nest" in r["notes"][0]
    # the user's explicit choice wins
    run_tool("edit_render", {"input_path": str(photo), "output_path": str(p),
                             "strip_gps": False})
    assert has_gps(p)


def test_private_areas(photo, tmp_path):
    area = ('[[export.private_areas]]\nname = "cabin"\nlat = {}\nlon = -122.3\n'
            "radius_km = 5.0\n")
    p = tmp_path / "x.jpg"
    config(photo, area.format(47.61))
    r = run_tool("edit_render", {"input_path": str(photo), "output_path": str(p)})
    assert not has_gps(p) and "cabin" in r["notes"][0]
    config(photo, area.format(48.5))
    run_tool("edit_render", {"input_path": str(photo), "output_path": str(p)})
    assert has_gps(p)


# ---- soft proof -----------------------------------------------------------------------------

def test_soft_proof_marks_what_the_printer_cannot_do(tmp_path):
    from lumora.core.metadata import space_icc

    img = np.full((40, 80, 3), 0.3, np.float32)
    img[:, 40:] = (0.05, 0.6, 0.05)  # a green no sRGB-like printer has
    src = write_linear_tiff(img, tmp_path / "in.tif")
    icc = tmp_path / "printer.icc"
    icc.write_bytes(space_icc("srgb"))
    r = run_tool("soft_proof", {"input_path": str(src), "printer_icc": str(icc),
                                "output_path": str(tmp_path / "proof.jpg")})
    assert r["out_of_gamut_pct"] == pytest.approx(50, abs=3)
    px = cv2.imread(r["output"])[..., ::-1]
    assert px[20, 60].tolist() == pytest.approx([255, 0, 255], abs=12)
    assert np.ptp(px[20, 20].astype(int)) < 10
    icc.write_bytes(b"not a profile")
    r = run_tool("soft_proof", {"input_path": str(src), "printer_icc": str(icc),
                                "output_path": str(tmp_path / "proof.jpg")})
    assert r["rejected"]


def test_cli_exports_recipes_and_captions(photo, tmp_path):
    from typer.testing import CliRunner

    from lumora.cli import app

    run = CliRunner().invoke
    r = run(app, ["ai", "caption", str(photo), "--title", "Lake", "--keyword", "nest"])
    assert r.exit_code == 0 and json.loads(r.stdout)["caption"]["title"] == "Lake"
    r = run(app, ["ai", "export", str(photo), "--out-dir", str(tmp_path / "o"),
                  "--recipe", "web", "--recipe", "wide"])
    assert r.exit_code == 0, r.output
    assert len(list((tmp_path / "o").iterdir())) == 2
    assert "position left out" in r.output
    r = run(app, ["ai", "render", str(photo), str(tmp_path / "p.jpg"), "--upscale", "2",
                  "--sharpen", "matte", "--color-space", "display-p3", "--keep-gps"])
    assert r.exit_code == 0, r.output
    assert has_gps(tmp_path / "p.jpg")


def test_options_are_checked():
    with pytest.raises(ValueError):
        ExportOptions(color_space="prophoto")
    with pytest.raises(ValueError):
        upscale(np.zeros((6000, 9000, 1), np.float32), 4)
