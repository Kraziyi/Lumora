"""The starting point of an edit: the camera's own look, and light that stays light
(real-photo landscape test, 2026-12-21)."""

import io

import cv2
import numpy as np
import pytest

from lumora.ai.session import EditSession, SessionState
from lumora.ai.session.session import _upgrade
from lumora.core.color import luminance, rgb_to_lab, srgb_to_work, work_to_srgb
from lumora.core.image import linear_to_srgb, srgb_to_linear
from lumora.core.params import (
    BaseParams,
    ColorParams,
    EditParams,
    ToneParams,
    WhiteBalanceParams,
)
from lumora.single.base import colour_terms
from lumora.single.camera_look import fit_camera_look, start_look
from lumora.single.grading import (
    FACE_EV_MAX,
    FACE_LARGE,
    FACE_SMALL,
    auto_tone,
    face_exposure,
    face_say,
)
from lumora.single.render import render
from tests.synthetic import portrait_scene

RAW = {"raw": True}


def _landscape(ev: float = 0.0) -> np.ndarray:
    """Linear sky gradient, hills and coloured patches, like a RAW before any look."""
    h, w = 200, 300
    rng = np.random.default_rng(0)
    img = np.empty((h, w, 3), np.float32)
    t = np.linspace(0, 1, 100)[:, None, None]
    img[:100] = (1 - t) * np.array([0.12, 0.2, 0.4]) + t * np.array([0.5, 0.52, 0.55])
    coarse = rng.uniform(0.02, 0.2, (10, 15, 3)).astype(np.float32)
    img[100:] = cv2.resize(coarse, (w, 100), interpolation=cv2.INTER_LINEAR)
    return img * 2.0 ** ev


def _camera(img: np.ndarray) -> np.ndarray:
    """A camera JPEG of `img`: brighter, an S-curve and stronger colour."""
    y = luminance(img)[..., None]
    enc = linear_to_srgb(np.clip(work_to_srgb(np.maximum(y + 1.3 * (img - y), 0) * 1.6), 0, 1))
    return (enc + 0.12 * np.sin(2 * np.pi * (enc - 0.5)) * enc).clip(0, 1).astype(np.float32)


# ---- the camera's look ----------------------------------------------------------------

def test_a_raw_starts_as_the_camera_showed_it():
    img = _landscape()
    cam = _camera(img)
    base, info = fit_camera_look(img, cam)
    assert base is not None and base.profile == "camera", info
    want = srgb_to_work(srgb_to_linear(cam))
    got = render(img, EditParams(base=base), meta=RAW)
    neutral = render(img, EditParams(), meta=RAW)

    def lab(x):
        return rgb_to_lab(np.clip(x, 0, 1))

    err = np.abs(lab(got) - lab(want)).mean()
    assert err < 3 and err < 0.4 * np.abs(lab(neutral) - lab(want)).mean()


def test_a_dark_scene_stays_dark():
    img = _landscape(-4)
    base, _ = fit_camera_look(img, _camera(img))
    assert base is not None
    got = render(img, EditParams(base=base), meta=RAW)
    assert float(np.median(linear_to_srgb(luminance(got).clip(0, 1)))) < 0.25


def test_another_picture_is_not_a_look():
    img = _landscape()
    base, info = start_look(img, _camera(img)[::-1, ::-1])
    assert info["decided_by"] == "general" and base.curve == [] and "note" in info
    assert start_look(img, None)[1]["decided_by"] == "general"


def test_greys_stay_grey_and_steps_stay_in_order():
    img = _landscape()
    base, _ = fit_camera_look(img, _camera(img))
    ramp = np.repeat(np.linspace(0, 2, 200, dtype=np.float32)[None, :, None], 3, axis=2)
    out = render(ramp, EditParams(base=base), meta=RAW)[0]
    assert np.ptp(out, axis=1).max() < 2e-3
    assert np.diff(out[:, 1]).min() > -1e-5


def test_looks_fade_between_keyframes():
    a = EditParams(base=BaseParams(profile="camera", curve=[(0, 0), (0.5, 0.4), (1, 1)]))
    b = EditParams(base=BaseParams(profile="camera", curve=[(0, 0), (0.3, 0.4), (1, 1)],
                                   color=[(1.2, -0.1, -0.1), (0, 1, 0), (0, 0, 1)]))
    img = _landscape()
    steps = [render(img, a.lerp(b, t), meta=RAW).mean() for t in np.linspace(0, 1, 11)]
    jumps = np.abs(np.diff(steps))
    assert jumps.max() < 2.5 * jumps.mean()
    assert a.lerp(b, 0).base.curve == a.base.curve and a.lerp(b, 1).base.curve == b.base.curve


# ---- the session --------------------------------------------------------------------------

def _raw_session(tmp_path, monkeypatch, img, camera):
    from lumora.core.image import Frame

    p = tmp_path / "a.dng"
    p.write_bytes(b"not decoded in this test")
    s = EditSession.open(p)
    monkeypatch.setattr(EditSession, "frame", lambda self: Frame(img, exif=dict(RAW)))
    monkeypatch.setattr(EditSession, "camera_view", lambda self, side=512: camera)
    monkeypatch.setattr(EditSession, "faces", lambda self: [])
    return s


def test_session_starts_a_raw_from_the_camera_look(tmp_path, monkeypatch):
    img = _landscape(-3)
    s = _raw_session(tmp_path, monkeypatch, img, _camera(img))
    s._ensure_root()
    p = s.root.params
    assert p.base.profile == "camera" and p.base.curve and p.tone == ToneParams()
    assert s.root.extra["base_look"]["decided_by"] == "camera"


def test_session_without_a_camera_jpeg_exposes_half_way(tmp_path, monkeypatch):
    s = _raw_session(tmp_path, monkeypatch, _landscape(-3), None)
    s._ensure_root()
    t = s.root.params.tone
    assert 0.3 < t.exposure_ev <= 1.0 and t.highlights == 0 and t.shadows == 0
    assert "general" in s.root.label


def test_a_face_moves_the_exposure_only_when_it_is_off():
    skin = np.zeros((60, 60), np.float32)
    skin[20:40, 20:40] = 1
    want = 0.18 * 2 ** 0.7
    for level, low, high in ((want, 0, 0), (want / 1.3, 0, 0), (want / 2, 0.5, 1.0),
                             (want / 16, FACE_EV_MAX, FACE_EV_MAX), (want * 2, -1.0, -0.5)):
        ev = face_exposure(np.full((60, 60, 3), level, np.float32), skin)
        assert low <= ev <= high, level


def _dusk_with_a_person(size: int):
    """A dusk, brighter above, and someone in the shade, `size` of 400 pixels tall."""
    import cv2

    from lumora.masks.portrait import Face

    img = np.repeat(np.linspace(0.15, 0.04, 400, dtype=np.float32)[:, None, None], 600, 1)
    img = np.repeat(img, 3, axis=2)
    if not size:
        return img, []
    person, truth = portrait_scene(400, 400)
    small = cv2.resize(person * 0.04, (size, size), interpolation=cv2.INTER_AREA)
    img[400 - size:, 100:100 + size] = small
    marks = {k: ((100 + x * size) / 600, (400 - size + y * size) / 400)
             for k, (x, y) in truth["landmarks"].items()}
    return img, [Face.from_landmarks(marks)]


@pytest.mark.parametrize("name", ["a.dng", "a.tif", "a.jpg"])
def test_people_in_a_scene_do_not_set_its_exposure(tmp_path, monkeypatch, name):
    """A few people by a lake at dusk: their dark faces raised the start by 1 EV and washed
    out the sky and the mountains (real photo, 2026-12-29). A portrait still counts."""
    from lumora.core.image import Frame

    exif = dict(RAW) if name == "a.dng" else {}

    def start(size: int) -> float:
        img, faces = _dusk_with_a_person(size)
        p = tmp_path / str(size) / name
        p.parent.mkdir()
        p.write_bytes(b"not decoded in this test")
        monkeypatch.setattr(EditSession, "frame", lambda self: Frame(img, exif=exif))
        monkeypatch.setattr(EditSession, "camera_view", lambda self, side=512: _camera(img))
        monkeypatch.setattr(EditSession, "faces", lambda self: faces)
        s = EditSession.open(p)
        s._ensure_root()
        return s.root.params.tone.exposure_ev

    scene = start(0)
    assert abs(start(50) - scene) < 0.1
    assert start(400) > scene + 0.3


@pytest.mark.parametrize("name,camera,darker", [
    ("a.jpg", True, False), ("a.dng", True, False), ("a.dng", False, True)])
def test_pale_skin_does_not_darken_a_finished_picture(tmp_path, monkeypatch, name, camera,
                                                      darker):
    """A film scan and a beauty-app export with light skin started 1 and 0.5 EV darker (real
    photos, 2026-12-29). Their light was someone's choice; a RAW without a picture has none."""
    from lumora.core.image import Frame
    from lumora.masks.portrait import Face

    img, truth = portrait_scene(400, 400)
    skin = truth["skin"] | truth["face"]
    img = np.where(skin[..., None], np.clip(img * 2.2, 0, 0.95), img).astype(np.float32)
    p = tmp_path / name
    p.write_bytes(b"not decoded in this test")
    raw = name == "a.dng"
    monkeypatch.setattr(EditSession, "frame", lambda self: Frame(img, exif=dict(RAW) if raw
                                                                 else {}))
    shown = np.clip(work_to_srgb(img), 0, 1) if camera else None
    monkeypatch.setattr(EditSession, "camera_view", lambda self, side=512: shown)
    monkeypatch.setattr(EditSession, "faces",
                        lambda self: [Face.from_landmarks(truth["landmarks"])])
    s = EditSession.open(p)
    s._ensure_root()
    if raw:
        assert s.root.extra["base_look"]["decided_by"] == ("camera" if camera else "general")
    ev = s.root.params.tone.exposure_ev
    assert ev < -0.3 if darker else ev == 0


def test_a_face_in_deep_shade_does_not_outweigh_its_size():
    """The say of a small face counts after the limit: a face 4 stops too dark still moved
    the picture by the full 1 EV when only a third of it was to count (same photo)."""
    from types import SimpleNamespace

    skin = np.zeros((60, 60), np.float32)
    skin[20:40, 20:40] = 1
    dark = np.full((60, 60, 3), 0.18 * 2 ** 0.7 / 32, np.float32)
    third = FACE_SMALL + (FACE_LARGE - FACE_SMALL) / 3
    # an upright picture: heights are fractions of the long side there
    say = face_say([SimpleNamespace(box=(0.4, 0.5, 0.05, third / 1.5))], (600, 400))
    assert say == pytest.approx(1 / 3, abs=0.01)
    assert face_exposure(dark, skin) == FACE_EV_MAX
    assert face_exposure(dark, skin, say) == pytest.approx(FACE_EV_MAX / 3, abs=0.01)
    whole, some, none = (auto_tone(dark, skin=skin, say=x).tone.exposure_ev for x in (1, say, 0))
    assert none == auto_tone(dark).tone.exposure_ev
    assert some == pytest.approx(none + (whole - none) / 3, abs=0.01)


def test_old_sessions_keep_their_white_balance():
    old = SessionState.model_validate({
        "version": "lumora.session/1", "image": "a.jpg", "nodes": {"n0": {
            "id": "n0", "kind": "root", "by": "rule", "at": "2026-12-01T00:00:00",
            "params": {"white_balance": {"temperature_k": 5000, "tint": 12}}}}})
    new = _upgrade(old)
    assert new.nodes["n0"].params.white_balance.tint == -12
    assert _upgrade(new).nodes["n0"].params.white_balance.tint == -12  # only once


# ---- white stays white ------------------------------------------------------------------

@pytest.mark.parametrize("tone", [
    ToneParams(exposure_ev=-1.5), ToneParams(highlights=-1), ToneParams(contrast=-0.6),
    ToneParams(exposure_ev=-1, highlights=-0.8)])
def test_darkening_never_turns_the_sun_grey(tone):
    ramp = np.repeat(np.linspace(0, 1, 256, dtype=np.float32)[None, :, None], 3, axis=2)
    out = render(ramp, EditParams(tone=tone))[0, :, 1]
    plain = render(ramp, EditParams())[0, :, 1]
    assert out[-1] > 0.97  # burnt-out white
    assert out[128:200].mean() < plain[128:200].mean() - 0.02  # the rest did get darker
    assert np.diff(out).min() > -1e-4  # nothing turned round


# ---- white balance ------------------------------------------------------------------------

def test_plus_tint_is_magenta_like_the_relative_shift():
    grey = np.full((8, 8, 3), 0.3, np.float32)
    meta = {"as_shot_temperature_k": 5500.0, "as_shot_tint": 0.0}
    for p in (EditParams(white_balance=WhiteBalanceParams(temperature_k=5500, tint=30)),
              EditParams(color=ColorParams(tint_shift=0.5))):
        out = render(grey, p, meta=meta)[0, 0]
        assert out[1] < min(out[0], out[2])


# ---- the camera's JPEG is upright ---------------------------------------------------------

@pytest.mark.parametrize("flip,tag", [(6, 1), (5, 1), (3, 1), (6, 6), (0, 1)])
def test_embedded_preview_is_upright(monkeypatch, tmp_path, flip, tag):
    from types import SimpleNamespace

    from PIL import Image

    rawpy = pytest.importorskip("rawpy")
    from lumora.core.raw import embedded_preview

    upright = np.zeros((90, 60, 3) if flip in (5, 6) else (60, 90, 3), np.uint8)
    upright[:20, :20] = 255  # a white top left corner
    turns = {6: 1, 5: -1, 3: 2, 0: 0}[flip]  # as the sensor recorded it
    buf, exif = io.BytesIO(), Image.Exif()
    exif[0x0112] = tag
    Image.fromarray(np.rot90(upright, turns).copy()).save(buf, "JPEG", quality=95, exif=exif)

    class Fake:
        sizes = SimpleNamespace(flip=flip)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def extract_thumb(self):
            return SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=buf.getvalue())

    monkeypatch.setattr(rawpy, "imread", lambda *_a, **_k: Fake())
    got = embedded_preview(tmp_path / "a.dng")
    assert got.shape == upright.shape
    assert got[:18, :18].mean() > 0.9 and got[-18:, -18:].mean() < 0.1


def test_a_dark_face_does_not_burn_out_the_picture():
    skin = np.zeros((60, 60), np.float32)
    skin[20:40, 20:40] = 1
    img = np.full((60, 60, 3), 0.7, np.float32)  # a bright, not yet white sky
    img[20:40, 20:40] = 0.05
    ev = face_exposure(img, skin)
    assert 0 < ev < 0.55 and (img * 2 ** ev).max() <= 1.0
    img[:20] = 1.0  # already white: does not hold the rest back
    assert face_exposure(img, skin) == pytest.approx(ev, abs=0.02)


def test_the_glow_of_a_low_sun_turns_yellow_like_in_the_camera():
    """A hue-preserving curve keeps it orange up to a hard white disc (real sunset, 2026-12-22)."""
    yy, xx = np.mgrid[0:200, 0:300].astype(np.float32)
    r = np.hypot(xx - 180, yy - 80)
    glow = 0.1 + 2.2 * np.exp(-r / 14) + 0.55 * np.exp(-r / 70)
    img = glow[..., None] * np.array([1, 0.52, 0.16], np.float32) * (0.3 + 0.7 * np.exp(
        -((yy - 80) / 45) ** 2))[..., None]
    img = np.clip(srgb_to_work(img.astype(np.float32)), 0, 1)
    x = np.clip(work_to_srgb(img) * 1.5, 0, None)
    cam = linear_to_srgb(1 - np.exp(-1.25 * x)).astype(np.float32)  # each channel by itself
    base, _ = fit_camera_look(img, cam)
    assert base.per_channel > 0
    got = linear_to_srgb(np.clip(work_to_srgb(render(img, EditParams(base=base), meta=RAW)), 0, 1))
    for d in (15, 25, 40):  # green says yellow or orange
        assert abs(got[80, 180 + d, 1] - cam[80, 180 + d, 1]) < 0.04, d


def _low_sun(colour, scale=1.0):
    yy, xx = np.mgrid[0:200, 0:300].astype(np.float32)
    r = np.hypot(xx - 180, yy - 80)
    glow = 0.06 + 1.2 * np.exp(-r / 14) + 0.5 * np.exp(-((yy - 80) / 9) ** 2)
    img = glow[..., None] * np.array(colour, np.float32) + np.array([0.02, 0.035, 0.07])
    img[yy > 100] = np.array([0.012, 0.016, 0.03])
    return np.clip(srgb_to_work((img * scale).astype(np.float32)), 0, 1)


def _sunset_camera(img, pink):
    x = np.clip(work_to_srgb(img), 0, None)
    if pink:
        red = np.clip((x[..., :1] - x[..., 2:]) / np.maximum(x[..., :1], 1e-3), 0, 1)
        x = x * np.concatenate([1 + 0 * red, 1 - 0.3 * red, 1 + 1.4 * red], axis=-1)
    return linear_to_srgb(1 - np.exp(-1.6 * x)).astype(np.float32)


@pytest.mark.parametrize("pink", [False, True])
def test_a_narrow_glow_keeps_the_colour_the_camera_gave_it(pink):
    """The same orange light: one camera picture shows it yellow, another one pink under blue
    clouds (real sunsets, 2026-12-22: the fix for the first washed out the second)."""
    img = _low_sun([1, 0.42, 0.2], 0.8)
    cam = _sunset_camera(img, pink)
    base, info = fit_camera_look(img, cam)
    assert base is not None, info
    got = linear_to_srgb(np.clip(work_to_srgb(render(img, EditParams(base=base), meta=RAW)), 0, 1))
    for y, x0 in ((80, 40), (80, 280), (30, 100)):  # the band twice, the blue clouds
        assert np.abs(got[y, x0] - cam[y, x0]).max() < 0.05, (y, x0, got[y, x0], cam[y, x0])


def _alpenglow():
    """A few lit slopes of pink snow under a large pale sky: (RAW, camera JPEG, lit snow)."""
    yy, xx = np.mgrid[0:300, 0:450].astype(np.float32)
    rng = np.random.default_rng(0)
    t = np.clip(yy / 200, 0, 1)[..., None]
    sky = (1 - t) * np.float32([0.16, 0.24, 0.42]) + t * np.float32([0.36, 0.33, 0.42])
    grain = cv2.GaussianBlur(rng.normal(0, 1, yy.shape).astype(np.float32), (0, 0), 2)
    lit = np.clip(0.5 + 1.5 * grain, 0, 1)[..., None]
    snow = lit * np.float32([0.62, 0.36, 0.36]) + (1 - lit) * np.float32([0.13, 0.16, 0.27])
    peak = (yy > 130 + np.abs(xx - 240) * 0.55) & (yy < 210)
    img = np.where(peak[..., None], snow, sky)
    img = np.where((yy >= 210)[..., None], np.float32([0.02, 0.025, 0.03]), img)
    y = (img @ np.float32([0.2126, 0.7152, 0.0722]))[..., None]
    x = np.maximum(y + 1.35 * (img - y), 0)  # the camera: more colour, reds towards pink
    red = np.clip((x[..., :1] - x[..., 1:2]) / np.maximum(x[..., :1], 1e-3), 0, 1)
    x = x * np.concatenate([1 + 0 * red, 1 - 0.25 * red, 1 + 0.1 * red], axis=-1)
    cam = linear_to_srgb(1 - np.exp(-1.7 * x)).astype(np.float32)
    return (np.clip(srgb_to_work((img * 0.6).astype(np.float32)), 0, 1), cam,
            peak & (lit[..., 0] > 0.55))


def test_pink_snow_in_a_pale_evening_stays_as_pink_as_in_the_camera():
    img, cam, lit = _alpenglow()
    base, info = fit_camera_look(img, cam)
    assert base is not None, info
    got = rgb_to_lab(render(img, EditParams(base=base), meta=RAW))[lit].mean(axis=0)
    want = rgb_to_lab(srgb_to_work(srgb_to_linear(cam).astype(np.float32)))[lit].mean(axis=0)
    assert want[1] > 17 and abs(got[1] - want[1]) < 2, (got, want)  # was 4 short


@pytest.mark.parametrize("scene", ["alpenglow", "landscape", "pink sunset"])
def test_colours_the_photo_does_not_contain_stay_within_reach(scene):
    """A flower too small to be seen by the fit must not change its colour."""
    img, cam, _ = _alpenglow()
    if scene == "landscape":
        img, cam = _landscape(), _camera(_landscape())
    elif scene == "pink sunset":
        img = _low_sun([1, 0.42, 0.2], 0.8)
        cam = _sunset_camera(img, pink=True)
    base, _ = fit_camera_look(img, cam)
    v = np.linspace(0.05, 0.95, 8, dtype=np.float32)
    e = np.stack(np.meshgrid(v, v, v, indexing="ij"), -1).reshape(-1, 3)
    assert base.shift
    d = colour_terms(e) @ np.asarray(base.shift, np.float32)
    assert np.sqrt((d ** 2).mean()) < 0.32


def test_the_colour_change_leaves_greys_alone():
    base, _ = fit_camera_look(_low_sun([1, 0.42, 0.2]), _camera(_low_sun([1, 0.42, 0.2])))
    base = base.model_copy(update={"shift": [(0.5, -0.4, 0.3)] * 9})
    ramp = np.repeat(np.linspace(0, 1, 100, dtype=np.float32)[None, :, None], 3, axis=2)
    assert np.ptp(render(ramp, EditParams(base=base), meta=RAW)[0], axis=1).max() < 2e-3


@pytest.mark.parametrize("tone", [ToneParams(highlights=-0.6), ToneParams(exposure_ev=-0.7)])
def test_a_darkened_yellow_glow_turns_gold_not_green(tone):
    from lumora.single.tone import apply_tone

    glow = srgb_to_work(srgb_to_linear(np.array([[[1.0, 0.98, 0.5]]], np.float32)))
    out = apply_tone(glow, tone)
    shown = work_to_srgb(out)[0, 0]
    first = work_to_srgb(glow)[0, 0]
    assert shown[1] / shown[0] < first[1] / first[0] - 0.05
    assert luminance(out)[0, 0] < 0.95 * luminance(glow)[0, 0]
    leaf = srgb_to_work(srgb_to_linear(np.array([[[0.6, 0.9, 0.3]]], np.float32)))
    a, b = apply_tone(leaf, tone)[0, 0], leaf[0, 0]
    assert np.allclose(a / a.sum(), b / b.sum(), atol=1e-4)  # other colours keep their hue


# fitted to a real sunset behind clouds (2026-12-22); it made the burnt-out gap mint green
HARSH = BaseParams(profile="camera", per_channel=0.35,
                   color=[(1.3507, -0.6, 0.2493), (0.0, 1.0, 0.0), (0.0889, -0.6, 1.5111)],
                   shift=[(-0.3, 0.2, -0.3)] * 9)


def test_burnt_out_light_never_turns_green():
    near = np.array([[[0.97, 1, 0.8], [0.93, 1, 0.85], [0.9, 1, 0.9], [1, 0.98, 0.9]]],
                    np.float32)
    out = render(near, EditParams(base=HARSH), meta=RAW)[0]
    assert (out[:, 1] - np.maximum(out[:, 0], out[:, 2])).max() < 0.02


@pytest.mark.parametrize("light", [(1, 0.8, 0.5), (1, 0.6, 0.35)])
def test_a_warm_glow_runs_into_white_without_green(light):
    """The sensor clips in its own colours, so the edge of white is not the light's colour."""
    cam_to_work = np.array([[1.6, -0.5, -0.1], [-0.2, 1.5, -0.3], [0, -0.4, 1.4]], np.float32)
    yy, xx = np.mgrid[0:200, 0:300].astype(np.float32)
    gap = np.exp(-((yy - 90 - 8 * np.sin(xx / 25)) / 12) ** 2) * (0.6 + 0.4 * np.sin(xx / 40))
    scene = (0.05 + 2.5 * gap)[..., None] * np.array(light, np.float32)
    scene = scene + np.array([0.03, 0.04, 0.06]) * (1 + 0.3 * np.sin(xx / 17 + yy / 9))[..., None]
    work = srgb_to_work(scene.astype(np.float32))
    img = np.clip(work @ np.linalg.inv(cam_to_work).T, 0, 1) @ cam_to_work.T
    shown = np.clip(work_to_srgb(work), 0, None) * 1.4
    camera = linear_to_srgb(1 - np.exp(-1.5 * shown)).astype(np.float32)
    base, info = fit_camera_look(np.maximum(img, 0).astype(np.float32), camera)
    assert base is not None, info
    out = linear_to_srgb(np.clip(work_to_srgb(render(img.astype(np.float32),
                                                     EditParams(base=base), meta=RAW)), 0, 1))
    assert (out[..., 1] - out[..., 0]).max() < 0.012


def test_a_glow_lifted_to_nearly_white_has_no_mint():
    """The curve lifts a middle tone to pale: still not green."""
    lifted = HARSH.model_copy(update={"shift": [], "curve": [(0, 0), (0.5, 0.8), (0.7, 0.95),
                                                              (1, 1)]})
    glow = np.array([[[0.9, 0.9, 0.45], [0.95, 0.95, 0.5], [0.85, 0.8, 0.45]]], np.float32)
    out = render(glow, EditParams(base=lifted), meta=RAW)[0]
    assert (out[:, 1] - np.maximum(out[:, 0], out[:, 2])).max() < 0.02
    green = np.array([[[0.1, 0.6, 0.1]]], np.float32)  # an aurora stays one
    shown = render(green, EditParams(base=lifted), meta=RAW)[0, 0]
    assert shown[1] > 2 * max(shown[0], shown[2])
