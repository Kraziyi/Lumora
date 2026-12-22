"""Lens profiles from the lensfun database and what they do to a picture (#131)."""

import cv2
import numpy as np
import pytest

from lumora.core.params import EditParams, LensParams, LensProfile
from lumora.single import lens_profile
from lumora.single.render import render

W, H = 900, 600
EXIF = {"make": "Testmaker", "camera": "TM-1", "lens": "TM 24-70mm F2.8", "focal_length": 24.0,
        "f_number": 2.8}
A, B, C = 0.02, -0.07, 0.03  # ptlens terms of the lens below
DB = f"""<lensdatabase version="1">
<mount><name>TM</name><compat>TM</compat></mount>
<camera><maker>Testmaker</maker><model>TM-1</model><mount>TM</mount><cropfactor>1</cropfactor>
</camera>
<lens><maker>Testmaker</maker><model>TM 24-70mm f/2.8</model><mount>TM</mount>
<cropfactor>1</cropfactor><calibration>
<distortion model="ptlens" focal="24" a="{A}" b="{B}" c="{C}"/>
<distortion model="ptlens" focal="70" a="{A}" b="{B}" c="{C}"/>
<tca model="linear" focal="24" kr="1.001" kb="0.999"/>
<tca model="linear" focal="70" kr="1.001" kb="0.999"/>
<vignetting model="pa" focal="24" aperture="2.8" distance="100" k1="-0.5" k2="0" k3="0"/>
<vignetting model="pa" focal="70" aperture="2.8" distance="100" k1="-0.5" k2="0" k3="0"/>
</calibration></lens></lensdatabase>"""


def through_lens(draw, factor):
    """The picture a lens takes: `factor(r)` = distorted radius / true radius at the
    true radius r (half-diagonal = 1). `draw(x, y)` gives the scene."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dx, dy = xx - (W - 1) / 2, yy - (H - 1) / 2
    half = np.hypot(W / 2, H / 2)
    rd = np.hypot(dx, dy) / half
    ru = rd.copy()
    for _ in range(60):
        ru = rd / factor(ru)
    s = ru / np.maximum(rd, 1e-9)
    s[rd < 1e-9] = 1 / factor(np.zeros(1))[0]
    return draw(dx * s, dy * s)


def bars(dx, dy):
    """White vertical lines every 100 px on black, soft edges."""
    off = np.abs((dx + 50) % 100 - 50)
    return np.repeat(np.clip(3 - off, 0, 1).astype(np.float32)[..., None], 3, 2)


def bend(img):
    """Largest distance (px) of a line's points from a straight fit."""
    g = img[..., 1]
    worst = 0.0
    centre = int(np.argmax(g[H // 2, :200]))
    xs, x = [], float(centre)
    for step in (range(H // 2, H - 4), range(H // 2, 4, -1)):
        x = float(centre)
        for y in step:
            lo = max(0, int(x) - 8)
            seg = g[y, lo:lo + 17]
            if seg.sum() < 0.5:
                break
            x = lo + float((seg * np.arange(len(seg))).sum() / seg.sum())
            xs.append((y, x))
    pts = np.array(xs)
    assert len(pts) > 0.8 * H
    fit = np.polyval(np.polyfit(pts[:, 0], pts[:, 1], 1), pts[:, 0])
    return max(worst, float(np.abs(fit - pts[:, 1]).max()))


PROFILE = LensProfile(name="test", **{c: (1.0, 0.0, -0.06) for c in ("red", "green", "blue")})


def test_a_profile_straightens_lines_without_the_database():
    img = through_lens(bars, lambda r: 1 - 0.06 * r * r)
    assert bend(img) > 3
    out = render(img, EditParams(lens=LensParams(profile=PROFILE)))
    assert bend(out) < 0.5
    np.testing.assert_allclose(render(img, EditParams(lens=LensParams(profile=PROFILE)),
                                      tile=200), out, atol=2e-3)


def test_profile_fills_the_frame():
    flat = np.full((H, W, 3), 0.5, np.float32)
    flat[0] = flat[-1] = flat[:, 0] = flat[:, -1] = 0
    for k in (-0.08, 0.08):
        p = LensProfile(name="t", green=(1.0, 0.0, k), red=(1.0, 0.0, k), blue=(1.0, 0.0, k))
        out = render(flat, EditParams(lens=LensParams(profile=p)))
        dark = (out[..., 1] < 0.4).sum(1)
        assert dark[:3].max() <= W and out[4:-4, 4:-4].min() > 0.49  # nothing mirrored in


def test_masks_follow_the_profile():
    from lumora.single.lens import warp_mask_for_lens

    img = through_lens(bars, lambda r: 1 - 0.06 * r * r)
    lens = LensParams(profile=PROFILE)
    np.testing.assert_allclose(warp_mask_for_lens(img[..., 1], lens),
                               render(img, EditParams(lens=lens))[..., 1], atol=2e-3)


# ---- the database ------------------------------------------------------------------------

@pytest.fixture
def db():
    lensfunpy = pytest.importorskip("lensfunpy")
    return lensfunpy.Database(xml=DB, load_common=False, load_bundled=False)


def test_known_lens_is_corrected(db):
    p, note = lens_profile.lookup(EXIF, W, H, db=db)
    assert p is not None and "24 mm" in p.name
    assert "distortion" in note and "vignetting" in note and "lateral" in note
    scale = np.hypot(W, H) / min(W, H)  # lensfun counts radii from half the short side

    def ptlens(r):
        r = r * scale
        return A * r**3 + B * r**2 + C * r + 1 - A - B - C

    img = through_lens(bars, ptlens)
    assert bend(img) > 3
    geo = p.model_copy(update={"vignetting_ev": (0.0,), "red": p.green, "blue": p.green})
    assert bend(render(img, EditParams(lens=LensParams(profile=geo)))) < 0.5

    yy, xx = np.mgrid[0:H, 0:W]
    r2 = ((xx - (W - 1) / 2) ** 2 + (yy - (H - 1) / 2) ** 2) / np.hypot(W / 2, H / 2) ** 2
    dim = np.repeat((0.5 * (1 - 0.5 * r2)).astype(np.float32)[..., None], 3, 2)
    out = render(dim, EditParams(lens=LensParams(profile=p)))
    assert np.abs(out / 0.5 - 1).max() < 0.02


@pytest.mark.parametrize("change,says", [
    ({"lens": "TM 85mm F1.8"}, "not in the lens database"),
    ({"camera": "TM-9000"}, "TM-9000"),
    ({"lens": ""}, "which lens"),
    ({"focal_length": None}, "focal length"),
    ({"focal_length": 200.0}, "200 mm"),
])
def test_no_match_says_why(db, change, says):
    p, note = lens_profile.lookup({**EXIF, **change}, W, H, db=db)
    assert p is None and note.startswith("no lens correction") and says in note


def test_a_lens_named_by_the_photographer(db):
    p, _ = lens_profile.lookup({**EXIF, "lens": ""}, W, H, lens="TM 24-70mm f/2.8", db=db)
    assert p is not None


def test_without_the_extra(monkeypatch):
    def missing():
        raise ImportError("lensfunpy")

    monkeypatch.setattr(lens_profile, "_database", missing)
    p, note = lens_profile.lookup(EXIF, W, H)
    assert p is None and "lumora[lens]" in note


# ---- sessions and tools ------------------------------------------------------------------

@pytest.fixture
def photo(tmp_path, monkeypatch):
    from lumora.core.io import write_output

    path = tmp_path / "wall.jpg"
    write_output(through_lens(bars, lambda r: 1 - 0.06 * r * r), path)
    monkeypatch.setattr(lens_profile, "lookup",
                        lambda exif, w, h, lens=None, db=None: (PROFILE, "test: corrected"))
    return path


def test_raw_files_start_with_their_profile_and_jpegs_do_not(photo, monkeypatch):
    from lumora.ai.session import EditSession

    s = EditSession.open(photo)
    assert s._ensure_root().params.lens == LensParams()  # cameras correct their own JPEGs
    other = photo.with_name("raw.jpg")
    other.write_bytes(photo.read_bytes())
    frame = EditSession.open(photo).frame()
    monkeypatch.setattr("lumora.core.raw.is_raw", lambda p: True)
    s = EditSession.open(other)
    monkeypatch.setattr(s, "frame", lambda: frame)
    root = s._ensure_root()
    assert root.params.lens.profile == PROFILE
    assert root.extra["lens_profile"] == {"decided_by": "profile", "note": "test: corrected"}


def test_lens_profile_tool(photo):
    from lumora.agent.tools import run_tool
    from lumora.ai.session import EditSession

    res = run_tool("lens_profile", {"input_path": str(photo)})
    assert res["profile"] == "test" and res["note"] == "test: corrected"
    s = EditSession.open(photo)
    assert s.current().lens.profile == PROFILE and s.node().by == "profile"
    look = cv2.imread(str(s.preview(max_side=900)))
    assert bend(look.astype(np.float32) / 255) < 1
    off = run_tool("lens_profile", {"input_path": str(photo), "remove": True})
    assert off["profile"] is None and EditSession.open(photo).current().lens.profile is None


def test_ai_cannot_touch_the_lens(photo):
    from lumora.agent.tools import run_tool
    from lumora.ai.session import EditSession

    run_tool("lens_profile", {"input_path": str(photo)})
    s = EditSession.open(photo)
    from lumora.ai.plan import EditPlan, apply_plan

    plan = EditPlan.model_validate({"global_adjustments": {"lens": {"profile": None}}})
    out = apply_plan(s.current(), plan)
    assert (out[0] if isinstance(out, tuple) else out).lens.profile == PROFILE
