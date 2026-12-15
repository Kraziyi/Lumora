"""Plate solving and the shower radiant (issue #79): WCS maths, the shower catalogue, radiant
offsets, the line-intersection fallback, the solver engine and detect_meteors."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from lumora.core.wcs import Wcs, angular_distance, parse_header
from lumora.multi.radiant import (
    active_showers,
    find_shower,
    line_radiant,
    radiant_at,
    radiant_offset,
    solar_longitude,
)

GEM_NIGHT = datetime(2026, 12, 14, 2, 0)  # UTC


def _wcs(ra0=120.0, dec0=30.0, scale=0.1, rot_deg=0.0, w=320, h=240) -> Wcs:
    r = np.radians(rot_deg)
    # east left, north up: xi grows to the left, eta grows upwards (y down)
    cd = scale * np.array([[-np.cos(r), np.sin(r)], [-np.sin(r), -np.cos(r)]])
    return Wcs(ra0, dec0, (w - 1) / 2, (h - 1) / 2, tuple(map(tuple, cd)), w, h)


# ---- WCS ------------------------------------------------------------------------------------

def test_wcs_round_trip_and_orientation():
    w = _wcs(rot_deg=20)
    xs, ys = np.meshgrid(np.linspace(0, 319, 7), np.linspace(0, 239, 5))
    ra, dec = w.pixel_to_world(xs, ys)
    x2, y2, front = w.world_to_pixel(ra, dec)
    assert front.all()
    np.testing.assert_allclose(x2, xs, atol=1e-6)
    np.testing.assert_allclose(y2, ys, atol=1e-6)
    w0 = _wcs()
    ra_l, _ = w0.pixel_to_world(0, 119.5)
    ra_r, _ = w0.pixel_to_world(319, 119.5)
    _, dec_t = w0.pixel_to_world(159.5, 0)
    assert ra_l > ra_r and dec_t > 30  # east to the left, north up
    assert w0.pixel_scale_deg() == pytest.approx(0.1)


def test_wcs_header_round_trip_and_scaling():
    w = _wcs(rot_deg=-12)
    back = Wcs.from_header(parse_header(w.to_header()))
    for a, b in zip(w.to_dict().values(), back.to_dict().values(), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-9)
    big = w.scaled(4.0)
    ra, dec = w.pixel_to_world(100, 50)
    rb, db = big.pixel_to_world(100 * 4 + 1.5, 50 * 4 + 1.5)
    assert angular_distance(ra, dec, rb, db) < 1e-6
    # CDELT/CROTA2 headers and FITS orientation (y up) are converted
    hdr = {"CTYPE1": "RA---TAN", "CRVAL1": "10", "CRVAL2": "20", "CRPIX1": "1",
           "CRPIX2": "1", "CDELT1": "-0.1", "CDELT2": "0.1", "IMAGEW": "100", "IMAGEH": "50"}
    w2 = Wcs.from_header(hdr)
    ra, dec = w2.pixel_to_world(0, 49)  # FITS pixel (1, 1) is our bottom-left
    assert abs(ra - 10) < 1e-9 and abs(dec - 20) < 1e-9


# ---- showers --------------------------------------------------------------------------------

def test_solar_longitude_and_shower_dates():
    assert solar_longitude(datetime(2026, 3, 20, 14, 46)) == pytest.approx(0.0, abs=0.05)
    assert [s.code for s in active_showers(GEM_NIGHT)][0] == "GEM"
    assert active_showers(datetime(2026, 8, 12, 22))[0].code == "PER"
    assert not active_showers(datetime(2026, 2, 20))
    assert find_shower("geminids").code == "GEM" and find_shower("PER").code == "PER"
    with pytest.raises(ValueError, match="unknown shower"):
        find_shower("martians")


def test_radiant_drifts_with_the_date():
    gem = find_shower("GEM")
    ra, dec = radiant_at(gem, GEM_NIGHT)
    assert angular_distance(ra, dec, 112, 33) < 1.5
    ra5, _ = radiant_at(gem, datetime(2026, 12, 9, 2))
    assert 4 < (ra - ra5) < 6  # about a degree a day


# ---- offsets and fallback -------------------------------------------------------------------

def test_radiant_offset_on_the_sky():
    w = _wcs()
    rad = w.pixel_to_world(-80, 40)
    rx, ry = -80, 40
    member = (100, 100, 150, 100 + 50 * (100 - ry) / (100 - rx))  # radial, away
    fit = radiant_offset(w, member, rad)
    assert fit.offset_deg < 3 and fit.direction_ok
    rev = radiant_offset(w, member[2:] + member[:2], rad)  # endpoint order does not matter
    assert rev.offset_deg == pytest.approx(fit.offset_deg) and rev.direction_ok
    cross = radiant_offset(w, (100, 60, 100, 140), rad)  # roughly perpendicular
    assert cross.offset_deg > 45


def test_line_radiant_recovers_the_point_or_gives_up():
    from tests.synthetic import shower_sequence

    _, segs, member = shower_sequence((-60.0, 30.0))
    pt = line_radiant(segs)
    assert pt is not None and np.hypot(pt[0] + 60, pt[1] - 30) < 8
    assert line_radiant(segs[:2]) is None
    rng = np.random.default_rng(0)
    random = [tuple(rng.uniform(0, 300, 4)) for _ in range(5)]
    assert line_radiant(random, tol_deg=1.0) is None


# ---- solver engine --------------------------------------------------------------------------

class FakeSolver:
    """Returns a known WCS for whatever image it is given; records what it got."""

    name = "fake"

    def __init__(self, wcs: Wcs | None):
        self.wcs, self.seen = wcs, []

    def available(self):
        return True

    def solve(self, fits_path: Path, fov_deg):
        from lumora.engines.platesolve import read_fits_image

        img = read_fits_image(fits_path)
        self.seen.append({"bytes": fits_path.read_bytes(), "shape": img.shape})
        if self.wcs is None:
            return None
        s = img.shape[1] / self.wcs.width
        out = fits_path.with_suffix(".wcs")
        out.write_bytes(self.wcs.scaled(s).to_header())
        return out


def test_solver_gets_only_a_small_metadata_free_image():
    from lumora.engines.platesolve import solve_image

    img = np.random.default_rng(0).uniform(0, 0.1, (1200, 1800, 3)).astype(np.float32)
    truth = _wcs(w=1800, h=1200, scale=0.02)
    fake = FakeSolver(truth)
    wcs, err = solve_image(img, fake, max_side=600)
    assert err is None and fake.seen[0]["shape"] == (400, 600)
    cards = parse_header(fake.seen[0]["bytes"][:2880])
    assert set(cards) == {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "BZERO", "BSCALE"}
    ra, dec = truth.pixel_to_world(1500, 300)
    rb, db = wcs.pixel_to_world(1500, 300)
    assert angular_distance(ra, dec, rb, db) < 1e-6


def test_solver_missing_or_failing():
    from lumora.engines.platesolve import SOLVERS, pick_solver, solve_image

    img = np.zeros((60, 80, 3), np.float32)
    assert solve_image(img, None)[1].startswith("no plate solver")
    assert "found no solution" in solve_image(img, FakeSolver(None))[1]
    with pytest.raises(ValueError, match="unknown solver"):
        pick_solver("nope")
    assert set(SOLVERS) == {"astap", "astrometry"}


# ---- detect_meteors -------------------------------------------------------------------------

def _gem_wcs_and_radiant():
    ra, dec = radiant_at(find_shower("GEM"), GEM_NIGHT)
    # frame centre 15 degrees from the radiant, radiant outside the frame (upper left)
    w = _wcs(ra0=ra - 14.0, dec0=dec - 6.0, scale=0.1)
    x, y, _ = w.world_to_pixel(ra, dec)
    return w, (float(x), float(y))


@pytest.fixture
def shower_files(tmp_path):
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import shower_sequence

    wcs, rxy = _gem_wcs_and_radiant()
    frames, segs, member = shower_sequence(rxy)
    files = [str(write_linear_tiff(f, tmp_path / f"m{i:02d}.tif")) for i, f in enumerate(frames)]
    return files, wcs, segs, member


def _by_segment(info, segs):
    """Map detected candidates to the synthetic streaks by their frame."""
    return {c["frame"] - 1: c for c in info["candidates"]}


def test_detect_meteors_flags_sporadics_with_a_plate_solution(shower_files, monkeypatch):
    from lumora.agent.tools import run_tool
    from lumora.ai import external
    from lumora.engines import platesolve

    files, wcs, segs, member = shower_files
    fake = FakeSolver(wcs)
    monkeypatch.setitem(platesolve.SOLVERS, "fake", fake)
    info = run_tool("detect_meteors", {"files": files, "shower": "geminids",
                                       "capture_time": "2026-12-14T02:00:00",
                                       "plate_solve": True, "solver": "fake"})
    rad = info["radiant"]
    assert rad["source"] == "plate_solve" and rad["shower"] == "GEM" and not rad["warnings"]
    gx, gy = _gem_wcs_and_radiant()[1]
    assert np.hypot(rad["x"] - gx, rad["y"] - gy) < 1.0
    cands = _by_segment(info, segs)
    assert len(cands) == len(segs)
    for k, is_m in enumerate(member):
        assert (cands[k]["radiant_offset_deg"] <= 15) == is_m, (k, cands[k])
    # the rule review marks exactly the sporadics as non-members
    task, req, _ = external.load(info["request"])
    verdicts = {v.id: v for v in task.fallback(req).verdicts}
    flagged = sorted(k for k, c in cands.items() if verdicts[c["id"]].shower_member is False)
    assert flagged == sorted(k for k, m in enumerate(member) if not m)
    assert len(fake.seen) == 1


def test_detect_meteors_falls_back_to_line_intersection(shower_files, monkeypatch):
    from lumora.agent.tools import run_tool
    from lumora.engines import platesolve

    files, _, segs, member = shower_files
    monkeypatch.setitem(platesolve.SOLVERS, "fail", FakeSolver(None))
    info = run_tool("detect_meteors", {"files": files, "shower": "geminids",
                                       "plate_solve": True, "solver": "fail"})
    rad = info["radiant"]
    assert rad["source"] == "lines" and rad["warnings"]
    cands = _by_segment(info, segs)
    for k, is_m in enumerate(member):
        assert (cands[k]["radiant_offset_deg"] <= 15) == is_m


def test_detect_meteors_with_a_wcs_file_and_defaults_unchanged(shower_files, tmp_path):
    from lumora.agent.tools import run_tool

    files, wcs, segs, member = shower_files
    p = tmp_path / "night.wcs"
    p.write_bytes(wcs.to_header())
    info = run_tool("detect_meteors", {"files": files, "shower": "GEM", "wcs_path": str(p),
                                       "capture_time": "2026-12-14T02:00:00"})
    assert info["radiant"]["source"] == "wcs_file"
    plain = run_tool("detect_meteors", {"files": files})
    assert plain["radiant"] is None
    assert all(c["radiant_offset_deg"] is None for c in plain["candidates"])
