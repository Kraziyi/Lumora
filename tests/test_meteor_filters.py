"""Shower-only and size filters for meteor composites, satellite checks (#62)."""

import numpy as np
import pytest

from lumora.ai.meteor_composite import CompositeCandidate, select_meteors
from lumora.multi.meteor_filters import DEFAULT_FILTERS, CompositeFilters, effective_filters


def _c(id, **kw):
    base = dict(number=1, frame=0, label="meteor", confidence=0.7, length_px=60.0,
                center=(0.5, 0.5), snr=12.0, flux=1.0, radiant_offset_deg=3.0,
                direction_ok=True)
    return CompositeCandidate(id=id, **{**base, **kw})


CANDS = [
    _c("m1", flux=3.0), _c("m2", flux=1.0), _c("off", radiant_offset_deg=40.0),
    _c("back", direction_ok=False), _c("short", length_px=12.0), _c("dim", snr=3.0),
    _c("sat", label="satellite"), _c("unknown", radiant_offset_deg=None, direction_ok=None),
]
ALL = [c.id for c in CANDS]


def test_defaults_drop_nothing():
    kept, dropped, warnings = select_meteors(ALL, CANDS, dict(DEFAULT_FILTERS))
    assert kept == ALL and dropped == [] and warnings == []


def test_each_dropped_meteor_has_a_reason():
    f = {**DEFAULT_FILTERS, "shower_only": True, "min_length_px": 20, "min_snr": 5,
         "exclude_labels": ["satellite"]}
    kept, dropped, warnings = select_meteors(ALL, CANDS, f)
    assert kept == ["m1", "m2", "unknown"]
    assert {d["id"]: d["reason"] for d in dropped} == {
        "off": "off_radiant", "back": "wrong_direction", "short": "too_short",
        "dim": "too_faint", "sat": "label"}
    assert warnings and "radiant is unknown" in warnings[0]


def test_max_count_keeps_the_brightest_and_user_ids_win():
    f = {**DEFAULT_FILTERS, "max_count": 1, "shower_only": True}
    kept, dropped, _ = select_meteors(["m1", "m2", "off"], CANDS, f)
    assert kept == ["m1"]
    assert {d["id"]: d["reason"] for d in dropped} == {"m2": "max_count",
                                                       "off": "off_radiant"}
    kept, dropped, _ = select_meteors(["m1", "m2"], CANDS, f, include_ids=["off"],
                                      exclude_ids=["m1"])
    assert kept == ["off"]  # the forced id fills the only place
    assert {"id": "m1", "reason": "user_excluded"} in dropped
    with pytest.raises(ValueError, match="both"):
        select_meteors([], CANDS, f, include_ids=["m1"], exclude_ids=["m1"])
    with pytest.raises(ValueError, match="unknown"):
        select_meteors([], CANDS, f, include_ids=["nope"])


def test_user_filter_values_are_locked():
    plan = CompositeFilters(shower_only=True, min_length_px=50, max_count=3)
    user = CompositeFilters(min_length_px=10, shower_only=False)
    eff, locked = effective_filters(plan, user)
    assert eff["min_length_px"] == 10 and eff["shower_only"] is False
    assert eff["max_count"] == 3 and locked == ["min_length_px", "shower_only"]
    assert effective_filters(None, None) == (DEFAULT_FILTERS, [])


def test_rule_review_labels_a_uniform_multi_frame_line_a_satellite():
    from lumora.ai.meteor import _rule_verdict
    from lumora.multi.meteor_filters import MeteorCandidate

    flat = MeteorCandidate(id="s", length_px=120, frames_present=3,
                           brightness_profile=[1.0] * 20, taper=0.02)
    assert _rule_verdict(flat).label == "satellite"
    blinking = MeteorCandidate(id="p", length_px=120, frames_present=3,
                               brightness_profile=([0.2] * 3 + [1.0]) * 5, taper=0.0)
    assert _rule_verdict(blinking).label == "plane"


def test_detection_measures_taper_snr_and_flux():
    from lumora.multi.meteors import detect_streaks
    from tests.synthetic import add_streak, night_sequence

    frames, mask = night_sequence(n=5, h=160, w=240, horizon=False, seed=2)
    frames[1] = add_streak(frames[1], (40, 40), (140, 80), peak=0.4)
    frames[3] = add_streak(frames[3], (40, 120), (200, 120), peak=0.4, taper=False)
    got = {s.frame: s for s in detect_streaks(frames, mask) if s.length_px > 60}
    assert got[1].taper > 0.3 and got[3].taper < 0.15
    assert got[1].snr > 20 and got[1].flux > 0
    half = got[1].scaled(0.5)
    assert half.flux == pytest.approx(got[1].flux * 0.5) and half.snr == got[1].snr


def test_shower_only_composite_keeps_exactly_the_members(tmp_path):
    from lumora.agent.tools import run_tool
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import add_streak, shower_sequence
    from tests.test_radiant import _gem_wcs_and_radiant

    wcs, rxy = _gem_wcs_and_radiant()
    frames, segs, member = shower_sequence(rxy, n_members=6, n_sporadic=2)
    last = len(frames) - 1
    frames[0] = add_streak(frames[0], (60, 200), (78, 205), peak=0.08)  # short, faint
    frames[last] = add_streak(frames[last], (250, 30), (268, 33), peak=0.08)
    files = [str(write_linear_tiff(f, tmp_path / f"m{i:02d}.tif")) for i, f in enumerate(frames)]
    (tmp_path / "night.wcs").write_bytes(wcs.to_header())
    base = write_linear_tiff(np.median(np.stack(frames), axis=0), tmp_path / "base.tif")
    det = run_tool("detect_meteors", {"files": files, "shower": "geminids",
                                      "wcs_path": str(tmp_path / "night.wcs"),
                                      "capture_time": "2026-12-14T02:00:00"})
    by_frame = {}
    for c in det["candidates"]:
        if c["length_px"] > 30:
            by_frame.setdefault(c["frame"], c["id"])
    members = sorted(by_frame[k + 1] for k, m in enumerate(member) if m)
    common = {"review_request": det["request"], "base_path": str(base), "preview": None}
    plain = run_tool("composite_meteors", {**common, "output_path": str(tmp_path / "a.tif")})
    assert len(plain["included"]) >= len(segs) and plain["dropped"] == []
    res = run_tool("composite_meteors", {
        **common, "output_path": str(tmp_path / "b.tif"),
        "filters": {"shower_only": True, "radiant_tolerance_deg": 10, "min_length_px": 30,
                    "min_snr": 5}})
    assert sorted(res["included"]) == members
    reasons = {d["reason"] for d in res["dropped"]}
    assert "off_radiant" in reasons and reasons <= {"off_radiant", "wrong_direction",
                                                    "too_short", "too_faint"}
    assert res["locked_filters"] == ["min_length_px", "min_snr", "radiant_tolerance_deg",
                                     "shower_only"]
    # a plan cannot loosen a locked value
    loose = {"include": plain["included"], "filters": {"min_length_px": 0}}
    res2 = run_tool("composite_meteors", {
        **common, "output_path": str(tmp_path / "c.tif"), "plan": loose,
        "filters": {"min_length_px": 30}})
    assert res2["filters"]["min_length_px"] == 30
    assert res2["plan"]["filters"]["min_length_px"] == 0
