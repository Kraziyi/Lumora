"""Tests for the benchmark tooling (synthetic data only; no photos)."""

import json

import numpy as np
import pytest

from benchmarks import speed
from benchmarks.quality import metrics
from benchmarks.quality.samples import Manifest, Sample, fingerprint, load_manifest, locate


def _sample(**kw):
    base = dict(id="a", file="X.CR3", size_bytes=10, fingerprint="0" * 64, make="Canon",
                model="EOS R8", scene="landscape", lighting="daylight")
    return Sample(**{**base, **kw})


# --- speed ---------------------------------------------------------------------------------

def test_synthetic_frame_is_deterministic_and_linear():
    a = speed.synthetic_frame(96, 64, seed=1)
    b = speed.synthetic_frame(96, 64, seed=1)
    assert a.shape == (64, 96, 3) and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.max() > 1  # contains a clipped highlight


def test_every_op_is_valid_edit_params():
    from lumora.core.params import EditParams

    for name, p in speed.OPS.items():  # render ops only; stack ops are separate
        EditParams.model_validate(p)
        assert name == "identity" or EditParams.model_validate(p) != EditParams()


def test_run_reports_every_op(monkeypatch):
    monkeypatch.setitem(speed.SIZES, "tiny", (48, 32))
    res = speed.run(["tiny"], ["tone", "mask_linear"], {"tiny": 1})
    assert [r.op for r in res] == ["identity", "tone", "mask_linear"]
    assert all(r.median_s > 0 and r.peak_mb >= 0 for r in res)
    assert res[0].delta_s is None and res[1].delta_s is not None


def test_run_reports_stack_ops_only_on_stack_sizes(monkeypatch):
    monkeypatch.setitem(speed.SIZES, "tiny", (48, 32))
    monkeypatch.setitem(speed.SIZES, "small", (64, 48))
    ops = ["tone", *speed.STACK_OPS]
    res = speed.run(["tiny", "small"], ops, {"tiny": 1, "small": 1},
                    stack_sizes=["tiny"], stack_frames=4)
    tiny = [r.op for r in res if r.size == "tiny"]
    small = [r.op for r in res if r.size == "small"]
    assert tiny == ["identity", "tone", *speed.STACK_OPS]
    assert small == ["identity", "tone"]
    stack = [r for r in res if r.op in speed.STACK_OPS]
    assert all(r.median_s > 0 and r.peak_mb > 0 and r.delta_s is None for r in stack)


def test_stack_ops_are_not_edit_params():
    assert not set(speed.STACK_OPS) & set(speed.OPS)


def _rep(**times):
    return {"results": [{"op": k, "size": "24mp", "median_s": v} for k, v in times.items()]}


def test_compare_flags_only_real_regressions():
    base = _rep(a=1.0, b=1.0, tiny=0.001, gone=1.0)
    head = _rep(a=1.5, b=1.1, tiny=0.004, new=9.0)
    regs = speed.compare(base, head, threshold=0.2, min_abs_s=0.005)
    assert [(r.op, r.ratio) for r in regs] == [("a", 1.5)]


def test_main_compare_exit_code(tmp_path, monkeypatch):
    monkeypatch.setitem(speed.SIZES, "tiny", (48, 32))
    base = tmp_path / "base.json"
    base.write_text(json.dumps(_rep()), encoding="utf-8")
    out = tmp_path / "head.json"
    assert speed.main(["--sizes", "tiny", "--ops", "tone", "--repeats", "1",
                       "--out", str(out), "--compare", str(base)]) == 0
    slow = {"results": [{"op": "tone", "size": "tiny", "median_s": 0.0}]}
    base.write_text(json.dumps(slow), encoding="utf-8")
    monkeypatch.setattr(speed, "compare", lambda *a: [speed.Regression("tone", "tiny", 0, 1)])
    assert speed.main(["--sizes", "tiny", "--ops", "tone", "--repeats", "1",
                       "--out", str(out), "--compare", str(base)]) == 1


# --- quality: manifest ------------------------------------------------------------------------

def test_committed_manifest_is_valid_and_path_free():
    man = load_manifest()
    assert 10 <= len(man.samples) <= 30
    assert {"Hasselblad", "Canon", "Sony"} <= {s.make for s in man.samples}
    for s in man.samples:
        assert "/" not in s.file and "\\" not in s.file
        assert len(s.fingerprint) == 64


@pytest.mark.parametrize("bad", ["dir/X.CR3", "C:\\x\\X.CR3", "X.jpg"])
def test_sample_file_must_be_bare_raw_name(bad):
    with pytest.raises(ValueError):
        _sample(file=bad)


def test_manifest_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        Manifest(samples=[_sample(), _sample()])


def test_locate_matches_name_size_and_fingerprint(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    good = tmp_path / "a" / "b" / "X.CR3"
    good.write_bytes(b"real raw")
    decoy = tmp_path / "X.CR3"
    decoy.write_bytes(b"other!!!")  # same name and size, different content
    s = _sample(size_bytes=8, fingerprint=fingerprint(good))
    assert locate([s], tmp_path) == {"a": good}


# --- quality: metrics -------------------------------------------------------------------------

def _textured(h=240, w=320, seed=0):
    import cv2

    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 1, (h // 8, w // 8, 3)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def test_identical_images_score_perfectly():
    img = _textured()
    m = metrics.compare(img, img)
    assert m["deltaE76_mean"] < 0.5
    assert m["ssim_L"] > 0.99
    assert m["hist_L_emd"] < 0.5


def test_alignment_recovers_a_crop_with_same_aspect_ratio():
    img = _textured(480, 640)
    ref = img[60:420, 80:560]  # 3:4 crop of a 3:4 image, as an exported, cropped edit
    al = metrics.align(img, ref)
    assert al.method == "similarity"
    err = np.abs(al.image - ref)[al.valid].mean()
    assert err < 0.03


def test_brighter_reference_shows_negative_l_difference():
    img = _textured() * 0.5
    m = metrics.compare(img, np.clip(img * 1.6, 0, 1))
    assert m["mean_L_diff"] < -5


def test_stats_counts_clipping_and_crushing():
    img = np.zeros((10, 10, 3), np.float32)
    img[:2] = 1.0
    s = metrics.stats(img)
    assert s["clipped_pct"] == pytest.approx(20)
    assert s["crushed_pct"] == pytest.approx(80)


# --- meteors -------------------------------------------------------------------------------

def _truth(**kw):
    from benchmarks.meteors.truth import TruthSet

    return TruthSet.model_validate({"name": "t", **kw})


def _det(file, x0, y0, x1, y1, **kw):
    from benchmarks.meteors.score import Detection

    return Detection(file, x0, y0, x1, y1, length_px=float(np.hypot(x1 - x0, y1 - y0)), **kw)


def test_meteor_score_counts_known_recall_and_precision():
    from benchmarks.meteors.score import score

    files = [f"f{i}.tif" for i in range(6)]
    truth = _truth(meteors=[
        {"file": "f1.tif", "x0": 10, "y0": 10, "x1": 110, "y1": 10, "label": "shower"},
        {"file": "f2.tif", "x0": 50, "y0": 50, "x1": 50, "y1": 90, "label": "shower"},
        {"file": "f3.tif", "x0": 0, "y0": 0, "x1": 300, "y1": 300, "label": "sporadic"},
        {"file": "f4.tif"},  # frame only
    ])
    dets = [
        _det("f1.tif", 20, 12, 100, 12),          # hit (shorter, close, same direction)
        _det("f2.tif", 50, 55, 90, 55),           # wrong direction: miss + false positive
        _det("f4.tif", 1, 1, 30, 30, peak=0.3),   # frame-only hit
        _det("f5.tif", 1, 1, 30, 30, label="plane"),  # false positive
        _det("f0.tif", 10, 10, 20, 20, label="noise"),  # false positive, wrong angle
    ]
    res = score(truth, dets, files)
    assert (res.truth, res.detected, res.matched) == (4, 5, 2)
    assert res.recall == 0.5 and res.precision == 0.4
    assert res.recall_by_label == {"shower": [1, 2], "sporadic": [0, 1], "unlabelled": [1, 1]}
    assert res.recall_by_length["50-150px"] == [1, 1] and res.recall_by_length[">=400px"] == [0, 1]
    assert res.false_positives_by_label == {"unreviewed": 1, "plane": 1, "noise": 1}
    assert [m["file"] for m in res.missed] == ["f2.tif", "f3.tif"]


def test_meteor_score_adjacent_frame_and_one_to_one():
    from benchmarks.meteors.score import score

    files = ["a", "b", "c"]
    truth = _truth(meteors=[{"file": "b", "x0": 0, "y0": 0, "x1": 100, "y1": 0}])
    two = [_det("c", 10, 1, 90, 1), _det("b", 10, 2, 90, 2)]
    res = score(truth, two, files)
    assert res.matched == 1 and res.precision == 0.5
    assert res.false_positives[0]["file"] == "c"  # the same-frame detection wins
    assert score(truth, [_det("c", 10, 1, 90, 1)], files, frame_tol=0).matched == 0


def test_meteor_score_incomplete_truth_reports_recall_only():
    from benchmarks.meteors.score import score

    truth = _truth(complete=False, meteors=[{"file": "a"}])
    res = score(truth, [_det("a", 0, 0, 9, 9), _det("a", 50, 0, 60, 9)], ["a"])
    assert res.recall == 1.0 and res.precision is None and res.false_positives == []


def test_meteor_truth_errors_are_one_line(tmp_path):
    from benchmarks.meteors.truth import TruthError, load_truth

    cases = {
        "bad.json": "{not json",
        "half.json": json.dumps({"name": "x", "meteors": [{"file": "a", "x0": 1}]}),
        "extra.json": json.dumps({"name": "x", "meteors": [{"file": "a", "colour": 1}]}),
        "files.json": json.dumps({"name": "x", "files": ["a"], "meteors": [{"file": "b"}]}),
    }
    for name, text in cases.items():
        (tmp_path / name).write_text(text)
        with pytest.raises(TruthError) as e:
            load_truth(tmp_path / name)
        assert "\n" not in str(e.value) and name in str(e.value)
    with pytest.raises(TruthError, match="no such file"):
        load_truth(tmp_path / "missing.json")


def test_meteor_benchmark_runs_on_a_synthetic_sequence(tmp_path):
    from benchmarks.meteors import run
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import shower_sequence

    frames, segs, member = shower_sequence((-200.0, -150.0), n_members=4, n_sporadic=1)
    files = [write_linear_tiff(f, tmp_path / f"m{i:02d}.tif").name for i, f in enumerate(frames)]
    meteors = [{"file": files[k + 1], "x0": s[0], "y0": s[1], "x1": s[2], "y1": s[3],
                "label": "shower" if m else "sporadic"}
               for k, (s, m) in enumerate(zip(segs, member, strict=True))]
    (tmp_path / run.TRUTH_NAME).write_text(json.dumps(
        {"version": 1, "name": "synthetic", "meteors": meteors}))
    out = tmp_path / "score.json"
    hist = tmp_path / "hist.jsonl"
    assert run.main([str(tmp_path), "--out", str(out), "--history", str(hist)]) == 0
    res = json.loads(out.read_text())
    assert res["truth"] == 5 and res["recall"] == 1.0 and res["precision"] == 1.0
    assert res["runtime_s"] >= 0
    assert json.loads(hist.read_text().splitlines()[0])["recall"] == 1.0
    (tmp_path / "broken.json").write_text("[]")
    assert run.main([str(tmp_path), "--truth", str(tmp_path / "broken.json")]) == 2
