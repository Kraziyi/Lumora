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
