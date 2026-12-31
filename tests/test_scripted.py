"""An AI's own script as a step before the grade (lumora.single.scripted, ai.scripted)."""

import json
import shutil

import cv2
import numpy as np
import pytest

from lumora.agent.tools import REGISTRY, run_tool
from lumora.ai.plan import apply_plan
from lumora.ai.session import EditSession
from lumora.core.params import EditParams, HealSpot, ScriptedStep
from lumora.single.render import render
from lumora.single.scripted import apply_scripted, measure_change

H, W = 240, 360


def scene(rng=None, noise=0.004):
    rng = rng or np.random.default_rng(3)
    ramp = np.linspace(0.35, 0.6, W, dtype=np.float32)[None, :, None]
    img = np.repeat(np.repeat(ramp, H, 0), 3, 2) * np.array([0.9, 1, 1.05], np.float32)
    img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    img[90:130, 200:206] = 0.1  # a pole to take away
    return img


def u16(a):
    return (np.clip(a, 0, 1) * 65535 + 0.5).astype(np.uint16)


def fixed(a):
    """What a good script does: the same ground from beside the pole."""
    out = a.copy()
    out[86:134, 197:209] = a[86:134, 217:229]
    return out


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), u16(scene())[..., ::-1])
    return p


def read(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)[..., ::-1]


def write(p, img):
    cv2.imwrite(str(p), img[..., ::-1] if img.ndim == 3 else img)
    return str(p)


def adopt(photo, tmp_path, change=fixed, **kw):
    out = run_tool("prepare_script", {"input_path": str(photo)})
    res = write(tmp_path / "r.tif", change(read(out["picture"])))
    return run_tool("submit_script", {"input_path": str(photo), "step": out["step"],
                                      "result_path": res, **kw})


# ---- pixels ----------------------------------------------------------------------------


def test_untouched_pixels_keep_every_bit(tmp_path):
    handed = u16(scene())
    change, info, warnings = measure_change(handed, fixed(handed))
    img = np.random.default_rng(0).random((H, W, 3), np.float32)
    change.save(tmp_path / "c.npz")
    step = ScriptedStep(id="s1", file=str(tmp_path / "c.npz"))
    out = apply_scripted(img, [step])
    outside = np.ones((H, W), bool)
    outside[86:134, 197:209] = False
    assert np.array_equal(out[outside], img[outside])
    assert not np.array_equal(out, img) and warnings == []
    assert info["box"] == pytest.approx([197 / W, 86 / H, 12 / W, 48 / H], abs=.004)
    assert apply_scripted(img, [step.model_copy(update={"strength": 0})]) is img


def test_the_step_shows_the_script_s_pixels_and_fades(tmp_path):
    from lumora.core.color import srgb_to_work
    from lumora.core.image import srgb_to_linear

    handed = u16(scene())
    result = fixed(handed)
    measure_change(handed, result)[0].save(tmp_path / "c.npz")
    lin = [srgb_to_work(srgb_to_linear(x.astype(np.float32) / 65535)) for x in (handed, result)]
    step = ScriptedStep(id="s1", file=str(tmp_path / "c.npz"))
    assert np.abs(apply_scripted(lin[0], [step]) - lin[1]).max() < 1e-3
    half = apply_scripted(lin[0], [step.model_copy(update={"strength": .5})])
    assert np.abs(half - (lin[0] + lin[1]) / 2).max() < 1e-3


@pytest.mark.parametrize("scale", [1 / 2, 1 / 3, .41, .77])
def test_a_preview_shows_what_the_export_will(tmp_path, scale):
    handed = u16(scene(noise=0))
    measure_change(handed, fixed(handed))[0].save(tmp_path / "c.npz")
    step = ScriptedStep(id="s1", file=str(tmp_path / "c.npz"))
    img = np.full((H, W, 3), .4, np.float32)
    size = (round(W * scale), round(H * scale))
    small = cv2.resize(apply_scripted(img, [step]), size, interpolation=cv2.INTER_AREA)
    seen = apply_scripted(cv2.resize(img, size, interpolation=cv2.INTER_AREA), [step])
    soft = [cv2.GaussianBlur(a, (0, 0), 1) for a in (small, seen)]
    assert np.abs(soft[0] - soft[1]).max() < .15 * np.abs(soft[0] - .4).max()


def test_an_empty_list_is_identity_and_models_cannot_add_steps(tmp_path):
    img = np.random.default_rng(0).random((20, 20, 3), np.float32)
    assert np.array_equal(render(img, EditParams()), img)
    from lumora.ai.plan import EditPlan

    plan = EditPlan(adjustments={"scripted": [{"id": "x", "file": "/etc/passwd"}]})
    params, warnings = apply_plan(EditParams(), plan)[:2]
    assert params.scripted == [] and "scripted" in str(warnings)


# ---- checks -----------------------------------------------------------------------------


@pytest.mark.parametrize(("change", "says"), [
    (lambda a: a[:-1], "keep its size"),
    (lambda a: a, "the same as"),
    (lambda a: (a // 257).astype(np.uint8), "the same as"),  # only fewer bits
])
def test_what_cannot_be_adopted(change, says):
    handed = u16(scene())
    with pytest.raises(ValueError, match=says):
        measure_change(handed, change(handed))


def flat(a):
    out = a.copy()
    out[60:180, 100:260] = np.median(a[60:180, 100:260], axis=(0, 1))
    return out


def rough(a):
    n = np.random.default_rng(1).normal(0, .03 * 65535, (120, 160, 3))
    out = a.astype(np.float64)
    out[60:180, 20:180] += n
    return np.clip(out, 0, 65535).astype(np.uint16)


def hard(a):
    out = a.astype(np.float64)
    out[40:80, 40:160] *= 1.25
    return np.clip(out, 0, 65535).astype(np.uint16)


def white(a):
    out = a.copy()
    out[40:80, 40:160] = 65535
    return out


@pytest.mark.parametrize(("change", "says"), [
    (flat, "smooth patch"), (rough, "times as rough"), (hard, "new edge"),
    (white, "pure black or white"), (lambda a: (a * .9).astype(np.uint16), "of the photo"),
    (lambda a: fixed(a // 257).astype(np.uint8), "8 bits")])
def test_what_looks_wrong_is_said(change, says):
    handed = u16(scene())
    assert says in " | ".join(measure_change(handed, change(handed))[2])


def test_a_feathered_change_has_no_new_edge():
    handed = u16(scene())
    m = np.zeros((H, W), np.float32)
    m[40:120, 40:160] = 1
    m = cv2.GaussianBlur(m, (0, 0), 12)
    m[m < .004] = 0
    bright = np.clip(handed * 1.15, 0, 65535).astype(np.uint16)
    assert "edge" not in str(measure_change(handed, bright, m)[2])


def test_only_the_mask_is_adopted():
    handed = u16(scene())
    m = np.zeros((H, W), np.float32)
    m[80:140, 190:215] = 1
    change, info, warnings = measure_change(handed, np.roll(handed, 2, axis=1), m)
    assert change.delta.shape[0] <= 60 and change.delta.shape[1] <= 25
    assert "shifted" in str(warnings) and info["left_out_pct"] > 50


# ---- the edit ---------------------------------------------------------------------------


def test_the_result_is_a_step_under_the_grade(photo, tmp_path):
    run_tool("edit_tweak", {"input_path": str(photo), "changes": {"tone.contrast": .3}})
    script = tmp_path / "fix.py"
    script.write_text("print('clone')")
    r = adopt(photo, tmp_path, note="pole taken away", script_path=str(script))
    assert r["step"] == "s1" and any("photographer" in w for w in r["warnings"])
    assert all(cv2.imread(p) is not None for p in r["images"]) and len(r["images"]) == 2
    s = EditSession.open(photo)
    assert s.current().tone.contrast == .3 and s.node().kind == "script"
    assert (s.dir_for(photo) / "scripted" / "s1" / "script.txt").read_text() == "print('clone')"
    out = tmp_path / "full.png"
    run_tool("edit_render", {"input_path": str(photo), "output_path": str(out)})
    img = cv2.imread(str(out))
    assert abs(float(img[100:120, 202].mean()) - float(img[100:120, 215].mean())) < 6
    run_tool("edit_undo", {"input_path": str(photo)})
    assert EditSession.open(photo).current().scripted == []


def test_strength_and_mask_change_without_the_script(photo, tmp_path):
    adopt(photo, tmp_path)
    r = run_tool("submit_script", {"input_path": str(photo), "step": "s1", "strength": .4})
    assert EditSession.open(photo).current().scripted[0].strength == .4 and r["strength"] == .4
    with pytest.raises((ValueError, KeyError), match="nowhere"):
        run_tool("submit_script", {"input_path": str(photo), "step": "s1", "mask": "nowhere"})
    with pytest.raises(ValueError, match="s9"):
        run_tool("submit_script", {"input_path": str(photo), "step": "s9", "strength": .4})


def test_a_better_try_takes_the_place_of_the_first(photo, tmp_path):
    adopt(photo, tmp_path)
    again = run_tool("prepare_script", {"input_path": str(photo), "step": "s1"})
    assert abs(int(read(again["picture"])[110, 203, 1]) - int(u16(scene())[110, 203, 1])) < 300
    first = EditSession.open(photo).current().scripted[0].file
    write(tmp_path / "r2.tif", hard(fixed(read(again["picture"]))))
    r = run_tool("submit_script", {"input_path": str(photo), "step": "s1",
                                   "result_path": str(tmp_path / "r2.tif")})
    assert "n0_vs_n2" in r["images"][0]  # beside the photo without it, not the first try
    s = EditSession.open(photo)
    assert len(s.current().scripted) == 1 and s.current().scripted[0].file != first
    s.preview("n1", 200)  # the earlier state still renders


def test_a_second_script_sees_the_first(photo, tmp_path):
    adopt(photo, tmp_path)
    r = run_tool("prepare_script", {"input_path": str(photo)})
    assert r["step"] == "s2"
    got = read(r["picture"])
    assert abs(int(got[110, 203, 1]) - int(got[110, 223, 1])) < 2500
    run_tool("submit_script", {"input_path": str(photo), "step": "s2",
                               "result_path": write(tmp_path / "b.tif", hard(got))})
    assert [x.id for x in EditSession.open(photo).current().scripted] == ["s1", "s2"]


def test_repairs_that_change_meanwhile(photo, tmp_path):
    spot = HealSpot(points=[(.2, .2)], radius=.02)
    out = run_tool("prepare_script", {"input_path": str(photo)})
    s = EditSession.open(photo)
    s.tweak({"heal": [spot.model_dump(mode="json")]})
    res = write(tmp_path / "r.tif", fixed(read(out["picture"])))
    args = {"input_path": str(photo), "step": out["step"], "result_path": res}
    with pytest.raises(ValueError, match="prepare_script again"):
        run_tool("submit_script", args)
    r = adopt(photo, tmp_path)
    assert not any("look at its place" in w for w in r["warnings"])
    s = EditSession.open(photo)
    n = s.tweak({"heal": []})
    assert any("look at its place" in w for w in n.warnings)
    assert not s.tweak({"tone.contrast": .1}).warnings


def test_the_folder_may_move_and_lost_pixels_are_an_error(photo, tmp_path):
    adopt(photo, tmp_path)
    s = EditSession.open(photo)
    d = s.dir_for(photo)
    p = d / "session.json"
    state = json.loads(p.read_text(encoding="utf-8"))
    for n in state["nodes"].values():
        for st in n["params"]["scripted"]:
            st["file"] = "C:\\old\\place\\" + st["file"].replace("\\", "/").split("/")[-1]
    p.write_text(json.dumps(state), encoding="utf-8")
    s = EditSession.open(photo)
    s.rendered(max_side=100)
    shutil.rmtree(d / "scripted" / "s1")
    with pytest.raises(ValueError, match="are gone"):
        EditSession.open(photo).rendered(max_side=90)


def test_other_photos_do_not_get_the_pixels(photo, tmp_path):
    adopt(photo, tmp_path)
    other = tmp_path / "b.png"
    shutil.copy(photo, other)
    run_tool("edit_sync", {"source": str(photo), "targets": [str(other)]})
    assert EditSession.open(other).current().scripted == []


def test_a_layer_of_its_own(photo, tmp_path):
    from lumora.single.layers import edit_layers

    adopt(photo, tmp_path, note="pole taken away")
    s = EditSession.open(photo)
    img = np.asarray(s.frame().data, np.float32)
    final = render(img, s.current())
    layers = list(edit_layers(img, s.current(), final))
    mine = next(la for la in layers if la.group == "Scripted steps")
    assert mine.name == "s1 pole taken away"
    assert mine.mask[110, 203] == 1 and mine.mask[10, 10] == 0


def test_the_picture_stays_here(photo):
    """Only a small preview is an image for the model; the picture is a path."""
    r = run_tool("prepare_script", {"input_path": str(photo)})
    assert r["picture"] not in r["images"]
    assert "get_task_spec" not in REGISTRY["prepare_script"].description
    assert max(cv2.imread(r["images"][0]).shape) <= 1024
