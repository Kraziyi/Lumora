"""Every registered AI task honours the same contract (AGENTS.md):

- it can be asked by any vision-language model (text + images in, JSON out, one repair round),
- it can be answered externally (dump -> request folder -> load round-trips exactly),
- its rule fallback is a valid answer,
- only downscaled, metadata-free JPEG previews leave the machine.

A new task fails `test_every_task_has_an_example` until an example request is added here.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from lumora.ai.task import get_task, list_tasks

MAX_PREVIEW_SIDE = 1024


def _grading():
    from lumora.ai.request import build_request
    from lumora.core.params import EditParams
    from tests.synthetic import gradient_sky_scene

    return build_request(gradient_sky_scene(), EditParams())


def _edit():
    from lumora.ai.request import build_request
    from lumora.core.params import EditParams, ToneParams
    from tests.synthetic import gradient_sky_scene

    return build_request(gradient_sky_scene(), EditParams(tone=ToneParams(exposure_ev=0.3)),
                         "prompt", "three directions", base=EditParams(),
                         request_kind="variants", locks=["tone.exposure_ev"],
                         path=["n1 [photographer (by hand)] changed tone.exposure_ev 0 -> 0.3"],
                         feedback=['liked n1 ("bright")'])


def _meteor_review():
    from lumora.ai.meteor import MeteorReviewRequest
    from lumora.multi.meteors import detect_streaks, to_candidates
    from tests.test_meteors import _sequence

    frames, mask = _sequence()
    return MeteorReviewRequest(candidates=to_candidates(detect_streaks(frames, mask), frames))


def _meteor_composite():
    from tests.test_meteors import _plan_req

    return _plan_req()[0]


def _frame_blend():
    from lumora.ai.frame_blend import build_frame_blend_request
    from tests.synthetic import landscape_scene

    img = landscape_scene()[0]
    return build_frame_blend_request([img * g for g in (0.5, 1.0, 1.6)])


def _sky_join():
    from lumora.ai.sky_join import build_sky_join_request
    from tests.synthetic import sky_and_foreground

    t = sky_and_foreground(h=200, w=300)
    return build_sky_join_request(t["sky"], t["ground"])


def _night_sets():
    import tempfile
    from pathlib import Path

    from lumora.ai.night_sets import build_night_sets_request
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import night_sequence

    with tempfile.TemporaryDirectory() as d:
        return build_night_sets_request([
            write_linear_tiff(f, Path(d) / f"n{i}.tif")
            for i, f in enumerate(night_sequence(n=4, h=120, w=160, n_stars=60)[0])])[0]


def _hdr():
    from lumora.ai.hdr import build_hdr_request
    from tests.synthetic import bracket, hdr_scene

    t = [0.25, 1.0, 4.0]
    return build_hdr_request(bracket(hdr_scene(), t), t)


def _focus():
    from lumora.ai.focus import build_focus_request
    from tests.synthetic import detail_scene, focus_bracket

    return build_focus_request(focus_bracket(detail_scene()))


def _astro():
    from lumora.ai.astro import build_astro_request
    from tests.synthetic import night_sequence

    return build_astro_request(night_sequence(n=4)[0])


def _background():
    from lumora.ai.background import build_background_request
    from tests.synthetic import background_scene

    return build_background_request(background_scene(h=120, w=180)["image"])


def _milky_way():
    from lumora.ai.milky_way import build_milky_way_request
    from tests.synthetic import milky_way_scene

    return build_milky_way_request(milky_way_scene()[0])


def _emission():
    from lumora.ai.emission import build_emission_request
    from tests.synthetic import emission_scene

    img, parts = emission_scene()
    return build_emission_request(img, parts["guide"], "file")


def _star_trails():
    from lumora.ai.star_trails import build_star_trails_request
    from tests.synthetic import night_sequence

    return build_star_trails_request(night_sequence(n=4, rot_deg=0.0, shift=(3, 1))[0])


def _film_look():
    from lumora.ai.film_look import FilmLookRequest
    from lumora.core.frames import thumbnail_jpeg

    photo = np.full((300, 400, 3), 0.2, np.float32)
    return FilmLookRequest(photos=2, images=[thumbnail_jpeg(photo, 768)] * 2)


def _film_areas():
    from lumora.ai.film_areas import Sheets, build_film_areas_request
    from lumora.filmdata.grain import Scan, find_areas
    from tests.synthetic import film_grain

    v = (0.5 + film_grain(400, 500, 10.0)).astype(np.float32)
    areas = find_areas(Scan(v, 8, "png"), 0, 10.0)
    sheets = Sheets(1)
    sheets.add(v, False, list(enumerate(areas)))
    return build_film_areas_request(areas, 10.0, sheets.images())


def _panorama():
    from lumora.ai.panorama import build_panorama_request
    from tests.synthetic import pano_frames, pano_world

    return build_panorama_request(pano_frames(pano_world(), [0.0, 30.0, 60.0])[0])[0]


def _timelapse():
    from lumora.ai.timelapse import build_timelapse_request
    from tests.synthetic import timelapse_sequence

    frames, ev, _ = timelapse_sequence(n=12)
    return build_timelapse_request(frames, list(ev))


def _framing():
    from lumora.ai.framing import build_framing_request
    from tests.test_level import seascape, tilt

    return build_framing_request(tilt(seascape(), 2.0))


def _defringe():
    from lumora.ai.fringing import build_fringing_request
    from tests.test_defringe import fringed

    return build_fringing_request(fringed(), masks=["sky"])


def _caption():
    from lumora.ai.caption import CaptionRequest
    from lumora.core.frames import thumbnail_jpeg
    from tests.synthetic import landscape_scene

    return CaptionRequest(captured="2026-05-01 06:10", prompt="heron at the lake",
                          thumbnails=[thumbnail_jpeg(landscape_scene()[0])])


def _review():
    import tempfile
    from pathlib import Path

    from lumora.ai.review import build_review_request
    from lumora.ai.session import EditSession
    from lumora.core.io import write_linear_tiff
    from tests.test_review import ridge

    path = Path(tempfile.mkdtemp()) / "hills.tif"
    write_linear_tiff(ridge()[0], path)
    s = EditSession.open(path)
    s.tweak({"presence.texture": 1.0}, lock=False)
    return build_review_request(s)


def _cull_catalog():
    import tempfile
    from pathlib import Path

    from lumora.cull.catalog import Catalog
    from tests.synthetic import detail_scene, landscape_scene
    from tests.test_cull_workflow import blur, write

    d = Path(tempfile.mkdtemp())
    for i, sigma in enumerate((0.5, 2.0, 1.0)):
        write(d / f"b{i}.jpg", blur(detail_scene(300, 400), sigma), i)
    write(d / "z.jpg", landscape_scene(300, 400)[0], 900)
    cat = Catalog(d)
    cat.scan()
    return cat


def _grouping():
    from lumora.ai.cull import build_grouping_request

    return build_grouping_request(_cull_catalog(), ["g1", "g2"])


def _cull_group():
    from lumora.ai.cull import build_group_request

    return build_group_request(_cull_catalog(), ["g1", "g2"], "one per scene")


def _cull_shortlist():
    from lumora.agent.tools import run_tool
    from lumora.ai.cull import build_shortlist_request

    cat = _cull_catalog()
    run_tool("cull_group", {"folder": str(cat.folder)})
    return build_shortlist_request(type(cat)(cat.folder), 1)


def _blemishes():
    import tempfile
    from pathlib import Path

    from lumora.ai.blemishes import build_blemishes_request
    from lumora.ai.session import EditSession
    from lumora.core.io import write_tiff16
    from lumora.masks.portrait import Face
    from tests.synthetic import portrait_scene

    img, truth = portrait_scene(480, 480, blemishes=6, pores=0.04, mole=True)
    src = Path(tempfile.mkdtemp()) / "face.tif"
    write_tiff16(img, src)
    s = EditSession.open(src)
    s._faces = [Face.from_landmarks(truth["landmarks"])]
    return build_blemishes_request(s, prompt="keep the mole")


EXAMPLES = {
    "blemishes": _blemishes,
    "grading": _grading, "edit": _edit, "meteor_review": _meteor_review,
    "meteor_composite": _meteor_composite, "hdr": _hdr, "frame_blend": _frame_blend,
    "focus": _focus, "film_grain": _film_areas, "film_look": _film_look,
    "sky_join": _sky_join,
    "night_sets": _night_sets,
    "astro_stack": _astro, "milky_way": _milky_way, "background": _background,
    "emission_nebulae": _emission, "star_trails": _star_trails,
    "panorama": _panorama, "timelapse": _timelapse, "framing": _framing,
    "defringe": _defringe, "caption": _caption, "review": _review,
    "grouping_review": _grouping, "cull_group": _cull_group, "cull_picks": _cull_shortlist,
}


def test_every_task_has_an_example():
    assert sorted(EXAMPLES) == sorted(list_tasks())


def test_blurred_faces_keep_the_preview_rules(monkeypatch, tmp_path):
    """With faces = "blur" (#137), what goes out is still small JPEGs without metadata."""
    import cv2

    from lumora.ai.privacy import outgoing
    from lumora.masks import portrait

    monkeypatch.setenv("LUMORA_FACES", "blur")
    monkeypatch.setattr(portrait, "yunet_path", lambda: tmp_path)
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path, min_score=0.7: [
        portrait.Face((0.3, 0.3, 0.3, 0.3), {})])
    req = EXAMPLES["edit"]()
    _, images = get_task("edit").message(req)
    sent = outgoing(images)
    assert sent and all(a != b for a, b in zip(sent, images, strict=True))
    for im in sent:
        assert im[:2] == b"\xff\xd8" and b"Exif" not in im
        assert max(cv2.imdecode(np.frombuffer(im, np.uint8), 1).shape) <= 1024


@pytest.fixture(scope="module", params=sorted(EXAMPLES))
def example(request):
    return get_task(request.param), EXAMPLES[request.param]()


def _dims(jpeg: bytes):
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img is not None, "not a decodable image"
    return img.shape[:2]


def test_message_is_text_plus_small_jpegs(example):
    task, req = example
    text, images = task.message(req)
    assert text.strip() and task.system().strip()
    for im in images:
        assert im[:2] == b"\xff\xd8", "previews are JPEG"
        assert b"Exif" not in im[:64], "previews carry no EXIF"
        assert max(_dims(im)) <= MAX_PREVIEW_SIDE


def test_schema_is_json(example):
    task, _ = example
    schema = task.schema()
    assert json.loads(json.dumps(schema)) == schema and schema.get("type") == "object"


def test_fallback_is_a_valid_answer(example):
    task, req = example
    out = task.fallback(req)
    again = task.parse(req, out.model_dump_json())
    assert again.model_dump() == out.model_dump()


def test_external_round_trip(example, tmp_path):
    from lumora.ai import external

    task, req = example
    d = external.prepare(task, req, tmp_path)
    t2, req2, _ = external.load(d)
    assert t2.name == task.name
    assert t2.dump(req2)[0] == task.dump(req)[0]
    assert t2.dump(req2)[1] == task.dump(req)[1]
    info = external.describe(d)
    # the folder shows exactly what a built-in provider sees; what else `load` needs stays aside
    shown = [Path(p).read_bytes() for p in info["images"]]
    assert info["task"] == task.name and shown == task.message(req)[1]


def test_any_vlm_can_answer_with_one_repair_round(example):
    from lumora.ai.providers.scripted import ScriptedVLM
    from lumora.ai.task import run_task

    task, req = example
    good = task.fallback(req).model_dump_json()
    vlm = ScriptedVLM(["not json at all", "```json\n" + good + "\n```"])
    res = run_task(task, req, [vlm])
    assert res.provider == "scripted-vlm"
    assert res.output.model_dump() == task.fallback(req).model_dump()
    first, second = vlm.calls
    assert len(first[1][0]["images"]) == len(task.message(req)[1])
    assert "could not be used" in second[1][-1]["text"]
