"""Token budget of the AI loop (#70): what a model has to read, per tool call and per journey.

Calls go through `lumora.agent.mcp_server.call`, exactly what an MCP client receives. Text is
counted as chars / 3.5 and every inline image as width * height / 750 (Claude's image token
estimate), so the numbers track what an agent pays without calling a model.

The `today` tests pin the current cost (regression guard: nothing may get more expensive).
The `target` tests are the budgets of #72/#74 and stay strict-xfail until those land.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from tests.e2e.conftest import plan_answer, write_dng

pytestmark = pytest.mark.e2e
pytest.importorskip("mcp")

CHARS_PER_TOKEN = 3.5
PIXELS_PER_TOKEN = 750


@dataclass
class Call:
    tool: str
    text_tokens: int
    image_tokens: int
    images: list[bytes] = field(repr=False)

    @property
    def tokens(self) -> int:
        return self.text_tokens + self.image_tokens


@dataclass
class Meter:
    calls: list[Call] = field(default_factory=list)

    def __post_init__(self) -> None:
        from lumora.agent.mcp_server import forget_shown_images

        forget_shown_images()  # each Meter is a new conversation

    def __call__(self, tool: str, args: dict) -> dict:
        from PIL import Image

        from lumora.agent.mcp_server import call

        content = call(tool, args)
        text = "".join(c.text for c in content if c.type == "text")
        images = [base64.b64decode(c.data) for c in content if c.type == "image"]
        px = sum(np.prod(Image.open(io.BytesIO(b)).size) for b in images)
        self.calls.append(Call(tool, round(len(text) / CHARS_PER_TOKEN),
                               round(px / PIXELS_PER_TOKEN), images))
        return json.loads(content[0].text)

    @property
    def total(self) -> int:
        return sum(c.tokens for c in self.calls)

    def report(self) -> str:
        rows = [f"{c.tool:16s} text {c.text_tokens:6d}  images {len(c.images)} "
                f"{c.image_tokens:5d}" for c in self.calls]
        return "\n".join(rows + [f"total {self.total}"])


@pytest.fixture
def big_photo(tmp_path):
    """A 3:2 synthetic RAW large enough that previews come out at their real size."""
    from tests.synthetic import gradient_sky_scene

    d = tmp_path / "shoot"
    d.mkdir()
    return write_dng(d / "photo.dng", gradient_sky_scene(1024, 1536, 0))


def grade_three_turns(photo) -> Meter:
    """Base grade, then two prompted turns: the most common single-photo journey."""
    m = Meter()
    req = m("prepare_edit", {"input_path": str(photo)})["request"]
    m("submit_edit", {"request": req, "plan": plan_answer({"tone": {"contrast": 0.2}})})
    for prompt, delta in (("warmer", {"color": {"temperature_shift": 0.1}}),
                          ("darker sky", {"tone": {"highlights": -0.2}})):
        req = m("prepare_edit", {"input_path": str(photo), "prompt": prompt})["request"]
        m("submit_edit", {"request": req, "plan": plan_answer(delta)})
    print(m.report())
    return m


# ---- today: regression guard ------------------------------------------------------------

def test_today_grade_three_turns_does_not_grow(big_photo):
    m = grade_three_turns(big_photo)
    assert m.total <= 6_000, m.report()  # ~24 k on cb78acc, 6.3 k with #71, 5.3 k with #72


# ---- targets (#70) ----------------------------------------------------------------------

def test_prepare_edit_text_is_small(big_photo):
    m = Meter()
    m("prepare_edit", {"input_path": str(big_photo)})
    assert m.calls[0].text_tokens <= 1_500, m.report()


def test_task_spec_is_fetched_once_by_spec_id(big_photo):
    """#71: prepare returns only a spec_id; get_task_spec returns the full spec for that id."""
    m = Meter()
    d = m("prepare_edit", {"input_path": str(big_photo)})
    assert "instructions" not in d and "schema" not in d
    spec = m("get_task_spec", {"task": d["task"]})
    assert spec["spec_id"] == d["spec_id"]
    req = Path(d["request"])
    assert spec["instructions"] == (req / "instructions.md").read_text(encoding="utf-8")
    assert spec["schema"] == json.loads((req / "schema.json").read_text(encoding="utf-8"))
    full = m("prepare_edit", {"input_path": str(big_photo), "include_spec": True})
    assert full["instructions"] == spec["instructions"] and full["spec_id"] == d["spec_id"]


def test_no_image_is_sent_twice(big_photo):
    m = grade_three_turns(big_photo)
    seen: set[bytes] = set()
    for c in m.calls:
        for b in c.images:
            assert b not in seen, f"{c.tool} resent an image\n{m.report()}"
            seen.add(b)


def test_navigation_sends_no_image(big_photo):
    m = grade_three_turns(big_photo)
    m("edit_checkout", {"input_path": str(big_photo), "node": "n1"})
    m("undo_edit", {"input_path": str(big_photo)})
    assert all(not c.images for c in m.calls[-2:]), m.report()


def test_grade_three_turns_budget(big_photo):
    m = grade_three_turns(big_photo)
    assert m.total <= 8_000, m.report()


def test_images_all_resends_and_paths_stay_in_text(big_photo):
    """#72: images="all" restores inline images; skipped images stay listed as paths."""
    m = Meter()
    first = m("prepare_edit", {"input_path": str(big_photo)})
    again = m("prepare_edit", {"input_path": str(big_photo)})
    assert m.calls[0].images and not m.calls[1].images, m.report()
    assert again["unchanged_images"] == again["images"] and first["images"]
    m("prepare_edit", {"input_path": str(big_photo), "images": "all"})
    assert len(m.calls[2].images) == len(first["images"]), m.report()


# ---- smaller images (#72) ---------------------------------------------------------------

def test_grade_three_turns_image_budget(big_photo):
    """The first prepare shows the photo at 1024 px; each submit shows the new state at
    512 px; the next prepare's image is that same file, so it is not sent again."""
    m = grade_three_turns(big_photo)
    assert sum(c.image_tokens for c in m.calls) <= 2_000, m.report()
    assert len(m.calls[0].images) == 1 and not m.calls[2].images and not m.calls[4].images


def test_crop_preview(big_photo):
    from PIL import Image

    m = Meter()
    m("prepare_edit", {"input_path": str(big_photo)})
    m("edit_preview", {"input_path": str(big_photo), "crop": [0.5, 0.0, 0.5, 0.25],
                       "max_side": 512})
    w, h = Image.open(io.BytesIO(m.calls[-1].images[0])).size
    assert max(w, h) <= 512 and abs(w / h - (0.5 * 1536) / (0.25 * 1024)) < 0.05
    bad = m("edit_preview", {"input_path": str(big_photo), "crop": [0.8, 0.0, 0.5, 0.5]})
    assert bad["rejected"] and "\n" not in bad["reason"] and "0..1" in bad["reason"]


def test_batch_grade_budget(tmp_path):
    from lumora.core.io import write_linear_tiff
    from tests.synthetic import detail_scene

    img = detail_scene()
    answer = plan_answer({"tone": {"contrast": .15}})
    one = write_linear_tiff(img * .7, tmp_path / "single.tif")
    single = Meter()
    req = single("prepare_edit", {"input_path": str(one), "prompt": "cool"})
    single("submit_edit", {"request": req["request"], "plan": answer})

    files = [str(write_linear_tiff(x * (.6 + .04 * i), tmp_path / f"{j}-{i}.tif"))
             for j, x in enumerate([img, np.flip(img, 0)]) for i in range(6)]
    batch = Meter()
    start = batch("edit_batch", {"files": files, "prompt": "cool"})
    assert len(start["requests"]) == 2
    answers = [{"request": r["request"], "answer": answer} for r in start["requests"]]
    result = batch("edit_batch", {"files": files, "answers": answers})
    assert len(result["photos"]) == 12
    assert len(batch.calls[-1].images) == 1
    print(single.report(), batch.report(), sep="\n")
    assert batch.total <= 2 * single.total + batch.calls[-1].image_tokens
