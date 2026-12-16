"""Token budget of the AI loop (#70): what a model has to read, per tool call and per journey.

Calls go through `lumora.agent.mcp_server.call`, exactly what an MCP client receives. Text is
counted as chars / 3.5 and every inline image as width * height / 750 (Claude's image token
estimate), so the numbers track what an agent pays without calling a model.

The `today` tests pin the current cost (regression guard: nothing may get more expensive).
The `target` tests are the budgets of #71/#72/#74 and stay strict-xfail until those land.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field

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
    assert m.total <= 26_000, m.report()  # measured ~24 k on cb78acc


# ---- targets (#70) ----------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="#71: instructions + schema are resent on every prepare")
def test_prepare_edit_text_is_small(big_photo):
    m = Meter()
    m("prepare_edit", {"input_path": str(big_photo)})
    assert m.calls[0].text_tokens <= 1_500, m.report()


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


@pytest.mark.xfail(strict=True, reason="#71 + #72: grade in 3 turns should cost <= 8 k tokens")
def test_grade_three_turns_budget(big_photo):
    m = grade_three_turns(big_photo)
    assert m.total <= 8_000, m.report()


# ---- image budget (#72) -----------------------------------------------------------------

def test_grade_three_turns_image_budget(big_photo):
    m = grade_three_turns(big_photo)
    assert sum(c.image_tokens for c in m.calls) <= 2_000, m.report()
    # the first prepare shows the photo; later prepares show nothing new
    assert len(m.calls[0].images) == 1 and not m.calls[2].images and not m.calls[4].images


def test_images_all_returns_everything(big_photo):
    m = Meter()
    req = m("prepare_edit", {"input_path": str(big_photo), "images": "all"})["request"]
    res = m("submit_edit", {"request": req, "images": "all",
                            "plan": plan_answer({"tone": {"contrast": 0.2}})})
    req2 = m("prepare_edit", {"input_path": str(big_photo), "images": "all"})
    assert len(m.calls[1].images) == len(res["nodes"]) and len(req2["images"]) == 2
    assert len(m.calls[2].images) == 2  # current state and starting point, as before
    none = m("prepare_edit", {"input_path": str(big_photo), "images": "none"})
    assert none["images"] == [] and not m.calls[-1].images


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
