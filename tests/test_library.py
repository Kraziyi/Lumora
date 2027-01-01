"""Libraries of looks: built-in files, a person's own files beside their config."""

import numpy as np
import pytest

from lumora.agent.tools import run_tool
from lumora.ai.looks import LOOKS
from lumora.ai.portrait_looks import RECIPES
from lumora.core.library import BUILTIN
from lumora.core.params import EditParams
from lumora.multi.filmstrip import EDGES
from lumora.single.film import STOCKS
from lumora.single.render import render

ALL = [STOCKS, LOOKS, RECIPES, EDGES]
OWN = """id = "my-slide"
about = "my own slide film"
zh = "我的反转片"
replaces = ["old-slide"]
matrix = [[1.1, -0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
"""


@pytest.fixture
def own(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMORA_CONFIG", str(tmp_path / "config.toml"))

    def write(lib, name, text):
        lib.user_dir().mkdir(parents=True, exist_ok=True)
        (lib.user_dir() / f"{name}.toml").write_text(text, encoding="utf-8")

    return write


@pytest.mark.parametrize("lib", ALL, ids=lambda x: x.kind)
def test_every_built_in_entry_loads(lib):
    assert len(lib) == len(list((BUILTIN / lib.kind).glob("*.toml"))) > 0
    assert all(e.about and e.zh for e in lib.values())


def test_every_folder_belongs_to_a_library():
    assert {p.name for p in BUILTIN.iterdir()} == {x.kind for x in ALL}


def test_an_own_look_works_everywhere(own):
    img = np.random.default_rng(0).random((16, 16, 3), np.float32)
    assert "my-slide" not in STOCKS
    own(STOCKS, "my-slide", OWN)
    assert run_tool("list_film_stocks", {})["my-slide"] == "my own slide film"
    from lumora.ai.prompts import parameter_guide

    assert "my-slide = my own slide film" in str(parameter_guide())
    new = render(img, EditParams.model_validate({"film": {"stock": "my-slide"}}))
    old = render(img, EditParams.model_validate({"film": {"stock": "old-slide"}}))
    assert np.array_equal(new, old) and not np.array_equal(new, img)


def test_an_own_entry_replaces_the_built_in_one(own):
    own(LOOKS, "violet_gold", 'id = "violet_gold"\nabout = "mine"\n[palette]\n'
                              'warm_hue_deg = 40\ncool_hue_deg = 280\n')
    assert LOOKS["violet_gold"].palette["warm_hue_deg"] == 40
    (LOOKS.user_dir() / "violet_gold.toml").unlink()
    assert LOOKS["violet_gold"].palette["warm_hue_deg"] == 28


@pytest.mark.parametrize(("lib", "text", "why"), [
    (STOCKS, OWN + "toe = 3\n", "toe"),
    (STOCKS, OWN + "speed = 3\n", "speed"),
    (STOCKS, OWN + "curve = 'fujifilm-velvia-50'\n", "give matrix, or curve"),
    (STOCKS, OWN.replace('"my-slide"', '"other"'), "its id is 'other'"),
    (STOCKS, "id = ", "Invalid value"),
    (LOOKS, 'id = "my-slide"\nabout = "x"\n[palette]\nhue = 3\n', "hue"),
    (RECIPES, 'id = "my-slide"\nabout = "x"\n[adjustments.tone]\nglow = 1\n', "tone.glow"),
])
def test_a_broken_own_file_is_named_and_the_rest_works(own, lib, text, why):
    own(lib, "my-slide", text)
    assert len(lib) >= 4 and "my-slide" not in lib
    with pytest.raises(ValueError, match="not loaded") as e:
        lib.find("my-slide")
    assert why in str(e.value) and "my-slide.toml" in str(e.value)


def test_a_wrong_name_gets_the_right_one():
    with pytest.raises(ValueError, match="did you mean 'cool-slide'"):
        STOCKS.find("cool-slid")
