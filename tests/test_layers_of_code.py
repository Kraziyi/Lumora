"""Which part of Lumora may import which: tools that measure and execute know nothing of the
AI that decides, so they can be read, tested and used without it."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src" / "lumora"
# every package that is not named here counts as the lower layer. `ai` may call tools: its
# pipelines run them step by step.
UPPER = {"ai": {"cli"}, "agent": {"cli"}, "cli": set()}
BELOW = {"ai", "agent", "cli"}


def _part(path: Path) -> str:
    return path.relative_to(SRC).parts[0].removesuffix(".py")


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names = [f"{node.module}.{a.name}" for a in node.names]
        for n in names:
            p = n.split(".")
            if p[0] == "lumora" and len(p) > 1:
                yield node.lineno, p[1]


@pytest.mark.parametrize("part", sorted({_part(p) for p in SRC.rglob("*.py")}))
def test_no_import_of_a_layer_above(part):
    forbidden = UPPER.get(part, BELOW)
    bad = [f"{p.relative_to(SRC)}:{line} imports lumora.{to}"
           for p in SRC.rglob("*.py") if _part(p) == part
           for line, to in _imports(p) if to in forbidden]
    assert bad == []


def test_the_edit_session_stays_in_readable_files():
    """One file used to hold all of it (2047 lines); an AI has to read a file to change it."""
    sizes = {p.name: len(p.read_text(encoding="utf-8").splitlines())
             for p in (SRC / "ai" / "session").glob("*.py")}
    assert {"session.py", "history.py", "photo.py", "views.py", "turn.py"} <= set(sizes)
    assert {k: v for k, v in sizes.items() if v > 600} == {}
