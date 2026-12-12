"""Working state next to the photos by default, or under LUMORA_HOME / --state-dir."""

from __future__ import annotations

import json
import os

import cv2
import pytest
from typer.testing import CliRunner

from lumora.ai.session import EditSession, add_taste, read_taste
from lumora.core.io import write_preview
from lumora.core.state import state_dir
from tests.synthetic import gradient_sky_scene


def _photo(folder):
    folder.mkdir(parents=True, exist_ok=True)
    img = cv2.resize(gradient_sky_scene() * 0.4, (150, 100), interpolation=cv2.INTER_AREA)
    return write_preview(img, folder / "a.png")


def test_default_is_next_to_the_photos(tmp_path):
    assert state_dir(tmp_path) == tmp_path.resolve() / ".lumora"
    assert not (tmp_path / ".lumora").exists()  # asking does not create it


def test_lumora_home_keeps_the_photo_folder_untouched(tmp_path, monkeypatch):
    home = tmp_path / "state"
    monkeypatch.setenv("LUMORA_HOME", str(home))
    photo = _photo(tmp_path / "card" / "DCIM")
    s = EditSession.open(photo)
    s.submit(s.prepare("cooler"), {"adjustments": {"color": {"temperature_shift": -0.2}}})
    add_taste(photo.parent, "keep snow white")
    assert sorted(p.name for p in photo.parent.iterdir()) == ["a.png"]  # nothing written
    d = state_dir(photo.parent)
    assert d.parent == home.resolve() / "folders" and d.name.startswith("DCIM-")
    assert (d / "folder.txt").read_text().strip() == str(photo.parent.resolve())
    assert (d / "sessions" / "a.png" / "session.json").exists()
    assert "keep snow white" in read_taste(photo.parent)
    other = _photo(tmp_path / "card2" / "DCIM")  # same folder name, different folder
    assert state_dir(other.parent) != d


def test_folder_config_lives_in_the_state_dir(tmp_path, monkeypatch):
    from lumora.ai.config import load_config

    monkeypatch.setenv("LUMORA_HOME", str(tmp_path / "state"))
    folder = tmp_path / "shoot"
    folder.mkdir()
    cfg = state_dir(folder) / "config.toml"
    cfg.write_text('[ai]\nallow_remote = false\n')
    assert load_config(folder).allow_remote is False


def test_cli_state_dir_option(tmp_path, monkeypatch):
    from lumora.cli import app

    monkeypatch.setenv("LUMORA_HOME", "")  # restored after the test
    photo = _photo(tmp_path / "shoot")
    home = tmp_path / "elsewhere"
    r = CliRunner().invoke(app, ["--state-dir", str(home), "ai", "prepare", str(photo)])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["request"].startswith(str(home.resolve()))
    assert not (photo.parent / ".lumora").exists()
    assert os.environ["LUMORA_HOME"] == str(home.resolve())


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_lumora_home_means_default(tmp_path, monkeypatch, value):
    monkeypatch.setenv("LUMORA_HOME", value)
    assert state_dir(tmp_path) == tmp_path.resolve() / ".lumora"
