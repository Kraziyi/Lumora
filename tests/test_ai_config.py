"""Model configuration, taste memory and the remaining session tools."""

from __future__ import annotations

import json

import cv2
import pytest
from typer.testing import CliRunner

from lumora.ai import external
from lumora.ai.config import load_config
from lumora.ai.providers import ProviderError, build_chain, describe_chain, register_provider
from lumora.ai.providers.base import ModelProvider
from lumora.ai.session import EditSession, read_taste, record_tool_result
from lumora.core.config import ConfigError, user_config_path
from lumora.core.io import write_preview
from tests.synthetic import gradient_sky_scene


class FakeProvider(ModelProvider):
    def __init__(self, model=None, remote=False, fail=False, **opts):
        if fail:
            raise ProviderError("fake: cannot start")
        self.name = f"fake:{model}"
        self.remote = remote
        self.opts = opts


register_provider("fake", lambda **kw: FakeProvider(**kw))


@pytest.fixture
def user_config(monkeypatch, tmp_path):
    p = tmp_path / "user" / "config.toml"
    p.parent.mkdir()
    monkeypatch.setenv("LUMORA_CONFIG", str(p))
    return p


@pytest.fixture
def photo(tmp_path):
    img = cv2.resize(gradient_sky_scene() * 0.4, (300, 200), interpolation=cv2.INTER_LINEAR)
    (tmp_path / "shoot").mkdir()
    return write_preview(img, tmp_path / "shoot" / "a.png")


def test_chain_and_options_come_from_the_config(user_config, tmp_path, monkeypatch):
    user_config.write_text('[ai]\nchain = ["fake:a", "fake:b"]\n'
                           '[ai.providers.fake]\ntimeout = 9\n')
    chain = build_chain()
    assert [p.name for p in chain] == ["fake:a", "fake:b"]
    assert chain[0].opts == {"timeout": 9}
    proj = tmp_path / "shoot"
    (proj / ".lumora").mkdir(parents=True)
    (proj / ".lumora" / "config.toml").write_text('[ai]\nchain = ["fake:local"]\n'
                                                  '[ai.providers.fake]\neffort = "low"\n')
    cfg = load_config(proj)
    assert cfg.chain == ["fake:local"] and cfg.options_for("fake") == {
        "timeout": 9, "effort": "low"}
    monkeypatch.setenv("LUMORA_GRADER", "fake:env")
    assert load_config(proj).chain == ["fake:env"]  # the environment wins


def test_allow_remote_false_keeps_previews_local(user_config):
    user_config.write_text('[ai]\nchain = ["fake:near", "fake:far"]\nallow_remote = false\n'
                           '[ai.providers.fake]\nremote = true\n')
    assert build_chain() == []
    d = describe_chain()
    assert d["allow_remote"] is False
    assert [r["ok"] for r in d["chain"]] == [False, False, True]
    assert "allow_remote = false" in d["chain"][0]["error"]
    assert d["chain"][-1]["provider"] == "rule"


def test_bad_configs_are_reported(user_config):
    user_config.write_text('[ai]\nchain = ["fake:x"]\n[ai.providers.fake]\napi_key = "sk-1"\n')
    with pytest.raises(ConfigError, match="environment variables"):
        load_config()
    user_config.write_text("[ai\nchain = 3")
    with pytest.raises(ConfigError):
        load_config()
    user_config.write_text('[ai]\nchian = ["fake:x"]\n')
    with pytest.raises(ConfigError, match="chian"):
        load_config()
    user_config.write_text('[ai]\nchain = ["fake:x", "nope"]\n'
                           '[ai.providers.fake]\nfail = true\n')
    errors = [c[1] for c in build_chain()]
    assert "cannot start" in errors[0] and "unknown provider" in errors[1]


def test_cli_config_init_and_show(user_config):
    from lumora.cli import app

    run = CliRunner()
    r = run.invoke(app, ["ai", "config", "--init"])
    assert r.exit_code == 0 and user_config.exists()
    assert run.invoke(app, ["ai", "config", "--init"]).exit_code == 1  # never overwrites
    r = run.invoke(app, ["ai", "config"])
    d = json.loads(r.output)
    assert d["user_config"] == str(user_config) and d["sources"] == [str(user_config)]
    assert d["chain"] == [{"provider": "rule", "ok": True, "remote": False,
                           "note": "always last"}]


def test_default_user_config_location(monkeypatch):
    monkeypatch.delenv("LUMORA_CONFIG")
    assert user_config_path().parts[-2:] == ("lumora", "config.toml")


def test_headless_turns_use_the_folder_config_and_record_attempts(photo, user_config):
    user_config.write_text('[ai]\nchain = ["fake:x"]\n')  # FakeProvider supports no task
    s = EditSession.open(photo)
    res = s.run("warmer", previews=False)
    assert res["nodes"][-1]["by"] == "rule"
    assert s.node().extra["attempts"][-1]["provider"] == "rule"


def test_ratings_become_folder_taste_seen_by_other_photos(photo, tmp_path):
    s = EditSession.open(photo)
    d = s.submit(s.prepare("cold"), {"intent": "cold clear blue hour",
                                     "scene": {"genre": "blue_hour"}}, previews=False)
    s.rate(d["head"], good=True, note="exactly this")
    s.rate(d["head"])  # no verdict, no note: nothing to remember
    notes = read_taste(photo.parent)
    assert notes.count("\n") == 1
    assert 'liked "cold clear blue hour" (blue_hour): exactly this [a.png]' in notes
    other = write_preview(cv2.imread(str(photo))[..., ::-1] / 255.0, photo.parent / "b.png")
    msg = external.describe(EditSession.open(other).prepare("match a.png"))["message"]
    assert "exactly this" in msg


def test_taste_cli_and_tool(photo):
    from lumora.agent.tools import REGISTRY
    from lumora.cli import app

    r = CliRunner().invoke(app, ["ai", "taste", str(photo.parent), "--add",
                                 "skies never purple"])
    assert "skies never purple [by hand]" in r.output
    out = REGISTRY["taste_notes"]({"folder": str(photo.parent), "add": "keep snow white"})
    assert out["notes"].splitlines()[-1].endswith("keep snow white [by hand]")


def test_tool_results_become_merge_nodes(photo):
    n = record_tool_result(photo, {"tool": "merge_hdr", "decided_by": "claude-chat",
                                   "inputs": ["a.tif", "b.tif"], "outputs": [str(photo)]})
    s = EditSession.open(photo)
    assert s.node(n.id).kind == "merge" and s.node(n.id).by == "claude-chat"
    assert s.node(n.id).extra["inputs"] == ["a.tif", "b.tif"]
    assert "merge claude-chat" in s.tree_text()


def test_preview_render_and_config_tools(photo, tmp_path):
    from lumora.agent.tools import REGISTRY

    s = EditSession.open(photo)
    s.tweak({"tone.contrast": 0.2})
    p = REGISTRY["edit_preview"]({"input_path": str(photo), "max_side": 128})
    assert p["node"] == "n1" and cv2.imread(p["images"][0]).shape[:2] == (85, 128)
    assert REGISTRY["edit_preview"]({"input_path": str(photo), "node": "n9"})["rejected"]
    out = REGISTRY["edit_render"]({"input_path": str(photo), "node": "n0",
                                   "output_path": str(tmp_path / "o.jpg")})
    assert cv2.imread(out["output"]).shape[:2] == (200, 300)
    assert REGISTRY["ai_config"]({})["chain"][-1]["provider"] == "rule"


def test_each_task_can_have_its_own_model_or_chain(user_config):
    """#75: classification and checks can use a cheaper model than grading."""
    user_config.write_text(
        '[ai]\nchain = ["fake:big", "claude", "openai-compat:qwen@http://localhost:1/v1"]\n'
        '[ai.tasks.meteor_review]\nmodel = "haiku"\n'
        '[ai.tasks.framing]\nmodel = "small"\n'
        '[ai.tasks.edit]\nchain = ["fake:grader"]\n')
    cfg = load_config()
    assert cfg.chain_for("meteor_review") == [
        "fake:big", "claude:claude-haiku-5-5", "openai-compat:qwen@http://localhost:1/v1"]
    assert cfg.chain_for("framing") == [
        "fake:small", "claude:small", "openai-compat:small@http://localhost:1/v1"]
    assert cfg.chain_for("edit") == ["fake:grader"]
    assert cfg.chain_for("astro_stack") == cfg.chain_for(None) == cfg.chain
    assert [p.name for p in build_chain(task="framing")][0] == "fake:small"
    assert [p.name for p in build_chain(task="edit")] == ["fake:grader"]
    # an explicit chain is used as given
    assert [p.name for p in build_chain("fake:x", task="edit")] == ["fake:x"]
    assert describe_chain()["tasks"]["edit"] == ["fake:grader"]


class BusyProvider(FakeProvider):
    """Takes every task and always fails, so its attempt is recorded."""

    def supports(self, task) -> bool:
        return True

    def run(self, task, req):
        raise ProviderError("busy")


register_provider("busy", lambda **kw: BusyProvider(**kw))


def test_headless_grading_asks_the_edit_task_model(photo, user_config):
    user_config.write_text('[ai]\nchain = ["busy:big"]\n[ai.tasks.edit]\nmodel = "cheap"\n')
    res = EditSession.open(photo).run("warmer", previews=False)
    assert [a["provider"] for a in res["attempts"]] == ["fake:cheap", "rule"]


def test_unknown_task_options_are_reported(user_config):
    user_config.write_text('[ai.tasks.edit]\nmodle = "haiku"\n')
    with pytest.raises(ConfigError):
        load_config()
