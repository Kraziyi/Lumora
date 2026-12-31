"""Faces in previews (issue #137): send, blur or keep on this machine."""

import json

import cv2
import numpy as np
import pytest

from lumora.ai import external, privacy
from lumora.ai.framing import FRAMING_TASK, build_framing_request
from lumora.ai.providers.scripted import ScriptedVLM
from lumora.ai.task import run_task
from lumora.masks import portrait
from lumora.masks.portrait import Face
from tests.synthetic import portrait_scene

ANSWER = json.dumps({"rotate_deg": None, "crop": None, "reason": "ok"})
BOX = (0.3, 0.2, 0.4, 0.5)


@pytest.fixture
def face(monkeypatch, tmp_path):
    """The detector is there and sees one face at BOX in every picture."""
    monkeypatch.setenv("LUMORA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("LUMORA_CONFIG", str(tmp_path / "config.toml"))
    portrait.yunet_path().parent.mkdir(parents=True)
    portrait.yunet_path().touch()
    monkeypatch.setattr(portrait, "_detect_yunet",
                        lambda bgr, path, min_score=0.7: [Face(BOX, {}, 0.9, "model")])


def _policy(tmp_path, value):
    (tmp_path / "config.toml").write_text(f'[privacy]\nfaces = "{value}"\n', encoding="utf-8")


def _request():
    img, _ = portrait_scene(256, 256)
    rng = np.random.default_rng(0)
    img = img * rng.uniform(0.4, 1.6, (*img.shape[:2], 1))
    return build_framing_request(img.astype(np.float32))


def _grey(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), 0).astype(np.float64)


def _ssim(a, b):
    m = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)  # noqa: E731
    va, vb, vab = m(a * a) - m(a) ** 2, m(b * b) - m(b) ** 2, m(a * b) - m(a) * m(b)
    c1, c2 = 6.5, 58.5
    return float((((2 * m(a) * m(b) + c1) * (2 * vab + c2))
                  / ((m(a) ** 2 + m(b) ** 2 + c1) * (va + vb + c2))).mean())


def _inside(a, grow=0.0):
    h, w = a.shape
    x, y, bw, bh = BOX
    m = np.zeros(a.shape, bool)
    m[int((y - grow * bh) * h):int((y + (1 + grow) * bh) * h) + 1,
      int((x - grow * bw) * w):int((x + (1 + grow) * bw) * w) + 1] = True
    return m


def test_blur_hides_the_face_and_only_the_face(face, tmp_path):
    _policy(tmp_path, "blur")
    req = _request()
    d = external.prepare(FRAMING_TASK, req, tmp_path / "r")
    for sent, own in zip(sorted(d.glob("image_*.jpg")), req.thumbnails, strict=True):
        a, b = _grey(sent.read_bytes()), _grey(own)
        h, w = a.shape
        x, y, bw, bh = BOX
        at = np.s_[int(y * h):int((y + bh) * h), int(x * w):int((x + bw) * w)]
        assert _ssim(a[at], b[at]) < 0.3
        out = ~cv2.dilate(_inside(a, 0.25).astype(np.uint8), np.ones((17, 17))).astype(bool)
        assert np.abs(a - b)[out].mean() < 2.5


def test_remote_models_get_the_blurred_picture_local_ones_the_real_one(face, tmp_path):
    _policy(tmp_path, "blur")
    req = _request()
    for remote in (True, False):
        vlm = ScriptedVLM([ANSWER])
        vlm.remote = remote
        run_task(FRAMING_TASK, req, [vlm])
        sent = vlm.calls[0][1][0]["images"]
        assert (sent != list(req.thumbnails)) == remote


def test_local_only_never_asks_a_remote_model(face, tmp_path):
    _policy(tmp_path, "local-only")
    req = _request()
    far, near = ScriptedVLM([ANSWER]), ScriptedVLM([ANSWER])
    far.remote = True
    res = run_task(FRAMING_TASK, req, [far])
    assert not far.calls and res.provider == "rule"
    assert "local-only" in res.attempts[0].error
    assert run_task(FRAMING_TASK, req, [far, near]).provider == near.name
    with pytest.raises(privacy.PrivacyError, match="local-only"):
        external.prepare(FRAMING_TASK, req, tmp_path / "r")
    assert not list(tmp_path.glob("r/*"))


def test_pictures_without_faces_go_out_untouched(face, tmp_path, monkeypatch):
    monkeypatch.setattr(portrait, "_detect_yunet", lambda bgr, path, min_score=0.7: [])
    for policy in ("blur", "local-only"):
        _policy(tmp_path, policy)
        req = _request()
        assert privacy.outgoing(req.thumbnails) == list(req.thumbnails)


@pytest.mark.parametrize("policy", ["blur", "local-only"])
def test_without_the_detector_nothing_is_sent(face, tmp_path, monkeypatch, policy):
    _policy(tmp_path, policy)
    portrait.yunet_path().unlink()

    def offline():
        raise OSError("no network")

    monkeypatch.setattr(portrait, "_download_yunet", offline)
    vlm = ScriptedVLM([ANSWER])
    vlm.remote = True
    res = run_task(FRAMING_TASK, _request(), [vlm])
    assert not vlm.calls and "nothing was sent" in res.attempts[0].error


def test_the_option_is_mentioned_once(face, tmp_path):
    first = external.describe(external.prepare(FRAMING_TASK, _request(), tmp_path / "r"))
    again = external.describe(external.prepare(FRAMING_TASK, _request(), tmp_path / "r"))
    assert "[privacy]" in first["privacy_note"] and "privacy_note" not in again


def test_settings(face, tmp_path, monkeypatch):
    from lumora.core.config import ConfigError

    assert privacy.face_policy() == "send"
    _policy(tmp_path, "blur")
    assert privacy.face_policy() == "blur"
    monkeypatch.setenv("LUMORA_FACES", "local-only")
    assert privacy.face_policy() == "local-only"
    monkeypatch.setenv("LUMORA_FACES", "hide")
    with pytest.raises(ConfigError, match="local-only"):
        privacy.face_policy()


def test_mcp_replies_follow_the_setting(face, tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import base64

    from lumora.agent import mcp_server
    from lumora.agent.tools import REGISTRY

    jpeg = _request().thumbnails[0]
    (tmp_path / "p.jpg").write_bytes(jpeg)
    monkeypatch.setitem(REGISTRY, "ai_config", lambda args: {"images": [str(tmp_path / "p.jpg")]})
    _policy(tmp_path, "blur")
    reply = mcp_server.call("ai_config", {"images": "all"})
    assert base64.b64decode(reply[1].data) != jpeg
    assert (tmp_path / "p.jpg").read_bytes() == jpeg  # the person's file stays
    _policy(tmp_path, "local-only")
    reply = mcp_server.call("ai_config", {"images": "all"})
    assert len(reply) == 1 and "local-only" in reply[0].text
