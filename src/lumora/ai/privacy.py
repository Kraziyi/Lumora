"""Faces in the pictures an AI gets to see (issue #137).

    [privacy]                 # user config file, or $LUMORA_FACES
    faces = "send"            # send (default) | blur | local-only

- send: previews go out as they are.
- blur: every face is blurred beyond recognition in the pictures that leave Lumora: requests to
  remote providers, request folders for an outside AI and images returned over MCP. Numbers and
  the person's own files are not changed.
- local-only: a picture with a face goes only to a provider on this machine; remote providers
  are skipped (the rules decide) and request folders are refused.

Both settings need the face detector and fetch it (230 KB). When it cannot be had, nothing is
sent: a missing detector must not look like a picture without faces.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Sequence
from typing import Literal, get_args

import cv2
import numpy as np

from lumora.ai.task import TaskError

Faces = Literal["send", "blur", "local-only"]
FACES_ENV = "LUMORA_FACES"
MIN_SCORE = 0.5  # lower than for editing: a blurred lamp does less harm than a missed face
SEARCH_SIDE = 1280  # small pictures are enlarged to this to find small faces
GROW = 0.25  # around the detected box: hair line, ears and chin
NOTE = ('This photo shows a face, and previews go to the AI as they are. To change that, set '
        'faces = "blur" or "local-only" under [privacy] in the config file (said once).')


class PrivacyError(TaskError):
    """The privacy setting forbids sending this picture."""


def face_policy() -> Faces:
    """The setting in force: $LUMORA_FACES, then the user's config file, then "send"."""
    from lumora.core.config import ConfigError, user_config_path

    value = os.environ.get(FACES_ENV, "").strip().lower()
    path = user_config_path()
    if not value and path.is_file():
        try:
            section = tomllib.loads(path.read_text(encoding="utf-8")).get("privacy", {})
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path}: {e}") from e
        unknown = sorted(set(section) - {"faces"})
        if unknown:
            raise ConfigError(f"{path}: [privacy] has no option {', '.join(unknown)}")
        value = str(section.get("faces", ""))
    value = value or "send"
    if value not in get_args(Faces):
        raise ConfigError(f"privacy.faces = {value!r}: use {', '.join(get_args(Faces))}")
    return value  # type: ignore[return-value]


def _decode(jpeg: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def _boxes(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Face boxes with their margin, x0 y0 x1 y1 in pixels."""
    from lumora.masks import portrait

    path = portrait.yunet_path()
    if not path.exists():
        try:
            path = portrait._download_yunet()
        except (OSError, RuntimeError) as e:
            raise PrivacyError(
                "privacy.faces needs the face detector, which could not be downloaded "
                f"({e}); nothing was sent") from e
    h, w = bgr.shape[:2]
    s = min(2.0, max(1.0, SEARCH_SIDE / max(h, w)))
    big = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR) if s > 1 else bgr
    out = []
    for f in portrait._detect_yunet(big, path, MIN_SCORE):
        x, y, bw, bh = f.box
        out.append((max(0, int((x - GROW * bw) * w)), max(0, int((y - GROW * bh) * h)),
                    min(w, int(np.ceil((x + (1 + GROW) * bw) * w))),
                    min(h, int(np.ceil((y + (1 + GROW) * bh) * h)))))
    return [b for b in out if b[2] - b[0] > 1 and b[3] - b[1] > 1]


def has_face(jpeg: bytes) -> bool:
    img = _decode(jpeg)
    return img is not None and bool(_boxes(img))


def blur_faces(jpeg: bytes) -> bytes:
    """The picture with its faces blurred; the same bytes when there is none."""
    img = _decode(jpeg)
    boxes = _boxes(img) if img is not None else []
    if not boxes:
        return jpeg
    for x0, y0, x1, y1 in boxes:
        part = img[y0:y1, x0:x1]
        # three by three patches carry colour and light, not features
        tiny = cv2.resize(part, (3, 3), interpolation=cv2.INTER_AREA)
        img[y0:y1, x0:x1] = cv2.resize(tiny, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise PrivacyError("a preview with faces could not be blurred; nothing was sent")
    return enc.tobytes()


def outgoing(images: Sequence[bytes]) -> list[bytes]:
    """`images` as they may leave Lumora. Raises PrivacyError when they may not."""
    policy = face_policy()
    if policy == "send" or not images:
        return list(images)
    if policy == "blur":
        return [blur_faces(i) for i in images]
    if any(has_face(i) for i in images):
        raise PrivacyError('the picture shows a face and privacy.faces = "local-only": it is '
                           "not given to a model outside this machine")
    return list(images)


def note_once(images: Sequence[bytes]) -> str | None:
    """The hint about this setting, the first time a face goes out unblurred. Uses the
    detector only when it is already there."""
    from lumora.masks import portrait

    mark = portrait._cache_dir() / "face-privacy-note-shown"
    if face_policy() != "send" or mark.exists() or not portrait.yunet_path().exists():
        return None
    if not any(has_face(i) for i in images):
        return None
    try:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
    except OSError:
        pass  # said again next time
    return NOTE
