"""Image budget (issue #72): which previews a photo's session has already returned.

Images are the second-largest cost of the AI loop, and in MCP every inlined image stays in
the agent's context for the rest of the conversation. Tools that return images take an
`images` policy:

- "auto" (default): only what the AI has not seen. An image already returned in this
  session (same state, or the same bytes) comes back as {"unchanged_image": path,
  "shown_as": "n3@512"} instead.
- "all": everything, as before.
- "none": no images; paths only.

The record is `.lumora/sessions/<photo>/shown.json`: [{node, side, sha, path}].
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

ImagePolicy = Literal["auto", "none", "all"]
CHECK_SIDE = 512  # the size of the "did the change land?" preview after submit_edit


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class ShownLog:
    def __init__(self, session_dir: Path):
        self.path = Path(session_dir) / "shown.json"
        try:
            self.items: list[dict[str, Any]] = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.items = []

    def find(self, node: str | None = None, sha: str | None = None) -> dict[str, Any] | None:
        for it in self.items:
            if (node is not None and it["node"] == node) or (sha is not None
                                                            and it["sha"] == sha):
                return it
        return None

    def record(self, path: Path, node: str | None, side: int | None) -> None:
        sha = _sha(path)
        if not self.find(sha=sha):
            self.items.append({"node": node, "side": side, "sha": sha, "path": str(path)})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.items, indent=1), encoding="utf-8")


def pick(session_dir: Path, offered: list[tuple[Path, str | None, int | None, bool]],
         policy: ImagePolicy) -> dict[str, Any]:
    """Images to inline from `offered` = [(path, node, side, wanted_in_auto)].

    Returns {"images": [...], "unchanged_images": [{unchanged_image, shown_as}]} (the
    second only when something was left out because it was shown before) and records
    what is returned."""
    log = ShownLog(session_dir)
    images: list[str] = []
    unchanged: list[dict[str, str]] = []
    for path, node, side, wanted in offered:
        if policy == "none":
            continue
        if policy == "auto":
            if not wanted:
                continue
            seen = log.find(node=node) if node is not None else None
            seen = seen or log.find(sha=_sha(path))
            if seen:
                unchanged.append({"unchanged_image": str(path),
                                  "shown_as": f"{seen['node']}@{seen['side']}"})
                continue
        images.append(str(path))
        log.record(path, node, side)
    log.save()
    out: dict[str, Any] = {"images": images}
    if unchanged:
        out["unchanged_images"] = unchanged
    return out
