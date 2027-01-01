"""Edit sessions: a tree of states a person and an AI build together, one turn at a time.

Every state is an immutable `Node` holding complete `EditParams` (or, for multi-image
results, the merge record) plus who made it and why. `head` is the state the person is
looking at; new turns, manual tweaks and strength changes add children to it. Undo, redo and
checkout only move `head`, so nothing is ever lost and any state can be continued from.

    s = EditSession.open("IMG_001.ARW")
    req = s.prepare(prompt="cooler, Nordic winter")        # bound to the head node
    ... an AI reads the request folder and writes an answer (lumora.answer/2) ...
    s.submit(req, answer, by="claude-chat")                # new node(s) + previews
    s.tweak({"tone.exposure_ev": "+0.3"})                  # a person's change, auto-locked
    s.prepare(prompt="less purple in the sky", kind="edit")
    s.checkout("n2"); s.prepare(prompt="warmer instead")   # branch from an earlier state

Storage: `<state dir>/sessions/<file name>/session.json` (state dir: `<photo folder>/.lumora`
or a folder under $LUMORA_HOME, see lumora.core.state), previews under
`nodes/<id>/`, request folders under `requests/`. Originals are never touched. A linear
history from `.lumora/edits/<file name>.json` (v1) is migrated on first open.
See docs/ai-core.md.

Where things are:

- `session.py`: `EditSession`: opening, saving, locking, the first state
- `history.py`: the states (`Node`), HEAD, undo, strength, locks, ratings, a person's changes
- `photo.py`: the untouched photo: pixels, masks, faces, birds, the camera's own picture
- `views.py`: every picture of a state, and its export
- `turn.py`: a turn of an AI: the request, its answer, the guards, the measurements
- `repair_checks.py`: what is worked out and checked when a state joins the edit
- `taste.py`: the folder's taste notes
"""

from lumora.ai.session.history import SESSION_VERSION, Node, SessionState
from lumora.ai.session.repair_checks import ground_removed
from lumora.ai.session.session import (
    EditSession,
    SessionBusy,
    record_tool_result,
    session_json,
)
from lumora.ai.session.taste import add_taste, read_taste, taste_path
from lumora.ai.session.views import side_by_side

__all__ = [
    "SESSION_VERSION",
    "EditSession",
    "Node",
    "SessionBusy",
    "SessionState",
    "add_taste",
    "ground_removed",
    "read_taste",
    "record_tool_result",
    "session_json",
    "side_by_side",
    "taste_path",
]
