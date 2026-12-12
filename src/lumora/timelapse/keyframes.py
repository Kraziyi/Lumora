"""AI keyframe grading propagated to every frame.

The AI (or user prompt) edits a few keyframes; parameters are interpolated in between.
A prompt like "make the last third bluer" edits the keyframes that fall in that range.
"""

from __future__ import annotations

from dataclasses import dataclass

from lumora.core.params import EditParams


@dataclass
class Keyframe:
    index: int
    params: EditParams


def pick_keyframes(n_frames: int, every: int = 60) -> list[int]:
    idx = list(range(0, n_frames, every))
    if idx[-1] != n_frames - 1:
        idx.append(n_frames - 1)
    return idx


def propagate(keys: list[Keyframe], n_frames: int) -> list[EditParams]:
    if not keys:
        return [EditParams() for _ in range(n_frames)]
    keys = sorted(keys, key=lambda k: k.index)
    out: list[EditParams] = []
    for i in range(n_frames):
        if i <= keys[0].index:
            out.append(keys[0].params)
            continue
        if i >= keys[-1].index:
            out.append(keys[-1].params)
            continue
        for a, b in zip(keys, keys[1:], strict=False):
            if a.index <= i <= b.index:
                t = (i - a.index) / max(b.index - a.index, 1)
                out.append(a.params.lerp(b.params, t))
                break
    return out
