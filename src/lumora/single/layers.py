"""An edit as layers for Photoshop (issue #13): the photo before the edit, the global edit, each
local adjustment behind its own mask, and optionally the finished picture cut into regions
(sky, foreground, a person, ...) to work on separately.

With every layer left as it is, the stack shows the finished picture; soft mask edges can
differ by a hair because Photoshop mixes encoded values and the renderer linear ones."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from lumora.core.params import (
    EditParams,
    EffectsParams,
    FilmParams,
    GeometryParams,
    LocalAdjustment,
    ScriptedStep,
)
from lumora.core.psd import PsdLayer
from lumora.single.render import _resolve_mask, render

_ALL = "layers_everything"  # a named mask covering the whole frame


def _placed(mask: np.ndarray, params: EditParams) -> np.ndarray:
    """A mask of the lens-corrected frame, straightened and cropped like the picture."""
    grey = np.repeat(mask[..., None], 3, axis=2).astype(np.float32)
    return np.clip(render(grey, EditParams(geometry=params.geometry), device="cpu")[..., 1], 0, 1)


def _touched(step: ScriptedStep, img: np.ndarray, masks, lens) -> np.ndarray:
    """1 where a scripted step changed the photo, in the lens-corrected frame."""
    from lumora.single.lens import warp_mask_for_lens
    from lumora.single.scripted import apply_scripted

    changed = np.abs(apply_scripted(img, [step], masks) - img).max(axis=2) > 1e-6
    return warp_mask_for_lens(changed.astype(np.float32), lens)


def _name(adj: LocalAdjustment, i: int) -> str:
    if isinstance(adj.mask, str):
        what = adj.mask
    else:
        what = " + ".join(dict.fromkeys(
            getattr(c.shape, "name", None) or c.shape.type.replace("_", " ")
            for c in adj.mask.components)) or "area"
    return f"{i + 1} {'not ' if adj.invert else ''}{what}"


def edit_layers(img: np.ndarray, params: EditParams, final: np.ndarray, *,
                masks: dict[str, np.ndarray] | None = None, meta: dict[str, Any] | None = None,
                regions: dict[str, np.ndarray] | None = None, device=None
                ) -> Iterator[PsdLayer]:
    """Layers of `params` on linear `img`, bottom first. final: the finished picture.
    regions: named masks of the uncorrected frame to cut the finished picture into; they
    would cover the local adjustments, so with those they start hidden."""
    from lumora.single.lens import warp_mask_for_lens

    before = EditParams(base=params.base, lens=params.lens, geometry=params.geometry)
    yield PsdLayer("Before the edit",
                   render(img, before, masks=masks, meta=meta, device=device))

    for i, step in enumerate(params.scripted):
        if step.strength <= 0:
            continue
        # by itself on the repaired photo, so it can be hidden, masked or painted on
        done = params.scripted[:i + 1]
        repaired = before.model_copy(update={
            "heal": params.heal, "ground": params.ground, "deblur": params.deblur,
            "retouch": before.retouch.model_copy(update={
                k: getattr(params.retouch, k) for k in ("skin_rebuild", "not_face",
                                                        "keep_marks")}), "scripted": done})
        yield PsdLayer(f"{step.id} {step.note}".strip(),
                       render(img, repaired, masks=masks, meta=meta, device=device),
                       _placed(_touched(step, img, masks, params.lens), params),
                       group="Scripted steps")

    local = params.local
    yield PsdLayer("Edit", final if not local else render(
        img, params.model_copy(update={"local": []}), masks=masks, meta=meta, device=device))

    if local:
        # what the masks look at: the picture when the local adjustments start
        flat = params.model_copy(update={"local": [], "film": FilmParams(),
                                         "effects": EffectsParams(),
                                         "geometry": GeometryParams()})
        base = render(img, flat, masks=masks, meta=meta, device=device)
        warped = {k: warp_mask_for_lens(v, params.lens) for k, v in (masks or {}).items()}
        everywhere = {**(masks or {}), _ALL: np.ones((8, 8), np.float32)}
        for i, adj in enumerate(local):
            m = _resolve_mask(adj, base, warped)
            if m is None:
                continue
            whole = adj.model_copy(update={"mask": _ALL, "invert": False, "feather_px": 0.0,
                                           "amount": 1.0})
            yield PsdLayer(_name(adj, i), render(
                img, params.model_copy(update={"local": [*local[:i], whole]}),
                masks=everywhere, meta=meta, device=device), _placed(m, params),
                group="Local adjustments")

    for name, m in (regions or {}).items():
        full = _resolve_mask(LocalAdjustment(mask=name), img,
                             {name: warp_mask_for_lens(m, params.lens)})
        if full is not None:
            yield PsdLayer(name.replace("_", " ").capitalize(), final, _placed(full, params),
                           visible=not local, group="Regions")
