"""Layered 16-bit PSD files for finishing in Photoshop (issue #13): named layers with masks and
groups, the colour profile, and the flattened picture that other apps show."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAX_SIDE = 30_000  # of the PSD format
MAX_BYTES = 2_000_000_000


@dataclass
class PsdLayer:
    """pixels: linear working-space H x W x 3, placed at (top, left) of the picture.
    mask: H x W in 0..1, white = visible. group: name of the folder it goes into; layers of
    one group must follow each other."""

    name: str
    pixels: np.ndarray
    mask: np.ndarray | None = None
    top: int = 0
    left: int = 0
    visible: bool = True
    group: str | None = None


def write_layered_psd(layers: Iterable[PsdLayer], path: Path | str, merged: np.ndarray, *,
                      space: str = "srgb", source: Path | str | None = None,
                      strip_gps: bool = False, credit: Any = None) -> Path:
    """Write `layers` (bottom first) to a 16-bit PSD; a generator is consumed one layer at a
    time, so only one is held as float. merged: the flattened picture, for apps
    that do not read layers. Needs `lumora[psd]`."""
    try:
        from psd_tools import PSDImage
        from psd_tools.api.layers import Group, PixelLayer
        from psd_tools.constants import Resource, Tag
        from psd_tools.psd.image_resources import ImageResource
        from psd_tools.psd.layer_and_mask import LayerInfoBlock
        from psd_tools.psd.tagged_blocks import TaggedBlocks
    except ImportError as e:
        raise RuntimeError("layered files need psd-tools: pip install 'lumora[psd]'") from e
    from lumora.core.io import _credit_meta, _source_meta, encode_display
    from lumora.core.metadata import exif_tiff, space_icc, xmp_packet

    path = Path(path)
    h, w = merged.shape[:2]
    if max(h, w) > MAX_SIDE:
        raise ValueError(f"a PSD side can be at most {MAX_SIDE} pixels; set max_side")
    size = 6 * h * w
    psd = PSDImage.new(mode="RGB", size=(w, h), depth=16)
    # Photoshop keeps the layers of a 16-bit file in an `Lr16` block, not in the section that
    # 8-bit files use; psd-tools writes them wherever the document already has them.
    section = psd._record.layer_and_mask_information
    section.tagged_blocks = TaggedBlocks()
    section.tagged_blocks.set_data(Tag.LAYER_16)
    assert isinstance(section.tagged_blocks.get_data(Tag.LAYER_16), LayerInfoBlock)
    groups: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # notes of psd-tools about its own API
        for x in layers:
            size += x.pixels.shape[0] * x.pixels.shape[1] * (8 if x.mask is None else 10)
            if size > MAX_BYTES:
                raise ValueError("too large: a PSD holds at most 2 GB; set max_side or leave "
                                 "out some layers")
            parent = psd
            if x.group:
                parent = groups.get(x.group) or groups.setdefault(
                    x.group, _new_group(Group, psd, x.group))
            layer = PixelLayer.fromarray(encode_display(x.pixels, np.uint16, space=space), parent,
                                         x.name, top=x.top, left=x.left)
            if x.mask is not None:
                layer.create_mask_from_array(np.clip(x.mask, 0, 1).astype(np.float32),
                                             top=x.top, left=x.left)
            layer.visible = x.visible

        flat = encode_display(merged, np.uint16, space=space)
        record = psd._record
        record.image_data.set_data([flat[..., c].astype(">u2").tobytes() for c in range(3)],
                                   record.header)
        meta, gps = _source_meta(source, strip_gps)
        blocks = {Resource.ICC_PROFILE: space_icc(space),
                  Resource.EXIF_DATA_1: exif_tiff(_credit_meta(meta, credit), gps)}
        if credit:
            blocks[Resource.XMP_METADATA] = xmp_packet(credit)
        for key, data in blocks.items():
            psd.image_resources[key] = ImageResource(key=key, data=data)
        # not psd.save(): that would flatten the layers itself, slowly and a little off
        with open(path, "wb") as fh:
            record.write(fh)
    return path


def _new_group(cls, psd, name: str):
    group = cls.new(psd, name)
    if group not in list(psd):  # older psd-tools do not attach it themselves
        psd.append(group)
    return group
