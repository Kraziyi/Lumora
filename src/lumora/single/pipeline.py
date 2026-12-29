"""File-level helpers around the renderer: load, render, write."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lumora.core.export import (
    MAX_JPEG_SIDE,
    Credit,
    ExportConfig,
    ExportOptions,
    clean_keywords,
    finish,
    gps_decision,
    load_export_config,
)
from lumora.core.io import write_preview, write_tiff16
from lumora.core.metadata import read_gps, read_note
from lumora.core.params import EditParams
from lumora.core.raw import load
from lumora.single.lut import bake, write_cube
from lumora.single.render import render, render_global_color


def render_file(src: Path | str, params: EditParams, dst: Path | str,
                masks: dict[str, np.ndarray] | None = None,
                max_side: int | None = None, auto: bool = False, quality: int = 95,
                strip_gps: bool | None = None, *, device=None) -> Path:
    """`export_file` with the usual options; returns the file."""
    opts = ExportOptions(max_side=max_side, quality=quality, strip_gps=strip_gps)
    return Path(export_file(src, params, dst, opts, masks=masks, auto=auto,
                            device=device)["output"])


def _load_sized(src: Path, max_side: int | None, old_area: bool = False):
    frame = load(src, old_area=old_area)
    img = frame.data
    if max_side:
        h, w = img.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return frame, img


def _relit(params: EditParams) -> str:
    """Names what was done to the light: some competitions restrict it (issue #125)."""
    done = sorted(params.light.model_dump(exclude_defaults=True).keys()
                  & {"sculpt", "haze", "rays", "glow"})
    return f"Light reshaped: {', '.join(done)}" if done else ""


def _credit(src: Path, params: EditParams, opts: ExportOptions, config: ExportConfig,
            caption: dict[str, Any] | None, private_words: list[str] | None
            ) -> tuple[Credit, bool, str | None]:
    """What to write about the photo, whether to leave its position out, and why."""
    cap = caption or {}
    notes = [*read_note(src).split("; "), _relit(params),
             f"Enlarged {opts.upscale}x (Lanczos)" if opts.upscale > 1 else ""]
    credit = Credit(title=cap.get("title", ""), caption=cap.get("caption", ""),
                    keywords=clean_keywords(cap.get("keywords", [])), author=config.author,
                    copyright=config.copyright, contact=config.contact,
                    note="; ".join(dict.fromkeys(n for n in notes if n)))
    strip, why = gps_decision(
        read_gps(src), opts.strip_gps,
        [credit.title, credit.caption, *credit.keywords, *(private_words or [])], config)
    return credit, strip, why


def export_layers(src: Path | str, params: EditParams, dst: Path | str,
                  opts: ExportOptions | None = None, *,
                  masks: dict[str, np.ndarray] | None = None,
                  regions: dict[str, np.ndarray] | None = None,
                  caption: dict[str, Any] | None = None, private_words: list[str] | None = None,
                  config: ExportConfig | None = None, device=None,
                  old_area: bool = False) -> dict[str, Any]:
    """The edit as a layered 16-bit PSD (lumora.single.layers), with the same colour space,
    size, credit, position and `old_area` rules as `export_file`."""
    from lumora.core.psd import PsdLayer, write_layered_psd
    from lumora.single.layers import edit_layers

    opts = opts or ExportOptions()
    src, dst = Path(src), Path(dst)
    if dst.suffix.lower() != ".psd":
        raise ValueError("layers need a .psd output")
    if src.resolve() == dst.resolve():
        raise ValueError("refusing to overwrite the source image")
    config = load_export_config(src.parent) if config is None else config
    frame, img = _load_sized(src, opts.max_side, old_area)
    final = render(img, params, masks=masks, meta=frame.exif, device=device)
    credit, strip, why = _credit(src, params, opts, config, caption, private_words)
    names: list[dict[str, Any]] = []

    def noted(layers: Iterable[PsdLayer]) -> Iterator[PsdLayer]:
        for x in layers:
            names.append({"name": x.name, "group": x.group, "visible": x.visible})
            yield x

    dst.parent.mkdir(parents=True, exist_ok=True)
    write_layered_psd(noted(edit_layers(img, params, final, masks=masks, meta=frame.exif,
                                        regions=regions, device=device)),
                      dst, final, space=opts.color_space, source=src, strip_gps=strip,
                      credit=credit)
    return {"output": str(dst), "size": [final.shape[1], final.shape[0]],
            "color_space": opts.color_space, "layers": names, **({"notes": [why]} if why else {})}


def export_file(src: Path | str, params: EditParams, dst: Path | str,
                opts: ExportOptions | None = None, *,
                masks: dict[str, np.ndarray] | None = None, auto: bool = False,
                caption: dict[str, Any] | None = None, private_words: list[str] | None = None,
                config: ExportConfig | None = None, device=None,
                old_area: bool = False) -> dict[str, Any]:
    """Load, render and write an export: .tif = 16-bit, .jpg/.png = 8-bit, with the profile of
    its colour space, the source's capture metadata, `caption` (title, caption, keywords the
    user confirmed) and the author and copyright from the config. auto=True fills tone fields
    the params leave at 0 with per-image values from `auto_tone`.

    private_words: more text to look for sensitive places in; never written.
    old_area: the RAW crop an edit from before 2026-12-29 was made on (`lumora.core.raw`).
    Returns {"output", "size", "color_space", ...} and "notes" on anything decided here.
    """
    opts = opts or ExportOptions()
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("refusing to overwrite the source image")
    jpeg = dst.suffix.lower() in (".jpg", ".jpeg")
    if opts.hdr and not jpeg:
        raise ValueError("hdr writes a gain map into a JPEG; use a .jpg output")
    config = load_export_config(src.parent) if config is None else config
    frame, img = _load_sized(src, opts.max_side, old_area)
    if auto:
        from lumora.single.grading import auto_tone, merge_auto_tone

        params = merge_auto_tone(params, auto_tone(img))
    out = render(img, params, masks=masks, meta=frame.exif, device=device)
    notes: list[str] = []
    stops = None
    if opts.hdr:
        from lumora.core import gainmap

        stops = gainmap.limit_to_highlights(
            gainmap.highlight_stops(img, params, frame.exif), out)
        if float(np.percentile(stops, 99.9)) < gainmap.MIN_STOPS:
            stops = None
            notes.append("no brighter highlights in this file (a RAW or merged HDR has them); "
                         "written as a normal JPEG")
    out = finish(out, opts)
    if jpeg and max(out.shape[:2]) > MAX_JPEG_SIDE:
        raise ValueError(f"a JPEG side can be at most {MAX_JPEG_SIDE} pixels; use .tif")

    credit, strip, why = _credit(src, params, opts, config, caption, private_words)
    if why:
        notes.append(why)
    dst.parent.mkdir(parents=True, exist_ok=True)
    kw: dict[str, Any] = {"source": src, "strip_gps": strip, "space": opts.color_space,
                          "credit": credit}
    if dst.suffix.lower() in (".tif", ".tiff"):
        write_tiff16(out, dst, **kw)
    else:
        write_preview(out, dst, max_side=max(out.shape[:2]), quality=opts.quality, icc=True,
                      stops=stops, **kw)
    res: dict[str, Any] = {"output": str(dst), "size": [out.shape[1], out.shape[0]],
                           "color_space": opts.color_space}
    if opts.upscale > 1:
        res["upscaled"] = opts.upscale
    if opts.hdr:
        res["hdr"] = stops is not None
    if notes:
        res["notes"] = notes
    return res


def bake_look(params: EditParams, dst: Path | str, size: int = 33) -> Path:
    lut = bake(lambda x: render_global_color(x, params), size)
    return write_cube(lut, dst, title="Lumora look")
