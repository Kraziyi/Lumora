"""The pictures of a state: previews, comparisons, close-ups and the exported file.

`Views` is the part of `EditSession` that renders. It changes nothing in the edit: the
parameters are the truth, and the pictures are made from them and kept beside the session.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from lumora.core.frames import downscale, encode_jpeg
from lumora.core.params import (
    EditParams,
    EffectsParams,
    GeometryParams,
    HealSpot,
    RetouchParams,
)

PREVIEW_SIDE = 1024
CHECK_SIDE = 512  # "did the change land?" preview after a submitted turn (#72)
KEPT_MASKS = ("eyes", "brows", "lips", "teeth", "hair")  # what the skin steps must not touch


def check_view(disp: np.ndarray, view: str, face_px: float,
                skin: np.ndarray | None = None) -> np.ndarray:
    """A retoucher's helper view of a display-referred close-up (#153): "light" is CIELAB
    lightness as grey; "uneven" lifts what differs from the wide surroundings 4x and leaves
    out pores, so blotches and hard shadow edges stand out and even skin is flat grey. With
    a `skin` mask only skin is compared with skin, and the rest of the picture is grey."""
    import cv2

    from lumora.core.color import rgb_to_lab, srgb_to_work
    from lumora.core.image import srgb_to_linear

    light = rgb_to_lab(srgb_to_work(srgb_to_linear(np.clip(disp, 0, 1))))[..., 0] / 100
    if view == "uneven":
        light = light.astype(np.float32)
        on = np.ones_like(light) if skin is None else (skin > 0.9).astype(np.float32)

        def blur(sigma: float) -> np.ndarray:
            return cv2.GaussianBlur(light * on, (0, 0), sigma) / np.maximum(
                cv2.GaussianBlur(on, (0, 0), sigma), 1e-3)

        light = 0.5 + 4 * on * (blur(max(0.8, face_px / 100)) - blur(max(4.0, face_px / 8)))
    return np.repeat(np.clip(light, 0, 1)[..., None], 3, axis=2).astype(np.float32)



def mask_view(disp: np.ndarray, skin: np.ndarray | None,
               kept: list[np.ndarray | None]) -> np.ndarray:
    """The picture in grey with the skin mask in red, and in blue the features and hair
    outside it. Hair the skin mask takes in stays red: the skin steps would blur it."""
    grey = np.repeat(disp.mean(axis=2, keepdims=True), 3, axis=2)
    none = np.zeros(disp.shape[:2], np.float32)
    red = none if skin is None else np.clip(skin, 0, 1)
    blue = np.clip(np.max([none, *(m for m in kept if m is not None)], axis=0), 0, 1) * (1 - red)
    for m, colour in ((red, (1.0, 0.15, 0.1)), (blue, (0.1, 0.35, 1.0))):
        grey = grey + (0.4 * m)[..., None] * (np.array(colour, np.float32) - grey)
    return grey.astype(np.float32)



def side_by_side(images: list[np.ndarray], gap: int = 8) -> np.ndarray:
    h = max(im.shape[0] for im in images)
    padded = [np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)), constant_values=1.0)
              for im in images]
    sep = np.ones((h, gap, 3), np.float32)
    parts: list[np.ndarray] = []
    for i, im in enumerate(padded):
        parts += ([sep] if i else []) + [im]
    return np.concatenate(parts, axis=1)


class Views:
    """Rendering for `EditSession`, which brings the photo, its masks and the states."""

    def display(self, params: EditParams, max_side: int) -> np.ndarray:
        """sRGB display values of `params` on this photo."""
        from lumora.core.io import to_display

        return to_display(self.render_small(params, max_side)).astype(np.float32)

    def rendered(self, node_id: str | None = None, max_side: int = PREVIEW_SIDE) -> np.ndarray:
        """A state at a reduced size, in the linear working space."""
        return self.render_small(self.node(node_id).params, max_side)

    def render_small(self, params: EditParams, max_side: int) -> np.ndarray:
        from lumora.single.render import render

        fr = self.frame()
        small = downscale(np.asarray(fr.data, np.float32), max_side)
        return render(small, params, masks=self.masks_for(params), meta=fr.exif)

    def write_picture(self, display: np.ndarray, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encode_jpeg(display, 90))
        return path

    def preview(self, node_id: str | None = None, max_side: int = PREVIEW_SIDE) -> Path:
        """sRGB JPEG preview of a state (cached; params are the truth, images are derived)."""
        self.ensure_root()
        n = self.node(node_id)
        p = self.dir_for(self.image) / "nodes" / n.id / f"preview_{max_side}.jpg"
        if not p.exists():
            self.write_picture(self.display(n.params, max_side), p)
        return p

    def _for_crops(self, params: EditParams) -> tuple[np.ndarray, dict[str, np.ndarray],
                                                      EditParams]:
        """(photo, masks, params) to cut enlarged looks from and render each by itself.

        What `params` place by the photo's own coordinates (heals, rebuilt skin, the outline
        of a hand, gradients and brushes of local edits) is applied or drawn here, on the
        whole photo; read against a crop it would land somewhere else. The photo is at full
        size with the lens applied, the masks have its size, framing and vignette are left
        out."""
        import cv2

        from lumora.masks.render import rasterize_shape
        from lumora.masks.spec import (
            BrushMask,
            LinearGradientMask,
            MaskSpec,
            NamedMask,
            RadialGradientMask,
        )
        from lumora.single.lens import apply_lens, warp_mask_for_lens, without_optics
        from lumora.single.render import repair_source

        lens = params.lens
        masks = self.cut_masks(params, self.masks_for(params) or {})
        data = apply_lens(repair_source(np.asarray(self.frame().data, np.float32), params,
                                        masks), lens)
        h, w = data.shape[:2]
        masks = {k: m if m.shape[:2] == (h, w) else cv2.resize(m, (w, h)) for k, m in (
            (k, warp_mask_for_lens(np.asarray(m, np.float32), lens)) for k, m in masks.items())}
        local = []
        for la in params.local:
            if isinstance(la.mask, MaskSpec):
                parts = []
                for c in la.mask.components:
                    if isinstance(c.shape, LinearGradientMask | RadialGradientMask | BrushMask):
                        name = f"_drawn_{len(masks)}"
                        masks[name] = rasterize_shape(c.shape, data)
                        c = c.model_copy(update={"shape": NamedMask(name=name)})
                    parts.append(c)
                la = la.model_copy(update={"mask": la.mask.model_copy(
                    update={"components": parts})})
            local.append(la)
        return data, masks, params.model_copy(update={
            "heal": [], "scripted": [], "local": local, "geometry": GeometryParams(),
            "effects": EffectsParams(), "lens": without_optics(lens),
            "deblur": type(params.deblur)(), "ground": type(params.ground)(),
            "retouch": params.retouch.model_copy(update={"skin_rebuild": [], "not_face": [],
                                                        "keep_marks": []})})

    def cut_masks(self, params: EditParams, masks: dict[str, np.ndarray]
                   ) -> dict[str, np.ndarray]:
        """`masks` as the retouch of `params` uses them, in the photo's own frame."""
        if not masks:
            return masks
        from lumora.masks.portrait import without_marks, without_not_face

        if params.retouch.not_face:
            masks = without_not_face(np.asarray(self.frame().data, np.float32), masks,
                                     params.retouch.not_face)
        return without_marks(masks, params.retouch.keep_marks)

    def preview_crop(self, node_id: str | None, crop: tuple[float, float, float, float],
                     max_side: int = PREVIEW_SIDE) -> Path:
        """sRGB JPEG of one region of a state, (x, y, w, h) in 0..1 of the source frame,
        at up to max_side (no more than the source's own detail)."""
        x, y, w, h = (float(v) for v in crop)
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w and 0 < h
                and x + w <= 1 + 1e-9 and y + h <= 1 + 1e-9):
            raise ValueError(f"crop {list(crop)} must lie within 0..1 (x, y, w, h)")
        from lumora.core.io import to_display
        from lumora.single.film import photo_scale
        from lumora.single.render import render

        self.ensure_root()
        n = self.node(node_id)
        key = "_".join(f"{v:.4f}" for v in (x, y, w, h))
        p = self.dir_for(self.image) / "nodes" / n.id / f"crop2_{key}_{max_side}.jpg"
        if not p.exists():
            fr = self.frame()
            data, masks, params = self._for_crops(n.params)
            hh, ww = data.shape[:2]
            y0, x0 = int(round(y * hh)), int(round(x * ww))
            y1 = max(y0 + 1, int(round((y + h) * hh)))
            x1 = max(x0 + 1, int(round((x + w) * ww)))
            part = downscale(np.ascontiguousarray(data[y0:y1, x0:x1]), max_side)
            masks = {k: np.ascontiguousarray(v[y0:y1, x0:x1]) for k, v in masks.items()}
            params = params.model_copy(update={
                "lens": params.lens.model_copy(update={"defringe_mask": None}),
                "effects": n.params.effects.model_copy(update={"vignette": 0.0})})
            with photo_scale(max(hh, ww) * max(part.shape) / max(y1 - y0, x1 - x0)):
                shown = to_display(render(part, params, masks=masks, meta=fr.exif))
            self.write_picture(shown.astype(np.float32), p)
        return p

    def compare(self, a: str, b: str | None = None, max_side: int = PREVIEW_SIDE) -> Path:
        """Side-by-side image of state `a` (left) and `b` (right; default: a's parent)."""
        self.ensure_root()
        na = self.node(a)
        b = b or na.parent or na.id
        p = self.dir_for(self.image) / "compare" / f"{b}_vs_{na.id}_{max_side}.jpg"
        if not p.exists():
            imgs = [self.display(self.node(x).params, max_side) for x in (b, na.id)]
            self.write_picture(side_by_side(imgs), p)
        return p

    def closeups(self, node_id: str | None = None, max_side: int = 768,
                 mark: bool = False, view: str = "color") -> list[Path]:
        """sRGB close-ups of each face in a state (default HEAD), at up to `max_side` px.

        For checking skin, eyes and blemishes at a resolution the whole-frame preview does
        not have. The state is rendered on the face's region of the source (geometry and
        vignette left out); `mark` circles every heal spot (blemishes found, the AI's and
        the photographer's) so they can be checked. `view` "light" shows lightness only
        and "uneven" exaggerates patches and shadows in it (`check_view`); "masks" shows
        what the skin steps would touch and what they leave (`mask_view`), on the state
        without its retouching.
        """
        import cv2

        from lumora.core.io import to_display
        from lumora.single.film import photo_scale
        from lumora.single.lens import warp_mask_for_lens
        from lumora.single.render import render

        self.ensure_root()
        n = self.node(node_id)
        faces = self.faces()
        if not faces:
            return []
        h, w = self.frame().data.shape[:2]
        used = self.cut_masks(n.params, self.masks()) if view != "color" else {}

        def region(name: str, box: tuple[slice, slice], size) -> np.ndarray | None:
            if name not in used:
                return None
            m = warp_mask_for_lens(np.asarray(used[name], np.float32), n.params.lens)
            return cv2.resize(cv2.resize(m, (w, h))[box], size, interpolation=cv2.INTER_AREA)

        ready = None  # the whole photo, prepared once and only when a look is missing
        out = []
        for i, f in enumerate(faces):
            bx, by, bw, bh = f.box
            side = max(bw * w, bh * h) * 1.5
            cx, cy = (bx + bw / 2) * w, (by + bh / 2) * h
            x0, x1 = int(max(0, cx - side / 2)), int(min(w, cx + side / 2))
            y0, y1 = int(max(0, cy - side / 2)), int(min(h, cy + side / 2))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            p = self.dir_for(self.image) / "nodes" / n.id / (
                f"face{i}_v2_{max_side}"
                f"{'' if view == 'color' else '_' + view}{'_marked' if mark else ''}.jpg")
            # masks can change under a state (segment_object), so that view is never reused
            if view == "masks" or not p.exists():
                if ready is None:
                    shown = n.params if view != "masks" else n.params.model_copy(update={
                        "heal": [], "retouch": RetouchParams()})
                    ready = self._for_crops(shown)
                healed, masks, params = ready
                box = np.s_[y0:y1, x0:x1]
                crop, sub = healed[box], {k: v[box] for k, v in masks.items()}
                s = min(1.0, max_side / max(x1 - x0, y1 - y0))
                if s < 1:
                    size = (max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s)))
                    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
                    sub = {k: cv2.resize(v, size, interpolation=cv2.INTER_AREA)
                           for k, v in sub.items()}
                with photo_scale(max(h, w) * s):
                    disp = to_display(render(crop, params, masks=sub, meta=self.frame().exif)
                                      ).astype(np.float32)
                size = disp.shape[1::-1]
                if view == "masks":
                    disp = mask_view(disp, region("skin", box, size),
                                      [region(k, box, size) for k in KEPT_MASKS])
                elif view != "color":
                    disp = check_view(disp, view, bw * w * s, region("skin", box, size))
                if mark:
                    disp = np.ascontiguousarray(disp)
                    colours = {"blemish": (1.0, 0.85, 0.0), "ai": (0.0, 0.9, 1.0)}
                    for hs in n.params.heal:
                        r = max(3, int(round(hs.radius * w * s * 1.6)))
                        c = colours.get(hs.by, (1.0, 0.2, 0.8))
                        pts = [(int(round((x * w - x0) * s)), int(round((y * h - y0) * s)))
                               for x, y in hs.points]
                        for a in pts:
                            cv2.circle(disp, a, r, c, 1, cv2.LINE_AA)
                        for a, b in zip(pts, pts[1:], strict=False):
                            cv2.line(disp, a, b, c, 1, cv2.LINE_AA)
                self.write_picture(disp, p)
            out.append(p)
        return out

    def heal_closeups(self, node_id: str | None = None, tile: int = 320,
                      per_sheet: int = 24) -> tuple[list[Path], list[dict[str, Any]]]:
        """Sheets of every heal spot of a state, enlarged: before and after side by side,
        numbered, each about 5 heal radii across, rendered with the state's own retouching.

        yi (2026-12-22): a heal read as a flat skin-coloured disc that the whole-face view
        hid; every change is to be looked at closely. Returns the sheets (`per_sheet` spots
        each; none without spots) and the numbered spots (x, y, by) so a bad one can go into
        retouch.heal_skip or be dropped from heal."""
        import cv2

        from lumora.core.io import to_display
        from lumora.single.film import photo_scale
        from lumora.single.render import render

        self.ensure_root()
        n = self.node(node_id)
        spots = list(n.params.heal)
        if not spots:
            return [], []
        pages = [self.dir_for(self.image) / "nodes" / n.id / f"heals_v2_{tile}_{k + 1}.jpg"
                 for k in range(-(-len(spots) // per_sheet))]
        listed = [{"n": i + 1, "x": round(hs.points[0][0], 4), "y": round(hs.points[0][1], 4),
                   "by": hs.by} for i, hs in enumerate(spots)]
        if all(p.exists() for p in pages):
            return pages, listed
        fr = self.frame()
        healed, masks, params = self._for_crops(n.params)
        plain = self._for_crops(n.params.model_copy(update={"heal": []}))[0]
        h, w = plain.shape[:2]
        tiles = []
        for i, hs in enumerate(spots):
            xs = [x * w for x, _ in hs.points]
            ys = [y * h for _, y in hs.points]
            half = max(12.0, 2.5 * hs.radius * w * 1.2,
                       (max(xs) - min(xs)) / 2 + 2 * hs.radius * w,
                       (max(ys) - min(ys)) / 2 + 2 * hs.radius * w)
            cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
            x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
            y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
            pair = []
            for img in (plain, healed):
                sub = {k: v[y0:y1, x0:x1] for k, v in masks.items()}
                with photo_scale(max(h, w)):
                    d = to_display(render(img[y0:y1, x0:x1], params, masks=sub,
                                          meta=fr.exif)).astype(np.float32)
                pair.append(cv2.resize(d, (tile, tile), interpolation=cv2.INTER_CUBIC))
            t = np.ascontiguousarray(np.concatenate([pair[0], np.ones((tile, 2, 3),
                                                     np.float32), pair[1]], 1))
            t8 = np.ascontiguousarray((np.clip(t, 0, 1) * 255).astype(np.uint8))
            cv2.putText(t8, str(i + 1), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 0), 2, cv2.LINE_AA)
            tiles.append(t8.astype(np.float32) / 255)
        cols = 3
        blank = np.zeros_like(tiles[0])
        for k, p in enumerate(pages):
            part = tiles[k * per_sheet:(k + 1) * per_sheet]
            rows = [np.concatenate((part[j:j + cols] + [blank] * cols)[:cols], 1)
                    for j in range(0, len(part), cols)]
            self.write_picture(np.concatenate(rows, 0), p)
        return pages, listed

    def spot_sheets(self, node_id: str | None, spots: list[HealSpot], tile: int, columns: int,
                    per_sheet: int) -> list[bytes]:
        """JPEG sheets of `spots` before they are healed: each enlarged, numbered from 1 and
        ringed, on the state without its heals and skin steps, so that every mark shows as the
        photo has it."""
        import cv2

        from lumora.core.io import to_display
        from lumora.single.film import photo_scale
        from lumora.single.render import render

        if not spots:
            return []
        p = self.node(node_id).params
        data, masks, params = self._for_crops(p.model_copy(update={
            "heal": [hs for hs in p.heal if hs.by not in ("blemish", "ai")],
            "retouch": RetouchParams()}))
        h, w = data.shape[:2]
        tiles = []
        for i, hs in enumerate(spots):
            x, y, r = hs.points[0][0] * w, hs.points[0][1] * h, hs.radius * w
            half = min(max(12.0, 5 * r), h / 2, w / 2)
            x0 = int(np.clip(x - half, 0, w - 2 * half))
            y0 = int(np.clip(y - half, 0, h - 2 * half))
            box = np.s_[y0:y0 + int(2 * half), x0:x0 + int(2 * half)]
            with photo_scale(max(h, w)):
                d = to_display(render(data[box], params, masks={k: v[box] for k, v in
                                                                masks.items()},
                                      meta=self.frame().exif))
            k = tile / d.shape[0]
            d = cv2.resize(d.astype(np.float32), (tile, tile), interpolation=(
                cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA))
            t = np.ascontiguousarray((np.clip(d, 0, 1) * 255).astype(np.uint8))
            at = (int(round((x - x0) * k)), int(round((y - y0) * k)))
            cv2.circle(t, at, max(6, int(round(2.2 * r * k))), (255, 255, 0), 1, cv2.LINE_AA)
            for colour, width in (((0, 0, 0), 3), ((255, 255, 0), 1)):
                cv2.putText(t, str(i + 1), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour,
                            width, cv2.LINE_AA)
            tiles.append(t.astype(np.float32) / 255)
        out = []
        for k in range(0, len(tiles), per_sheet):
            part = tiles[k:k + per_sheet]
            cols = min(columns, len(part))
            rows = [np.concatenate((part[j:j + cols] + [np.zeros_like(tiles[0])] * cols)[:cols],
                                   1) for j in range(0, len(part), cols)]
            out.append(encode_jpeg(np.concatenate(rows, 0), 90))
        return out

    def contact_sheet(self, node_ids: list[str], max_side: int = 512) -> Path:
        p = self.dir_for(self.image) / "compare" / ("sheet_" + "_".join(node_ids) + ".jpg")
        if not p.exists():
            self.write_picture(side_by_side(
                [self.display(self.node(i).params, max_side) for i in node_ids]), p)
        return p

    def render(self, out: Path | str, node_id: str | None = None,
               max_side: int | None = None, quality: int = 95,
               strip_gps: bool | None = None, *, device=None) -> Path:
        from lumora.core.export import ExportOptions

        opts = ExportOptions(max_side=max_side, quality=quality, strip_gps=strip_gps)
        return Path(self.export(out, node_id, opts, device=device)["output"])

    def export(self, out: Path | str, node_id: str | None = None, opts=None, *, config=None,
               device=None) -> dict[str, Any]:
        """Write a state as a file (`lumora.core.export.ExportOptions`), with the caption the
        user confirmed. Changes nothing in the session."""
        from lumora.single.pipeline import export_file

        params = self.node(node_id).params if (node_id or self.state.head) else EditParams()
        return export_file(self.image, params, out, opts, masks=self.masks_for(params),
                           config=config, device=device, old_area=self.state.old_raw_area,
                           **self._words())

    def export_layers(self, out: Path | str, node_id: str | None = None, opts=None, *,
                      regions: list[str] | None = None, device=None) -> dict[str, Any]:
        """Write a state as a layered 16-bit PSD; regions: names of masks to cut it into."""
        from lumora.single.pipeline import export_layers

        params = self.node(node_id).params if (node_id or self.state.head) else EditParams()
        chosen = {}
        for name in dict.fromkeys(regions or []):
            if name not in self.masks():
                raise ValueError(f"no mask {name!r}; there are: "
                                 + ", ".join(sorted(self.masks())))
            chosen[name] = self.masks()[name]
        return export_layers(self.image, params, out, opts, masks=self.masks_for(params),
                             regions=chosen, device=device,
                             old_area=self.state.old_raw_area, **self._words())

    def _words(self) -> dict[str, Any]:
        """The confirmed caption, and words that only help to spot a sensitive place."""
        sug = self.state.caption_suggestion or {}
        return {"caption": self.state.caption,
                "private_words": [sug.get("title", ""), sug.get("caption", ""),
                                  *sug.get("keywords", [])]}

