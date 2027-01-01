"""The photo under an edit: its pixels, masks, faces, birds and the camera's own picture.

`Photo` is the part of `EditSession` that looks at the untouched photo. Each thing is worked
out once, when it is first asked for, and kept while the session object lives.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lumora.core.frames import downscale
from lumora.core.params import (
    EditParams,
    RetouchParams,
)

MASK_MOST_PCT = 80  # a cut-out thing that fills more of the photo is worth a doubt
CAMERA_SIDE = 512  # the camera's own rendering, kept for "not worse than the camera" checks


class Photo:
    """What `EditSession` knows of the photo itself, before any edit."""

    def __init__(self, image: Path):
        self.image = image
        self._frame = None
        self._camera: np.ndarray | None | bool = False  # False: not looked up yet
        self._level: dict[str, Any] | None = None  # tilt of the photo itself
        self._masks: dict[str, np.ndarray] | None = None
        self._faces: list | None = None
        self._birds: list | None = None
        self._blemish_cache: dict[tuple, Any] = {}

    def frame(self):
        if self._frame is None:
            from lumora.core.raw import load

            self._frame = load(self.image, half_size=True,
                               old_area=self.state.old_raw_area)
        return self._frame

    def masks(self) -> dict[str, np.ndarray]:
        """Named semantic masks and depth of the photo (lumora.masks.semantic), cached."""
        if self._masks is None:
            from lumora.masks.semantic import compute_masks

            ms = compute_masks(self.frame().data, faces=self._faces, birds=self.birds())
            self._masks, self._faces = {**ms.masks, **self._own_masks()}, list(ms.faces or [])
        return self._masks

    def birds(self) -> list:
        """Birds found on the photo, the main one first (empty without the detector's
        weights)."""
        if self._birds is None:
            from lumora.masks.bird import detect_birds

            birds, by = detect_birds(self.frame().data)
            self._birds = birds if by == "model" else []
        return list(self._birds)

    def _own_masks(self) -> dict[str, np.ndarray]:
        """Masks cut out for this photo with `add_mask`; they win over computed ones."""
        import cv2

        h, w = self.frame().data.shape[:2]
        out = {}
        for p in sorted((self.dir_for(self.image) / "masks").glob("*.png")):
            m = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
            if m is not None:
                m = m.astype(np.float32) / 65535
                out[p.stem] = m if m.shape == (h, w) else cv2.resize(m, (w, h))
        return out

    def add_mask(self, name: str, points=(), exclude=(), box=None, remove: bool = False,
                 download: bool = False) -> dict[str, Any]:
        """Cut out what lies under `points` (or in `box`) and keep it as named mask `name`.

        Coordinates are 0..1 of the photo as the current state shows it (straightened and
        cropped); the mask itself belongs to the untouched photo."""

        import cv2

        from lumora.core.frames import thumbnail_jpeg
        from lumora.masks import segment
        from lumora.single.lens import source_points

        if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name):
            raise ValueError(f"mask name {name!r}: use a-z, 0-9 and _, starting with a letter")
        path = self.dir_for(self.image) / "masks" / f"{name}.png"
        if remove:
            if not path.exists():
                raise ValueError(f"no mask {name!r} was cut out for this photo")
            path.unlink()
            self._masks = None
            return {"removed": name}
        if len(points) + len(exclude) > 32:
            raise ValueError("at most 32 points")
        if any(not 0 <= v <= 1 for p in [*points, *exclude, *([box] if box else [])] for v in p):
            raise ValueError("coordinates are 0..1 of the photo")
        if download:
            segment.download()
        if not segment.ready():
            raise ValueError("the segmentation model is not downloaded; call segment_object "
                             "once with models: true to fetch it (41 MB)")
        img = self.frame().data
        h, w = img.shape[:2]
        head = self.node() if self.state.head else None
        geo = head.params.geometry if head else None

        def back(pts):
            return [tuple(np.clip(p, 0, 1).tolist())
                    for p in source_points(np.array(pts, float).reshape(-1, 2), geo, w, h)]

        if box is not None:
            x, y, bw, bh = box
            c = np.array(back([(x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)]))
            box = (*c.min(0).tolist(), *(c.max(0) - c.min(0)).tolist())
        m = segment.segment(img, back(points), back(exclude), box)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", (np.clip(m, 0, 1) * 65535 + 0.5).astype(np.uint16))
        path.write_bytes(buf.tobytes())
        if self._masks is not None:
            self._masks[name] = m
        look = self.dir_for(self.image) / "previews" / f"mask_{name}.jpg"
        look.parent.mkdir(parents=True, exist_ok=True)
        look.write_bytes(thumbnail_jpeg(img * (0.12 + 0.88 * m[..., None]), 768))
        out = {"name": name, "coverage_pct": round(float(m.mean() * 100), 1),
               "use": f"local target '{name}'", "images": [str(look)]}
        if points and out["coverage_pct"] > MASK_MOST_PCT:
            # points on two people came back as everything around them
            out["warnings"] = [f"the mask takes in {out['coverage_pct']:.0f} % of the photo: "
                               "look whether it is the thing you pointed at or what lies "
                               "around it. For several things, one point on each or one "
                               "mask each often works better"]
        return out

    def faces(self) -> list:
        """Faces found on the photo (empty without the face detector's weights)."""
        if self._faces is None:
            from lumora.masks.portrait import detect_faces

            self._faces = list(detect_faces(self.frame().data)[0])
        return list(self._faces)

    def blemishes(self, sensitivity: float, keep_moles: bool = True, body: bool = False,
                  freckles: float = 1.0, mole_heal: Sequence[tuple[float, float]] = ()):
        """Blemishes on the faces (and, with body, the other skin) of the source frame
        (lumora.single.blemish), cached. With keep_moles, the moles at `mole_heal` points
        are healed anyway."""
        from lumora.single import blemish

        heal_moles = tuple((round(float(x), 5), round(float(y), 5)) for x, y in mole_heal)
        key = (round(float(sensitivity), 4), bool(keep_moles), bool(body),
               round(float(freckles), 4), heal_moles if keep_moles else ())
        if key not in self._blemish_cache:
            self._blemish_cache[key] = blemish.detect_blemishes(
                self.frame().data, self.masks(), self.faces(), sensitivity,
                include_moles=list(heal_moles) if keep_moles else True,
                include_body=bool(body),
                freckles=float(freckles))
        return self._blemish_cache[key]

    def stray_hairs(self, sensitivity: float):
        """Stray hairs near the faces of the source frame (lumora.single.stray_hair)."""
        from lumora.single.stray_hair import detect_stray_hairs

        key = ("hair", round(float(sensitivity), 4))
        if key not in self._blemish_cache:
            self._blemish_cache[key] = detect_stray_hairs(
                self.frame().data, self.masks(), self.faces(), sensitivity)
        return self._blemish_cache[key]

    def masks_for(self, params: EditParams) -> dict[str, np.ndarray] | None:
        from lumora.masks.render import named_in

        if (any(named_in(la.mask) for la in params.local) or params.retouch != RetouchParams()
                or params.protect.skin > 0 or params.protect.feathers > 0
                or params.light.haze > 0
                or any(r.mask is not None and named_in(r.mask) for r in params.light.rays)
                or any(x.mask is not None and named_in(x.mask) for x in params.scripted)
                or params.deblur.amount > 0 or params.lens.defringe_mask
                or ((params.ground.clean > 0 or params.ground.debris > 0)
                    and named_in(params.ground.mask))):
            return self.masks()
        return None

    def _subject(self, g) -> np.ndarray | None:
        """The person mask of the source frame when the photo has a face and the edit
        keeps the frame as it is (no crop or turn), else None."""
        if (not self.faces() or g.crop is not None or g.rotate_deg or g.perspective_v
                or g.perspective_h):
            return None
        return self.masks().get("person")

    def _photo_level(self) -> dict[str, Any]:
        if self._level is None:
            from lumora.single.level import estimate_level, for_portrait

            level = estimate_level(self.frame().data)
            self._level = for_portrait(level) if self.faces() else level
        return self._level

    def camera_view(self, max_side: int) -> np.ndarray | None:
        """The camera's own rendering as sRGB display values: the photo itself for
        JPEG/PNG/TIFF/HEIC, the embedded JPEG preview for a RAW (None without one). Edits
        are checked against it so they do not end flatter or greyer than the camera."""
        if self._camera is False:
            from lumora.core.io import to_display
            from lumora.core.raw import embedded_preview, is_raw

            if is_raw(self.image):
                cam = embedded_preview(self.image)
            else:
                small = downscale(np.asarray(self.frame().data, np.float32), CAMERA_SIDE)
                cam = to_display(small).astype(np.float32)
            self._camera = None if cam is None else downscale(cam, CAMERA_SIDE)
        if self._camera is None:
            return None
        return downscale(self._camera, max_side)
