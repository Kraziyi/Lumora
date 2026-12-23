"""Person / background separation for portraits.

When the object detector (YOLOX-s) and EfficientSAM weights are cached
(`lumora.masks.objects` / `lumora.masks.segment`, both Apache-2.0), each person box that
holds a detected face is cut out by the segmenter, with its edge laid on the photo's edge.
Otherwise (the default, nothing downloaded) the split is built without a model:

Grading a portrait well means grading the person and the background apart: a look that
suits the backdrop (teal shadows, a cooler sky, more contrast) rarely suits skin and
clothes. Segmentation models that do this well are mostly non-commercial, so this builds
the split from what the face detector already gives:

1. Seeds from each face, in the face's own frame (interocular distance units): the inner
   face is certainly the person; the head with its hair, the neck and a torso widening
   below it are probably the person; everything else is probably background, and far
   away from every face certainly background.
2. OpenCV's GrabCut (colour models of both sides plus a contrast-sensitive smoothness
   term, BSD licence) refines the split at about 512 px.
3. Only parts connected to a face are kept; the edge is softened and upsampled guided by
   the full-resolution image, so hair edges follow the photo.

Masks: "person", "background" (1 - person), "hair" (the person around and above the face
that is not skin) and "clothes" (the person below the head that is not skin).
"""

from __future__ import annotations

import cv2
import numpy as np

from lumora.core.io import to_display

PERSON_NAMES = ("person", "background", "hair", "clothes")
WORK_SIDE = 512
ITERATIONS = 4


def _poly(f, pts: list[tuple[float, float]]) -> np.ndarray:
    return np.array([f.to_image(x, y) for x, y in pts], np.float32).round().astype(np.int32)


def _ellipse_mask(shape, f, x0, y0, rx, ry) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    t = np.linspace(0, 2 * np.pi, 48)
    pts = _poly(f, [(x0 + rx * np.cos(a), y0 + ry * np.sin(a)) for a in t])
    cv2.fillPoly(m, [pts], 1)
    return m > 0


def _seeds(shape: tuple[int, int], faces: list) -> tuple[np.ndarray, list]:
    from lumora.masks.portrait import _frame

    h, w = shape
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    near = np.zeros((h, w), bool)
    frames, cores = [], []
    for face in faces:
        f = _frame(face.landmarks, w, h)
        frames.append(f)
        lx, ly = f.local(xx, yy)
        near |= np.hypot(lx, (ly - 3.0) / 1.6) < 7.0
        head = _ellipse_mask((h, w), f, 0.0, 0.15, 1.5, 1.95)
        body = np.zeros((h, w), np.uint8)
        cv2.fillPoly(body, [_poly(f, [(-1.7, 0.9), (1.7, 0.9), (1.9, 1.9), (3.6, 2.25),
                                      (4.2, 9.0), (-4.2, 9.0), (-3.6, 2.25), (-1.9, 1.9)])], 1)
        gc[head | (body > 0)] = cv2.GC_PR_FGD
        core = _ellipse_mask((h, w), f, 0.0, 0.35, 0.72, 0.95)
        chest = np.zeros((h, w), np.uint8)
        cv2.fillPoly(chest, [_poly(f, [(-0.35, 1.6), (0.35, 1.6), (0.45, 2.9),
                                       (-0.45, 2.9)])], 1)
        # the top of the head above the forehead is the person too (hair or not), so dark
        # or glowing hair cannot become the background's colour model
        crown = _ellipse_mask((h, w), f, 0.0, -1.0, 0.5, 0.22)
        cores.append(core)
        gc[core | crown | (chest > 0)] = cv2.GC_FGD  # under the chin is the person
    gc[~near] = cv2.GC_BGD
    return gc, cores


HAIR_REACH = (3.0, 7.0)  # long hair: up to this far beside (|lx|) and below (ly) the eyes
HAIR_LIKE = (14.0, 7.0)  # max CIELAB L / ab distance from the crown's hair colour


def _long_hair(small: np.ndarray, person: np.ndarray, crown: np.ndarray,
               not_skin: np.ndarray, faces: list,
               size: tuple[int, int]) -> np.ndarray:
    """Hair that falls beside the neck and over the shoulders: person pixels near each head,
    outside the face, not skin, and of the crown's own hair colour (real-photo round 2: the
    hair mask was a small blob on the crown)."""
    from lumora.core.color import rgb_to_lab
    from lumora.masks.portrait import _frame

    sel = crown > 0.6
    if sel.sum() < 30:
        return np.zeros_like(crown)
    lab = rgb_to_lab(np.asarray(small, np.float32))
    ref = np.median(lab[sel], axis=0)
    dl = np.abs(lab[..., 0] - ref[0])
    dab = np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2])
    like = (1 - np.clip((dl - HAIR_LIKE[0]) / HAIR_LIKE[0], 0, 1)) \
        * (1 - np.clip((dab - HAIR_LIKE[1]) / HAIR_LIKE[1], 0, 1))
    sw, sh = size
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32) + 0.5
    reach = np.zeros((sh, sw), np.float32)
    face_only = np.zeros((sh, sw), np.float32)
    for face in faces:
        lx, ly = _frame(face.landmarks, sw, sh).local(xx, yy)
        reach = np.maximum(reach, ((np.abs(lx) < HAIR_REACH[0]) & (ly > -0.5)
                                   & (ly < HAIR_REACH[1])).astype(np.float32))
        face_only = np.maximum(face_only, (np.hypot(lx / 0.95, (ly - 0.42) / 1.35) < 1)
                               .astype(np.float32))
    cand = person * reach * not_skin * like * (1 - face_only)
    # keep only what hangs from the crown's hair
    n, lab_cc = cv2.connectedComponents(((cand > 0.5) | sel).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab_cc[sel])] = True
    keep[0] = False
    return (cand * keep[lab_cc]).astype(np.float32)


def _detector_ready() -> bool:
    from lumora.masks import objects

    return objects.model_path().exists()


def _model_person(img: np.ndarray, faces: list) -> np.ndarray | None:
    """Full-size person mask from the detector + segmenter, or None when their weights are
    not cached or no detected person holds one of the faces."""
    from lumora.masks import objects, segment

    if not (segment.ready() and _detector_ready()):
        return None
    try:
        found, _ = objects.detect_objects(img, "auto")
    except Exception:  # noqa: BLE001 - a broken model falls back to the rule split
        return None
    centres = [tuple(np.mean(list(f.landmarks.values()), axis=0)) for f in faces]
    out = None
    for f in found:
        if f.label != "person":
            continue
        x, y, bw, bh = f.box
        if not any(x <= cx <= x + bw and y <= cy <= y + bh for cx, cy in centres):
            continue
        m = objects.object_mask(img, f.box, "auto")
        out = m if out is None else np.maximum(out, m)
    return out


def person_masks(img: np.ndarray, faces: list, skin: np.ndarray | None = None,
                 names=PERSON_NAMES) -> dict[str, np.ndarray]:
    """Person / background / hair / clothes masks (H x W float32 in [0, 1]) of linear
    working-space `img` for `faces` (`lumora.masks.portrait.Face`); {} without faces."""
    from lumora.masks.portrait import _frame
    from lumora.masks.semantic import guided_upsample

    if not faces:
        return {}
    img = np.asarray(img, np.float32)
    h, w = img.shape[:2]
    s = min(1.0, WORK_SIDE / max(h, w))
    sw, sh = max(8, round(w * s)), max(8, round(h * s))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1 else img
    bgr = np.ascontiguousarray((np.clip(to_display(small), 0, 1) * 255 + 0.5)
                               .astype(np.uint8)[..., ::-1])
    gc, cores = _seeds((sh, sw), faces)
    full = _model_person(img, faces)
    if full is not None:
        person = cv2.resize(full, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1 else full
    elif (gc == cv2.GC_PR_BGD).sum() + (gc == cv2.GC_BGD).sum() < 50:
        person = (gc != cv2.GC_BGD).astype(np.float32)
    else:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, gc, None, bgd, fgd, ITERATIONS, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            pass  # one side has no colour model: keep the seeds
        fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        n, lab = cv2.connectedComponents(fg, connectivity=8)
        keep = np.zeros(n, bool)
        for core in cores:
            keep[np.unique(lab[core & (fg > 0)])] = True
        keep[0] = False
        person = keep[lab].astype(np.float32)
    if full is None:
        person = cv2.GaussianBlur(person, (0, 0), 0.8)
    out: dict[str, np.ndarray] = {}
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32) + 0.5
    head = np.zeros((sh, sw), np.float32)
    face_geo = np.zeros((sh, sw), np.float32)
    for face in faces:
        f = _frame(face.landmarks, sw, sh)
        lx, ly = f.local(xx, yy)
        head = np.maximum(head, (np.hypot(lx / 1.7, (ly - 0.1) / 2.1) < 1).astype(np.float32))
        face_geo = np.maximum(face_geo, ((np.hypot(lx / 0.95, (ly - 0.42) / 1.35) < 1)
                                         | (ly > 1.0)).astype(np.float32))
    sk = np.zeros((sh, sw), np.float32) if skin is None else cv2.resize(
        np.asarray(skin, np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    not_skin = 1.0 - np.clip(sk * 1.5, 0, 1)
    crown = person * head * (1 - face_geo) * not_skin
    hair = np.maximum(crown, _long_hair(small, person, crown, not_skin, faces,
                                        (sw, sh)))
    parts = {"person": person, "background": 1.0 - person, "hair": hair,
             "clothes": person * (1 - cv2.dilate(head, np.ones((3, 3), np.uint8)))
             * not_skin * (1 - hair)}
    guide = None
    if s < 1:
        guide = cv2.cvtColor(to_display(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    for k in names:
        if k not in parts:
            continue
        if full is not None and k in ("person", "background"):
            # the segmenter's edge already lies on the photo's edge at full size
            out[k] = (full if k == "person" else 1.0 - full).astype(np.float32)
            continue
        m = parts[k].astype(np.float32)
        if guide is not None:
            m = guided_upsample(m, guide)
        out[k] = np.clip(m, 0, 1).astype(np.float32)
    return out
