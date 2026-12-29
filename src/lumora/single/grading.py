"""AI base grading: propose EditParams for an image.

Phase 1 ships `auto_tone` / `auto_base` (statistics-based, per image). Phase 3 replaces
them with a learned model trained on the owner's before/after pairs (image-adaptive 3D
LUT or parameter regression),
plus genre-specific presets (milky way, blue hour, snow, forest...).
"""

from __future__ import annotations

import numpy as np

from lumora.core.params import ColorParams, EditParams, ToneParams

_ANALYSIS_PIXELS = 250_000
EV_MIN, EV_MAX = -3.0, 2.0  # never turn a night scene into day


def _analysis_luminance(img: np.ndarray, flat: bool = True) -> np.ndarray:
    """Luminance of a ~0.25 MP copy, so results do not depend on resolution."""
    import cv2

    from lumora.core.color import luminance

    h, w = img.shape[:2]
    k = (h * w / _ANALYSIS_PIXELS) ** 0.5
    if k > 1:
        img = cv2.resize(img, (max(1, int(w / k)), max(1, int(h / k))),
                         interpolation=cv2.INTER_AREA)
    y = np.maximum(luminance(img), 0)
    return y.ravel() if flat else y


SKIN_ZONE_TARGET = 5.7  # lit skin: between zone V (18 % grey) and VI
FACE_EV_OK = 0.5  # a face this close to right keeps the exposure of the picture
FACE_EV_MAX = 1.0
CLIP_ROOM = 0.005
SKIN_WEIGHT = 0.8  # how much the skin, rather than the whole scene, sets exposure
# Height of the largest face, of the picture's short side: below the first, people are part
# of a scene and its light is what the photo is about; from the second on it is a portrait.
FACE_SMALL, FACE_LARGE = 0.08, 0.14


def face_say(faces, shape: tuple[int, ...]) -> float:
    """0..1: how much the faces decide the exposure of a picture of `shape` (H x W)."""
    h, w = shape[:2]
    tall = max((f.box[3] * h / min(h, w) for f in faces), default=0.0)
    return float(np.clip((tall - FACE_SMALL) / (FACE_LARGE - FACE_SMALL), 0, 1))


def auto_tone(img: np.ndarray, target_mid: float = 0.18,
              skin: np.ndarray | None = None, say: float = 1.0) -> EditParams:
    """Per-image exposure, highlights and shadows from the luminance histogram.

    Exposure brings the robust log-average luminance (the scene "key") to middle grey,
    clamped to [EV_MIN, EV_MAX]. Highlights are pulled down when the brightest 0.5 % would
    exceed display white; shadows are lifted when the darkest 5 % would be nearly black.
    Returns EditParams with only `tone` set, so it can be merged into any edit.

    skin: a portrait's skin mask (any resolution). Exposure then mostly puts the median skin
    at SKIN_ZONE_TARGET instead of the scene's key to middle grey, so a face against a
    bright sky or a dark room is exposed for the face (issue #183), and only the skin's own
    highlights decide the highlight pull, so a bright background may go to white.
    say: how much of that applies (`face_say`), 0 for none.
    """
    y2 = _analysis_luminance(img, flat=False)
    y = y2.ravel()
    lo, hi = np.percentile(y, [1, 99])
    core = y[(y >= lo) & (y <= hi)]
    log_avg = float(np.exp(np.mean(np.log(np.maximum(core, 1e-5))))) if core.size else 0.18
    ev = float(np.log2(target_mid / max(log_avg, 1e-6)))
    hi_pixels = y
    if skin is not None and say > 0:
        import cv2

        m = cv2.resize(np.asarray(skin, np.float32), y2.shape[::-1],
                       interpolation=cv2.INTER_AREA).ravel() > 0.5
        if m.sum() >= 50:
            skin_y = float(np.median(y[m]))
            ev_skin = float(np.log2(0.18 * 2 ** (SKIN_ZONE_TARGET - 5) / max(skin_y, 1e-6)))
            for_skin = SKIN_WEIGHT * ev_skin + (1 - SKIN_WEIGHT) * ev
            # both limited first: a face in deep shade must not outweigh a small say
            scene, face = np.clip([ev, for_skin], EV_MIN, EV_MAX)
            ev = float(scene + say * (face - scene))
            # Only the person's highlights decide the pull: pulling a bright sky or window
            # behind a portrait turns it grey (real-photo finding, 2026-12-21); a
            # background that goes to white is the usual backlit/high-key portrait look.
            if say >= 0.5:
                hi_pixels = y[m]
    ev = float(np.clip(ev, EV_MIN, EV_MAX))
    gain = 2.0**ev
    p_hi = float(np.percentile(hi_pixels, 99.5)) * gain
    p_lo = float(np.percentile(y, 5)) * gain
    highlights = 0.0
    if p_hi > 0.9:
        highlights = -float(np.clip(0.25 + 0.35 * np.log2(p_hi / 0.9), 0, 1))
    shadows = 0.0
    if p_lo < 0.02:
        shadows = float(np.clip(0.2 + 0.15 * np.log2(0.02 / max(p_lo, 1e-5)), 0, 0.8))
    return EditParams(tone=ToneParams(exposure_ev=round(ev, 3), highlights=round(highlights, 3),
                                      shadows=round(shadows, 3)))


def face_exposure(img: np.ndarray, skin: np.ndarray, say: float = 1.0,
                  darken: bool = True) -> float:
    """Stops that bring a face to where skin belongs, for a picture (linear, as shown) that is
    already exposed: 0 when the face is about right, at most FACE_EV_MAX, and never so much
    that more than CLIP_ROOM of the picture burns out on top of what already has. say: how
    much the face decides (`face_say`). darken: whether a bright face may pull the picture
    down; not when someone chose its light, as pale skin is often what they wanted."""
    import cv2

    from lumora.core.color import luminance

    y = luminance(img)
    m = cv2.resize(np.asarray(skin, np.float32), y.shape[::-1],
                   interpolation=cv2.INTER_AREA) > 0.5
    if m.sum() < 50:
        return 0.0
    want = 0.18 * 2 ** (SKIN_ZONE_TARGET - 5)
    ev = SKIN_WEIGHT * float(np.log2(want / max(float(np.median(y[m])), 1e-6)))
    if abs(ev) < FACE_EV_OK or (ev < 0 and not darken):
        return 0.0
    if ev > 0:
        top = np.asarray(img).max(axis=2)
        left = 1 - float((top >= 0.99).mean()) - CLIP_ROOM
        room = np.log2(0.99 / max(float(np.quantile(top, left)), 1e-6)) if left > 0 else 0.0
        ev = min(ev, max(float(room), 0.0))
    return say * float(np.clip(ev, -FACE_EV_MAX, FACE_EV_MAX))


def auto_base(img: np.ndarray, target_mid: float = 0.18) -> EditParams:
    """`auto_tone` plus a rough white-balance nudge (placeholder until the learned grader)."""
    p = auto_tone(img, target_mid)
    means = img.reshape(-1, 3).mean(axis=0)
    temp = float(np.clip((means[2] - means[0]) / max(means.mean(), 1e-6), -1, 1)) * 0.5
    return p.model_copy(update={"color": ColorParams(temperature_shift=temp)})


def merge_auto_tone(params: EditParams, auto: EditParams) -> EditParams:
    """Use the automatic tone values, except where `params` already sets a tone field."""
    user = params.tone.model_dump()
    tone = {k: (user[k] if user[k] != 0 else v) for k, v in auto.tone.model_dump().items()}
    return params.model_copy(update={"tone": ToneParams(**tone)})


class GradingModel:
    """Interface for learned graders (phase 3). Implementations must be local (MPS/MLX/Core ML)."""

    def predict(self, img: np.ndarray, genre: str | None = None) -> EditParams:
        raise NotImplementedError
