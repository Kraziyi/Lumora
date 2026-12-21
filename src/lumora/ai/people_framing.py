"""What a crop does to the people in the photo (issue #139).

Geometry only: where each face lies in the straightened frame, where the joints of an
upright adult are likely to be (from the size of the head, there is no body model), and
which way the face is turned. `cut_faces` is a hard rule: a crop never cuts a face that was
whole. `advice` is what a portrait photographer would point out; the AI may have a reason to
ignore it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

Box = tuple[float, float, float, float]  # x, y, w, h in 0..1 of the straightened frame

# distance below the chin in head heights, for an adult standing upright (7.5 heads tall)
JOINTS = {"neck": 0.2, "elbows": 2.0, "wrists": 2.9, "knees": 4.5, "ankles": 6.1}
JOINT_TOLERANCE = 0.03  # of the frame height
UPRIGHT_DEG = 25.0
CLOSE_UP = 0.55  # head taller than this share of the crop: cutting the hair is a choice
MIN_HEADROOM = 0.02
MAX_HEADROOM = 0.35
TURNED = 0.18  # nose this far off the middle of the eyes (in eye distances): not frontal


@dataclass
class Person:
    """One face in the straightened frame. head: x0, crown, x1, chin (0..1)."""

    head: Box
    roll_deg: float
    gaze: float  # -1 = to the image left, 0 = at the camera, 1 = to the image right
    joints: dict[str, float]  # name -> y; may lie below the frame

    def row(self) -> dict[str, Any]:
        return {"head": [round(v, 3) for v in self.head],
                "faces": "camera" if self.gaze == 0 else "left" if self.gaze < 0 else "right",
                "likely_joints_y": {k: round(v, 3) for k, v in self.joints.items()}}


def level_points(pts: np.ndarray, w: int, h: int, rotate_deg: float) -> np.ndarray:
    """Pixel positions after `GeometryParams.rotate_deg` (which also zooms to fill)."""
    if not rotate_deg:
        return pts
    import cv2

    t = np.radians(abs(rotate_deg))
    zoom = np.cos(t) + max(w / h, h / w) * np.sin(t)
    m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), rotate_deg, zoom)
    return pts @ m[:, :2].T + m[:, 2]


def locate(landmarks: list[dict[str, tuple[float, float]]], w: int, h: int,
           rotate_deg: float = 0.0) -> list[Person]:
    from lumora.masks.portrait import LANDMARKS, _frame

    out = []
    for marks in landmarks:
        pts = np.array([marks[k] for k in LANDMARKS], np.float64) * (w, h)
        pts = level_points(pts, w, h, rotate_deg) / (w, h)
        f = _frame({k: tuple(p) for k, p in zip(LANDMARKS, pts, strict=True)}, w, h)
        chin = f.chin  # the eyes sit half way up the head
        corners = np.array([f.to_image(x, y) for x in (-0.75 * chin, 0.75 * chin)
                            for y in (-chin, chin)]) / (w, h)
        head_h = 2 * chin * f.iod / h
        chin_y = f.to_image(0, chin)[1] / h
        roll = float(np.degrees(np.arctan2(f.uy, f.ux)))
        off = f.nose[0]
        gaze = 0.0 if abs(off) < TURNED else float(np.clip(off / 0.5, -1, 1))
        joints = {} if abs(roll) > UPRIGHT_DEG else {
            k: chin_y + d * head_h for k, d in JOINTS.items()}
        out.append(Person((float(corners[:, 0].min()), float(corners[:, 1].min()),
                           float(corners[:, 0].max()), float(corners[:, 1].max())),
                          roll, gaze, joints))
    return out


def _crop_edges(crop: Box | None) -> tuple[float, float, float, float]:
    x, y, w, h = crop or (0.0, 0.0, 1.0, 1.0)
    return x, y, x + w, y + h


def _core(p: Person) -> tuple[float, float, float, float]:
    """Brow to chin, without hair and ears: what must never be cut."""
    x0, y0, x1, y1 = p.head
    return x0 + 0.15 * (x1 - x0), y0 + 0.3 * (y1 - y0), x1 - 0.15 * (x1 - x0), y1


def cut_faces(people: list[Person], crop: Box | None) -> list[int]:
    """Indices of faces the crop goes through. Faces the frame already cut, and people left
    out completely, do not count."""
    x0, y0, x1, y1 = _crop_edges(crop)
    out = []
    for i, p in enumerate(people):
        a, b, c, d = _core(p)
        whole = a >= 0 and b >= 0 and c <= 1 and d <= 1
        outside = c <= x0 or a >= x1 or d <= y0 or b >= y1
        inside = a >= x0 and b >= y0 and c <= x1 and d <= y1
        if whole and not outside and not inside:
            out.append(i)
    return out


def advice(people: list[Person], crop: Box | None) -> list[str]:
    """What a portrait photographer would point out about this crop."""
    x0, y0, x1, y1 = _crop_edges(crop)
    w, h = x1 - x0, y1 - y0
    seen = [p for p in people if p.head[2] > x0 and p.head[0] < x1
            and p.head[3] > y0 and p.head[1] < y1]
    if not seen:
        return []
    out = [f"the crop cuts through face {i + 1}" for i in cut_faces(people, crop)]
    top = min(seen, key=lambda p: p.head[1])
    size = max(p.head[3] - p.head[1] for p in seen) / h
    room = (top.head[1] - y0) / h
    if room < MIN_HEADROOM and size < CLOSE_UP:
        out.append("almost no space above the head: give it some, or crop closer on purpose")
    elif room > MAX_HEADROOM and size > 0.12:  # tiny people belong to the landscape
        out.append(f"{room:.0%} of the height is empty above the head")
    big = max(seen, key=lambda p: p.head[3] - p.head[1])
    for name, y in big.joints.items():
        if y1 <= 1 and abs(y - y1) <= JOINT_TOLERANCE:
            out.append(f"the lower edge runs about through the {name} (estimated from the head "
                       "size): crop between joints instead")
    if len(seen) == 1 and big.gaze:
        cx = (big.head[0] + big.head[2]) / 2
        ahead = ((x1 - cx) if big.gaze > 0 else (cx - x0)) / w
        if ahead < 0.4:
            out.append(f"looks to the {'right' if big.gaze > 0 else 'left'} with only "
                       f"{ahead:.0%} of the width in front of the face")
    return out
