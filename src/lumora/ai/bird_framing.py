"""Where a bird sits in the frame, and a crop that gives it room (issue #121).

Geometry only: the bird's box, eye and gaze in the straightened frame. `suggest` is the rule
fallback: the largest crop of the same shape with the eye on a vertical third and the open
side where the bird looks. `bird_advice` is what a wildlife photographer would point out.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lumora.core.params import GeometryParams

Crop = tuple[float, float, float, float]
MIN_SIDE = 0.45  # the rule never throws away more of the photo than this leaves
MARGIN = 0.02  # around the bird, of the frame
PLACED = 0.05  # eye this close to its third: leave the frame alone


def locate_bird(bird: dict[str, Any], w: int, h: int, geometry: GeometryParams | None = None
                ) -> dict[str, Any]:
    """`bird` (Bird.to_json) in the frame straightened by `geometry` (its crop not applied):
    box [left, top, right, bottom], eye [x, y] or None, looks left | right | unknown."""
    from lumora.single.lens import geometry_matrix, map_points

    m = geometry_matrix(geometry or GeometryParams(), w, h)
    x, y, bw, bh = bird["box"]
    pts = [(x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)]
    if bird.get("eye"):
        pts.append((bird["eye"]["x"], bird["eye"]["y"]))
    q = map_points(m, np.array(pts, np.float64) * (w, h)) / (w, h)
    looks = bird.get("faces", "unknown")
    if geometry is not None and geometry.flip_h and looks != "unknown":
        looks = "left" if looks == "right" else "right"
    lo, hi = q[:4].min(axis=0), q[:4].max(axis=0)
    return {"box": [round(float(v), 3) for v in (*lo, *hi)],
            "eye": [round(float(v), 3) for v in q[4]] if len(q) > 4 else None, "looks": looks}


def suggest(b: dict[str, Any]) -> Crop | None:
    """The rule's crop (x, y, w, h), or None when the frame is fine or no crop would do."""
    if b["eye"] is None or b["looks"] == "unknown":
        return None
    ex, ey = b["eye"]
    x0, y0, x1, y1 = b["box"]
    at = 1 / 3 if b["looks"] == "right" else 2 / 3
    if abs(ex - at) <= PLACED:
        return None
    side = min(ex / at, (1 - ex) / (1 - at), 1.0)
    left = ex - at * side
    if side < MIN_SIDE or left > max(0, x0 - MARGIN) or left + side < min(1, x1 + MARGIN) \
            or y1 - y0 + 2 * MARGIN > side:
        return None
    # the eye on the upper third when the whole bird fits, else as near as it does
    top = ey - side / 3
    top = min(max(top, y1 + MARGIN - side), y0 - MARGIN)
    top = min(max(top, 0.0), 1 - side)
    return tuple(round(float(v), 4) for v in (left, top, side, side))


def bird_advice(b: dict[str, Any], crop: Crop | None) -> list[str]:
    cx, cy, cw, ch = crop or (0.0, 0.0, 1.0, 1.0)
    x0, y0, x1, y1 = b["box"]
    if x1 <= cx or x0 >= cx + cw or y1 <= cy or y0 >= cy + ch:
        return ["the crop leaves the bird out"]
    out = []
    inside = max(0, min(x1, cx + cw) - max(x0, cx)) * max(0, min(y1, cy + ch) - max(y0, cy))
    share = inside / max((x1 - x0) * (y1 - y0), 1e-9)
    if crop is not None and 0.6 < share < 0.97:
        out.append("the crop shaves off part of the bird: keep it whole or go in close")
    if b["eye"] is not None and b["looks"] != "unknown":
        ex = (b["eye"][0] - cx) / cw
        ahead = 1 - ex if b["looks"] == "right" else ex
        if ahead < 0.4:
            out.append(f"the bird looks to the {b['looks']} with only {ahead:.0%} of the width "
                       "in front of it")
    return out
