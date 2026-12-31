"""Meteor composite filters and review labels (light module: pydantic only, so the tool
registry can use them in input schemas without importing image code)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Label = Literal["meteor", "plane", "satellite", "noise", "unsure"]


class CompositeFilters(BaseModel):
    """Which included meteors to keep. Unset (null) fields take the plan's value, then the
    default (which drops nothing)."""
    model_config = ConfigDict(extra="forbid")

    shower_only: bool | None = Field(None, description="Keep only shower members (radiant "
                                     "offset within the tolerance, not crossing the radiant)")
    radiant_tolerance_deg: float | None = Field(None, ge=1, le=45)
    min_length_px: float | None = Field(None, ge=0, description="Full-resolution pixels")
    min_snr: float | None = Field(None, ge=0, description="Peak over the frame's noise")
    max_count: int | None = Field(None, ge=1, description="Keep at most this many, "
                                  "brightest (most flux) first")
    exclude_labels: list[Label] | None = Field(None, description="Review labels to leave out")


DEFAULT_FILTERS: dict[str, Any] = {"shower_only": False, "radiant_tolerance_deg": 10.0,
                                   "min_length_px": 0.0, "min_snr": 0.0, "max_count": None,
                                   "exclude_labels": []}


def effective_filters(plan: CompositeFilters | None,
                      user: CompositeFilters | None) -> tuple[dict[str, Any], list[str]]:
    """Defaults, then the plan's values, then the user's (locked). Returns (values, locked
    field names)."""
    out = dict(DEFAULT_FILTERS)
    for src in (plan, user):
        if src is not None:
            out.update({k: v for k, v in src.model_dump().items() if v is not None})
    locked = sorted(k for k, v in (user.model_dump() if user else {}).items()
                    if v is not None)
    return out, locked


class MeteorCandidate(BaseModel):
    id: str
    crop_jpeg: bytes = Field(b"", exclude=True, repr=False,
                             description="sRGB JPEG crop around the streak")
    length_px: float = Field(..., ge=0)
    frames_present: int = Field(1, ge=1, description="Consecutive frames showing the streak")
    straightness: float = Field(1.0, ge=0, le=1, description="1 = perfectly straight")
    width_px: float = Field(2.0, ge=0)
    peak_brightness: float = Field(0.5, ge=0, description="Peak display value, 0..1+")
    brightness_profile: list[float] = Field(
        [], description="Brightness sampled along the streak; flares suggest meteors, "
                        "periodic blinks suggest aircraft strobes")
    snr: float = Field(0.0, ge=0, description="Peak over the frame's noise (faint below ~5)")
    taper: float = Field(0.0, ge=0, le=1, description="Ends fainter than the middle: ~0 for "
                         "a uniform line (satellite), 0.3+ for a meteor")
    radiant_offset_deg: float | None = Field(
        None, ge=0, le=180, description="Angle between the streak and the direction away "
                                        "from the shower radiant; small = shower member")
    direction_ok: bool | None = Field(
        None, description="The streak lies beyond its start as seen from the radiant (a "
                          "shower meteor never crosses its radiant); null = unknown")
    color_note: str = ""
