"""Parametric mask descriptions.

Masks are stored as parameters (not pixels) so they are reproducible, resolution
independent and editable by the agent. Coordinates are normalised: x in [0, 1] from the
left edge, y in [0, 1] from the top edge. Radii and brush sizes are fractions of the image
width. `lumora.masks.render.rasterize` turns a spec into an H x W float32 array in [0, 1].
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class LinearGradientMask(BaseModel):
    """Graduated filter: 1 at (x0, y0), fading to 0 at (x1, y1)."""

    type: Literal["linear"] = "linear"
    x0: float = 0.5
    y0: float = 0.0
    x1: float = 0.5
    y1: float = 0.5


class RadialGradientMask(BaseModel):
    """Elliptical filter: 1 inside the ellipse, fading to 0 outside over `feather`."""

    type: Literal["radial"] = "radial"
    cx: float = 0.5
    cy: float = 0.5
    rx: float = Field(0.25, gt=0, description="Horizontal radius, fraction of width")
    ry: float = Field(0.25, gt=0, description="Vertical radius, fraction of width")
    angle_deg: float = 0.0
    feather: float = Field(0.5, ge=0, le=1, description="0 hard edge, 1 fully soft")


class LuminanceRangeMask(BaseModel):
    """Select by display (sRGB-encoded) luminance in [0, 1]."""

    type: Literal["luminance"] = "luminance"
    lo: float = Field(0.0, ge=0, le=1)
    hi: float = Field(1.0, ge=0, le=1)
    feather: float = Field(0.1, ge=0, le=1)


class ColorRangeMask(BaseModel):
    """Select pixels close to one or more sampled colours (CIELAB distance)."""

    type: Literal["color"] = "color"
    samples: list[tuple[float, float, float]] = Field(
        ..., min_length=1, description="sRGB-encoded colours in [0, 1] picked from the image")
    tolerance: float = Field(15.0, gt=0, le=100, description="Delta-E radius of full selection")
    feather: float = Field(10.0, ge=0, le=100, description="Delta-E falloff beyond tolerance")
    ignore_lightness: bool = Field(True, description="Compare chroma only (a*, b*)")


class BrushStroke(BaseModel):
    points: list[tuple[float, float]] = Field(..., min_length=1)
    size: float = Field(0.03, gt=0, le=1, description="Brush radius, fraction of width")
    feather: float = Field(0.5, ge=0, le=1)
    flow: float = Field(1.0, ge=0, le=1, description="Opacity of this stroke")
    erase: bool = False


class BrushMask(BaseModel):
    type: Literal["brush"] = "brush"
    strokes: list[BrushStroke] = []


class NamedMask(BaseModel):
    """A mask produced elsewhere (AI sky/subject model, imported PNG) and passed by name."""

    type: Literal["named"] = "named"
    name: str


class DepthRangeMask(BaseModel):
    """Select by the "depth" named mask (0 near, 1 far; `lumora.masks.semantic`)."""

    type: Literal["depth"] = "depth"
    lo: float = Field(0.0, ge=0, le=1)
    hi: float = Field(1.0, ge=0, le=1)
    feather: float = Field(0.05, ge=0, le=1)


Channel = Literal["red", "green", "blue", "luminance", "lab_a", "lab_b"]


class ChannelMask(BaseModel):
    """Select by one channel, or the difference of two (issue #158; the "calculations" /
    "apply image" technique of retouchers, e.g. red minus blue finds red blotches on skin).

    red/green/blue/luminance are display (sRGB-encoded) values in [0, 1]; lab_a and lab_b
    are CIELAB a*/b* divided by 100. `lo`/`hi` select a range of the (difference) value.
    """

    type: Literal["channel"] = "channel"
    channel: Channel
    minus: Channel | None = None
    lo: float = Field(0.0, ge=-1, le=1)
    hi: float = Field(1.0, ge=-1, le=1)
    feather: float = Field(0.05, ge=0, le=1)


MaskShape = Annotated[
    LinearGradientMask | RadialGradientMask | LuminanceRangeMask | ColorRangeMask | BrushMask
    | NamedMask | DepthRangeMask | ChannelMask,
    Field(discriminator="type"),
]


class MaskComponent(BaseModel):
    shape: MaskShape
    op: Literal["add", "subtract", "intersect"] = "add"
    invert: bool = False
    opacity: float = Field(1.0, ge=0, le=1)


class MaskSpec(BaseModel):
    """A mask built from components, combined in order (like Lightroom's add/subtract)."""

    components: list[MaskComponent] = Field(..., min_length=1)
    invert: bool = False
    density: float = Field(1.0, ge=0, le=1)
    grow: float = Field(0.0, ge=-0.05, le=0.05, description=(
        "Expand (+) or contract (-) the combined mask, fraction of the image width"))
    smooth: float = Field(0.0, ge=0, le=0.02, description=(
        "Judge luminance, colour and channel ranges on a copy softened by this much "
        "(fraction of the image width, e.g. 0.0006), so that noise does not speckle the "
        "mask; drawn and named shapes stay as they are"))
    levels: tuple[float, float, float] | None = Field(None, description=(
        "(black, white, gamma) applied to the combined mask: clip((m - black) / "
        "(white - black)) ** gamma; tightens or softens a mask's edge"))

    @classmethod
    def of(cls, shape: BaseModel, **kw) -> MaskSpec:
        """Shortcut for a single-component mask."""
        return cls(components=[MaskComponent(shape=shape)], **kw)
