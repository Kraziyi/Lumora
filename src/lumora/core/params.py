"""Edit parameters: the contract between the judgment layer, the agent and the renderer.

The AI never edits pixels directly for tonal/color work. It proposes parameter values;
the renderer applies them. Every change is reproducible and undoable.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ToneParams(BaseModel):
    exposure_ev: float = Field(0.0, ge=-5, le=5, description="Global exposure in stops")
    contrast: float = Field(0.0, ge=-1, le=1)
    highlights: float = Field(0.0, ge=-1, le=1)
    shadows: float = Field(0.0, ge=-1, le=1)
    whites: float = Field(0.0, ge=-1, le=1)
    blacks: float = Field(0.0, ge=-1, le=1)


class ColorParams(BaseModel):
    temperature_shift: float = Field(0.0, ge=-1, le=1, description="-1 cooler, +1 warmer")
    tint_shift: float = Field(0.0, ge=-1, le=1, description="-1 green, +1 magenta")
    saturation: float = Field(0.0, ge=-1, le=1)
    vibrance: float = Field(0.0, ge=-1, le=1)


class LocalAdjustment(BaseModel):
    """An adjustment restricted to a named mask (e.g. 'sky', 'ground', 'subject')."""

    mask: str
    tone: ToneParams = ToneParams()
    color: ColorParams = ColorParams()
    feather_px: float = 8.0
    invert: bool = False


class FilmParams(BaseModel):
    stock: str | None = Field(None, description="Film look id, see lumora.single.film")
    strength: float = Field(1.0, ge=0, le=1)
    grain: float = Field(0.0, ge=0, le=1)
    halation: float = Field(0.0, ge=0, le=1)


class EditParams(BaseModel):
    tone: ToneParams = ToneParams()
    color: ColorParams = ColorParams()
    local: list[LocalAdjustment] = []
    film: FilmParams = FilmParams()

    def lerp(self, other: EditParams, t: float) -> EditParams:
        """Linear interpolation between two parameter sets (used for timelapse keyframes)."""
        a, b = self.model_dump(), other.model_dump()

        def mix(x, y):
            if isinstance(x, dict):
                return {k: mix(x[k], y[k]) for k in x}
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                return x + (y - x) * t
            return x if t < 0.5 else y

        merged = {k: mix(a[k], b[k]) for k in ("tone", "color", "film")}
        merged["local"] = a["local"] if t < 0.5 else b["local"]
        return EditParams.model_validate(merged)
