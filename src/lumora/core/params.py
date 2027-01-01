"""Edit parameters: the contract between the judgment layer, the agent and the renderer.

The AI never edits pixels directly for tonal/color work. It proposes parameter values;
the renderer applies them. Every change is reproducible and undoable.

Every default value is an identity: `render(img, EditParams())` returns `img` unchanged.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

from lumora.core.names import Renamed, current_name
from lumora.masks.spec import MaskSpec

HSL_BANDS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")


class BaseParams(BaseModel):
    """Base rendering that turns scene-linear RAW data into a pleasing starting point.

    `auto` uses `standard` for RAW files (meta["raw"]) and `linear` (identity) otherwise,
    mirroring how RAW editors apply a camera profile tone curve before any user edit.
    `camera` applies `curve` (and `color`), fitted to the camera's own JPEG inside the RAW
    (lumora.single.camera_look), so an edit starts from what the photographer saw.
    """

    profile: Literal["auto", "standard", "linear", "camera"] = "auto"
    curve: list[tuple[float, float]] = Field(
        default_factory=list, description="profile 'camera': (scene, picture) lightness, both "
                                          "sRGB-encoded 0..1; empty = a general camera curve")
    color: list[tuple[float, float, float]] = Field(
        default_factory=list, description="profile 'camera': 3x3 matrix to the camera's own "
                                          "colours, greys unchanged; empty = none")
    per_channel: float = Field(
        0.0, ge=0, le=1, description="How far the curve acts on each channel by itself, as in "
                                     "a camera: a bright orange glow turns yellow, then "
                                     "white. 0 keeps the hue")
    shift: list[tuple[float, float, float]] = Field(
        default_factory=list, description="profile 'camera': 9 x 3 weights of the colour "
                                          "change after the curve (lumora.single.base."
                                          "colour_terms), greys unchanged; empty = none")
    calm: float = Field(
        0.0, ge=0, le=1, description="profile 'camera': fine colour differences up to about this "
                                     "size (share of the lightness) are smoothed before the "
                                     "look makes them stronger; lightness stays sharp")
    baseline_exposure_ev: float | None = Field(
        None, ge=-3, le=3, description="Override the file's BaselineExposure (DNG)")


class ToneParams(BaseModel):
    exposure_ev: float = Field(0.0, ge=-5, le=5, description="Global exposure in stops")
    contrast: float = Field(0.0, ge=-1, le=1)
    highlights: float = Field(0.0, ge=-1, le=1, description="- brings bright areas down, + up")
    shadows: float = Field(0.0, ge=-1, le=1, description="+ opens dark areas, - deepens them")
    whites: float = Field(0.0, ge=-1, le=1, description="Where white begins: + brighter")
    blacks: float = Field(0.0, ge=-1, le=1, description="Where black begins: + lifts it")


class ToneCurve(BaseModel):
    """Point curves in display (sRGB-encoded) space, monotone-cubic interpolated.

    Each curve is a list of (input, output) pairs in [0, 1]; an empty list is identity.
    `master` is applied to all channels first, then the per-channel curves.
    """

    master: list[tuple[float, float]] = []
    red: list[tuple[float, float]] = []
    green: list[tuple[float, float]] = []
    blue: list[tuple[float, float]] = []

    def is_identity(self) -> bool:
        return not (self.master or self.red or self.green or self.blue)


class WhiteBalanceParams(BaseModel):
    """Absolute white balance: what the scene illuminant really was.

    `temperature_k=None` keeps the as-shot white balance. Otherwise the renderer adapts
    from the as-shot white (from RAW metadata, or 5500 K for JPEG/TIFF) to this one.
    Relative creative nudges live in `ColorParams.temperature_shift` / `tint_shift`, which
    also work inside local adjustments.
    """

    temperature_k: float | None = Field(None, ge=2000, le=25000, description=(
        "Kelvin of the light; higher = warmer picture. null = as shot"))
    tint: float = Field(0.0, ge=-150, le=150,
                        description="+ more magenta, - more green (LR-like units)")


class ColorParams(BaseModel):
    temperature_shift: float = Field(0.0, ge=-1, le=1, description="-1 cooler, +1 warmer")
    tint_shift: float = Field(0.0, ge=-1, le=1, description="-1 green, +1 magenta")
    saturation: float = Field(0.0, ge=-1, le=1)
    vibrance: float = Field(0.0, ge=-1, le=1)


class HSLBand(BaseModel):
    hue: float = Field(0.0, ge=-1, le=1, description="+-1 = +-30 degrees")
    saturation: float = Field(0.0, ge=-1, le=1)
    luminance: float = Field(0.0, ge=-1, le=1, description="+-1 = +-1 stop")


class HSLParams(BaseModel):
    red: HSLBand = HSLBand()
    orange: HSLBand = HSLBand()
    yellow: HSLBand = HSLBand()
    green: HSLBand = HSLBand()
    aqua: HSLBand = HSLBand()
    blue: HSLBand = HSLBand()
    purple: HSLBand = HSLBand()
    magenta: HSLBand = HSLBand()

    def is_identity(self) -> bool:
        return all(getattr(self, b) == HSLBand() for b in HSL_BANDS)


class GradeWheel(BaseModel):
    hue_deg: float = Field(0.0, ge=0, le=360)
    saturation: float = Field(0.0, ge=0, le=1)
    luminance: float = Field(0.0, ge=-1, le=1)


class ColorGradingParams(BaseModel):
    """Three-way colour grading (split toning) by luminance region."""

    shadows: GradeWheel = GradeWheel()
    midtones: GradeWheel = GradeWheel()
    highlights: GradeWheel = GradeWheel()
    balance: float = Field(0.0, ge=-1, le=1, description="Shift the shadow/highlight split")


class PresenceParams(BaseModel):
    texture: float = Field(0.0, ge=-1, le=1, description="Fine detail contrast")
    clarity: float = Field(0.0, ge=-1, le=1, description="Midtone local contrast")
    dehaze: float = Field(0.0, ge=-1, le=1, description="+ removes haze, - adds haze")


class DetailParams(BaseModel):
    sharpen_amount: float = Field(0.0, ge=0, le=1.5)
    sharpen_radius: float = Field(1.0, ge=0.5, le=3.0, description="Pixels")
    sharpen_masking: float = Field(0.0, ge=0, le=1, description="Restrict to edges")
    noise_luminance: float = Field(0.0, ge=0, le=1)
    noise_color: float = Field(0.0, ge=0, le=1)


class LensProfile(BaseModel):
    """Corrections of one lens at one focal length and aperture (lumora.single.lens_profile).

    Polynomials in the radius r (half-diagonal = 1), lowest power first. red/green/blue:
    source radius / corrected radius of that channel; vignetting_ev: stops to add at the
    source radius. The numbers are kept in the edit, so it renders the same on a computer
    without the lens database."""

    name: str
    red: tuple[float, ...] = (1.0,)
    green: tuple[float, ...] = (1.0,)
    blue: tuple[float, ...] = (1.0,)
    vignetting_ev: tuple[float, ...] = (0.0,)


class LensParams(Renamed):
    """Lens corrections: a measured profile, manual values on top of it, and removal of
    colour fringes. Radii are normalised to the half-diagonal."""

    profile: LensProfile | None = Field(None, description="From the lens database")

    distortion: float = Field(0.0, ge=-1, le=1, description="+ fixes barrel, - fixes pincushion")
    vignetting: float = Field(0.0, ge=-1, le=1, description="+ brightens corners (+1 stop max)")
    ca_red: float = Field(0.0, ge=-1, le=1, description="Lateral CA, red channel scale")
    ca_blue: float = Field(0.0, ge=-1, le=1, description="Lateral CA, blue channel scale")
    defringe_purple: float = Field(0.0, ge=0, le=1, description="Remove purple edge fringes")
    defringe_green: float = Field(0.0, ge=0, le=1, description="Remove green edge fringes")
    OLD_NAMES = {"purple_hue": "purple_hue_deg", "green_hue": "green_hue_deg"}

    purple_hue_deg: tuple[float, float] = Field(
        (290.0, 345.0), description="CIELAB hue range treated as purple, degrees")
    green_hue_deg: tuple[float, float] = Field(
        (138.0, 195.0), description="CIELAB hue range treated as green, degrees")
    defringe_mask: str | None = Field(None, description="Only inside this named mask")


class GeometryParams(BaseModel):
    rotate_deg: float = Field(0.0, ge=-45, le=45, description="Straighten")
    perspective_v: float = Field(0.0, ge=-1, le=1, description="After rotation: + opens the top "
                                 "(camera tilted up, buildings lean in), - the bottom")
    perspective_h: float = Field(0.0, ge=-1, le=1, description="After rotation: + opens the "
                                 "left side, - the right side")
    crop: tuple[float, float, float, float] | None = Field(
        None, description="(x, y, w, h) normalised, applied after rotation and perspective")
    flip_h: bool = Field(False, description="Mirror left and right")


class EffectsParams(BaseModel):
    vignette: float = Field(0.0, ge=-1, le=1, description="Post-crop vignette, - darkens")
    vignette_midpoint: float = Field(0.5, ge=0, le=1, description=(
        "How far it reaches in: lower = further"))
    vignette_roundness: float = Field(0.0, ge=-1, le=1, description=(
        "+ rounder, - follows the frame"))
    vignette_feather: float = Field(0.5, ge=0, le=1, description="Softness of its edge")
    grain: float = Field(0.0, ge=0, le=1, description=(
        "Plain even noise, e.g. against banding. For a film look use film.grain instead, "
        "not both"))
    grain_size: float = Field(1.0, ge=0.5, le=4)


class StarParams(BaseModel):
    """Star separation for night skies (issue #65).

    With `separate`, the image is split into a starless layer and a star layer before
    presence. Presence, colour, HSL, colour grading and local adjustments then work on the
    starless sky only; the stars follow the global tone and curve and get their own controls
    below, so a strong nebula grade neither tints nor bloats them. Off (the default) leaves
    the render as it was and ignores the other fields.
    """

    separate: bool = Field(False, description="Grade the sky without its stars, then add them back")
    brightness: float = Field(0.0, ge=-2, le=2, description="Star layer exposure in stops")
    saturation: float = Field(0.0, ge=-1, le=1, description="Star colour, -1 = white stars")
    reduction: float = Field(0.0, ge=0, le=0.9, description="Share of the star layer removed")
    fwhm_px: float = Field(3.0, ge=1, le=12, description="Typical star size in pixels")


class PaletteParams(Renamed):
    """Draw the photo's own light together into two colours: warm light toward `warm_hue_deg`,
    cool light toward `cool_hue_deg`. Each colour moves the more the closer it is already, by a
    smooth function of the colour, so no patch gets an edge. Greys stay grey, greens and
    colours far from both stay as they are, and lightness does not change. Hues as in
    `grading`."""

    amount: float = Field(0.0, ge=0, le=1, description=(
        "0 = the photo, 0.3-0.5 natural, 1 = strongest"))
    OLD_NAMES = {"warm_hue": "warm_hue_deg", "cool_hue": "cool_hue_deg"}

    warm_hue_deg: float = Field(28.0, ge=0, le=360, description="28 gold, 12 coral, 335 rose")
    cool_hue_deg: float = Field(276.0, ge=0, le=360, description="276 violet, 225 blue, 192 teal")
    balance: float = Field(0.0, ge=-1, le=1, description=(
        "Where warm begins: + counts more of a cool photo's faint warmth as warm light"))
    saturation: float = Field(0.0, ge=-1, le=1, description="Of the colours that move")
    shade: float = Field(0.0, ge=0, le=1, description=(
        "Turn warm colour in the shade cool, so that only what the sun lights stays warm "
        "(orange-brown clouds)"))

    def is_identity(self) -> bool:
        return self.amount == 0


BlendMode = Literal["normal", "luminosity", "color", "soft_light", "overlay", "multiply",
                    "screen"]


class GradientMapParams(BaseModel):
    """Map luminance to colours (issue #157): `stops` are (position 0..1 of display
    luminance, sRGB colour), blended onto the image with `blend` at `opacity`. No stops is
    identity."""

    stops: list[tuple[float, tuple[float, float, float]]] = []
    opacity: float = Field(1.0, ge=0, le=1, description="0 = off")
    blend: BlendMode = "normal"

    def is_identity(self) -> bool:
        return not self.stops or self.opacity == 0


class InkAdjust(BaseModel):
    cyan: float = Field(0.0, ge=-1, le=1)
    magenta: float = Field(0.0, ge=-1, le=1)
    yellow: float = Field(0.0, ge=-1, le=1)
    black: float = Field(0.0, ge=-1, le=1)


SELECTIVE_FAMILIES = ("reds", "yellows", "greens", "cyans", "blues", "magentas", "whites",
                      "neutrals", "blacks")


class SelectiveColorParams(BaseModel):
    """Photoshop-style Selective Color (issue #156): move cyan/magenta/yellow/black ink
    within one colour family. `relative` scales the ink a colour already has; `absolute`
    adds or removes a fixed amount. The retoucher's red/yellow skin balance lives here."""

    reds: InkAdjust = InkAdjust()
    yellows: InkAdjust = InkAdjust()
    greens: InkAdjust = InkAdjust()
    cyans: InkAdjust = InkAdjust()
    blues: InkAdjust = InkAdjust()
    magentas: InkAdjust = InkAdjust()
    whites: InkAdjust = InkAdjust()
    neutrals: InkAdjust = InkAdjust()
    blacks: InkAdjust = InkAdjust()
    mode: Literal["relative", "absolute"] = "relative"

    def is_identity(self) -> bool:
        return all(getattr(self, f) == InkAdjust() for f in SELECTIVE_FAMILIES)


class CalibrationParams(BaseModel):
    """Primary hue/saturation, like Lightroom's Calibration panel (issue #156): rotates or
    scales the red, green and blue primaries of the working space while neutrals stay
    neutral. red_hue +1 turns reds (and skin) toward yellow by about 20 degrees."""

    red_hue: float = Field(0.0, ge=-1, le=1)
    red_saturation: float = Field(0.0, ge=-1, le=1)
    green_hue: float = Field(0.0, ge=-1, le=1)
    green_saturation: float = Field(0.0, ge=-1, le=1)
    blue_hue: float = Field(0.0, ge=-1, le=1)
    blue_saturation: float = Field(0.0, ge=-1, le=1)

    def is_identity(self) -> bool:
        return self == CalibrationParams()


DodgeBurnRegion = Literal["forehead", "brows", "eyes", "under_eyes", "smile_lines", "nose",
                          "cheekbones",
                          "lips", "jaw", "face", "skin"]


SkinRegion = Literal["forehead", "under_eyes", "smile_lines", "nose", "cheekbones", "jaw",
                     "brow_tail", "rest"]
RegionStrength = Annotated[float, Field(ge=0, le=1.5)]
Outline = Annotated[list[tuple[float, float]], Field(min_length=3, max_length=16)]


class DodgeBurn(BaseModel):
    """One macro dodge (+) or burn (-) on a portrait region, in stops (issue #154).

    `side` limits it to the image-left or image-right half of each face (split along the
    face's own axis); a dodge must be on the side the key light already comes from."""

    region: DodgeBurnRegion
    ev: float = Field(..., ge=-0.5, le=0.5, description="+ brighter, - darker")
    side: Literal["both", "left", "right"] = "both"


MAX_REBUILD_AREAS = 8
MAX_REBUILD_RADIUS = 0.06  # of the image width: a cluster of bumps, not a whole cheek


class SkinRebuildArea(BaseModel):
    """A round area of skin whose light is rebuilt (lumora.single.retouch.skin_rebuild)."""

    x: float = Field(..., ge=0, le=1, description="Centre, 0..1 from the left")
    y: float = Field(..., ge=0, le=1, description="Centre, 0..1 from the top")
    radius: float = Field(..., gt=0, le=MAX_REBUILD_RADIUS, description=(
        "Fraction of the image width; the area fades out over its outer third"))
    strength: float = Field(1.0, ge=0, le=1)


class RetouchParams(BaseModel):
    """Portrait retouching on the portrait masks (issues #51, #154-#156). Natural only:
    light and colour, never shape."""

    blemish_removal: float = Field(0.0, ge=0, le=1, description=(
        "Find and heal blemishes (acne, red marks, small dark spots) on the skin of every "
        "face; higher finds fainter ones. The spots become heal entries (by='blemish'). "
        "Needs a detected face"))
    keep_moles: bool = Field(True, description=(
        "With blemish_removal: leave moles (much darker, not red) on the face"))
    mole_heal: list[tuple[float, float]] = Field(default_factory=list, max_length=32,
                                                 description=(
        "With blemish_removal and keep_moles: moles healed anyway, one point (x, y in 0..1, "
        "from detect_blemishes' kept_moles) on each; the others are kept. To keep a few "
        "of many with keep_moles false, put them in heal_skip"))
    freckles: float = Field(0.4, ge=0, le=1, description=(
        "With blemish_removal: how far freckles fade (0 keeps them, 0.3-0.5 natural, "
        "0.8-1 commercial)"))
    blemish_body: bool = Field(False, description=(
        "With blemish_removal: also the skin away from the faces (neck, shoulders, arms). "
        "Off by default: skin-coloured fabric and hair there pass for skin"))
    heal_skip: list[tuple[float, float]] = Field(default_factory=list, max_length=64,
                                                 description=(
        "Points (x, y in 0..1) where spots found by blemish_removal / stray_hair_removal "
        "are left alone, e.g. a spot the close-ups show is not on skin"))
    keep_marks: list[tuple[float, float, float]] = Field(
        default_factory=list, max_length=32, description=(
        "Marks the skin steps leave as they are: [x, y, radius] in 0..1 (radius of the "
        "width, at most 0.02) on each mole or beauty mark kept (detect_blemishes' "
        "kept_moles). Heals already leave a kept mole; skin_refine, pore_refine, dodge "
        "and burn, colour evening and skin_rebuild would still fade it"))
    not_face: list[Outline] = Field(
        default_factory=list, max_length=4, description=(
        "Outlines (3-16 points x, y in 0..1 each) drawn round a hand or finger lying over a "
        "face: it is left out of the face and skin masks, so the face's retouch (refine, "
        "dodge and burn, colour evening) does not run over it. The outline is snapped to "
        "the hand's edge; draw it close, round the part on the face"))
    stray_hair_removal: float = Field(0.0, ge=0, le=1, description=(
        "Find and heal stray hairs (flyaways) over a plain backdrop and across the skin "
        "near each face; higher finds fainter ones. They become heal strokes (by='hair'). "
        "Needs a detected face"))
    under_eye: float = Field(0.0, ge=0, le=1, description=(
        "Soften dark circles and the shadow of bags: the smooth under-eye level and its "
        "blue/purple cast pulled toward the cheek skin (at most 75 %, texture kept). Needs "
        "the 'under_eyes' mask"))
    smile_lines: float = Field(0.0, ge=0, le=1, description=(
        "Fade the nasolabial folds: the fold's shadow lifted toward the cheek beside it, "
        "light only, crease and texture kept, never erased (0.3-0.5 natural, 0.8-1 "
        "commercial). Needs the 'smile_lines' mask"))
    teeth_whitening: float = Field(0.0, ge=0, le=1, description=(
        "Take yellow out of the teeth and lift them slightly. Needs the 'teeth' mask"))
    eye_brighten: float = Field(0.0, ge=0, le=1, description=(
        "Lift the iris (the darker part of the eyes) by up to 0.35 EV. Needs the 'eyes' "
        "mask"))
    skin_color_evening: float = Field(0.0, ge=0, le=1, description=(
        "Pull blotchy red/yellow patches of skin toward the surrounding skin colour; "
        "lightness and texture are kept. Needs the 'skin' mask"))
    skin_refine: float = Field(0.0, ge=0, le=1, description=(
        "Refine the skin: texture rougher than the face's own (bumps, a rough lit cheek) "
        "evened toward it and bumps' small domes flattened, pores and edges of light kept "
        "(luminance only). 0.3-0.5 polished, 0.7-0.9 high-end beauty. Needs the 'skin' "
        "and 'face' masks"))
    pore_refine: float = Field(0.0, ge=0, le=1, description=(
        "Press coarse pores and the speckle of oily glare down (bright and dark alike, "
        "pore size only): the face's light and shade, the nose's edges and highlight and "
        "the skin's finest grain stay, line-like edges and creases are kept. Unlike "
        "skin_refine it acts on skin that is coarse all over. 0.3-0.5 polished, 0.6-0.9 "
        "commercial; per region with pore_refine_regions. Needs the 'skin' and 'face' "
        "masks"))
    skin_grain: float = Field(0.0, ge=0, le=1, description=(
        "Fine, even luminance grain on the face's skin only: gives smoothed or rebuilt "
        "skin back a clear texture so it does not look like plastic (0.3-0.6). Needs the "
        "'skin' and 'face' masks"))
    skin_rebuild: list[SkinRebuildArea] = Field(
        default_factory=list, max_length=MAX_REBUILD_AREAS, description=(
        "Areas where a dense cluster of bumps, pits or acne (that heals leave alone: healed "
        "one by one it reads mottled) is rebuilt: the light and colour under it are made "
        "again from the skin round the bumps, pores and hairs kept, an edge of light kept "
        "in place. Mark only the cluster (temples, cheeks, forehead), never across an eye, "
        "a brow, the lips or the hairline; check the 'heals' close-up after"))
    skin_refine_regions: dict[SkinRegion, RegionStrength] = Field(
        default_factory=dict, description=(
        "skin_refine's strength per region, 0..1.5 (1 = as skin_refine): strongest where "
        "the skin is rough (stats.portrait.skin_regions roughness > 1.3), light on the "
        "nose, round the mouth and on even skin, so features stay distinct. 'brow_tail' "
        "is the skin by the brows (their fine tail hairs), 'rest' the skin in no other "
        "region (temples, beside the ears)"))
    pore_refine_regions: dict[SkinRegion, RegionStrength] = Field(
        default_factory=dict, description=(
        "pore_refine's strength per region, 0..1.5 (1 = as pore_refine), apart from "
        "skin_refine's: the nose can keep its pores pressed while skin_refine stays low "
        "there to keep the tip's highlight"))
    micro_dodge_burn: float = Field(0.0, ge=0, le=1, description=(
        "Even small light/dark patches and creases of the skin (luminance only, pores "
        "kept); 1 removes most of them. Needs the 'skin' and 'face' masks"))
    dodge_burn: list[DodgeBurn] = Field(default_factory=list, description=(
        "Macro dodge & burn: sculpt with light along the face's planes, never reshape"))
    shine_reduction: float = Field(0.0, ge=0, le=1, description=(
        "Tame oily hotspots on the face toward the surrounding skin colour, keeping them "
        "lit. Needs the 'face' mask"))
    skin_highlight_rolloff: float = Field(0.0, ge=0, le=1, description=(
        "Soft shoulder for bright skin (display values above 0.72). Needs the 'skin' mask"))
    sclera_whitening: float = Field(0.0, ge=0, le=1, description=(
        "Take redness out of the whites of the eyes (lightness and catchlights kept). "
        "Needs the 'eyes' mask"))


class ProtectParams(BaseModel):
    """Keep colour looks off the skin (issue #136)."""

    skin: float = Field(0.0, ge=0, le=1, description=(
        "Take this share of the HSL, colour grading, gradient map, selective colour and "
        "film look changes back off the skin ('skin' mask, or skin-like hues without it); "
        "exposure and tone still apply"))
    feathers: float = Field(0.0, ge=0, le=1, description=(
        "Inside the 'bird' mask, colour looks turn feather hues by at most 10 degrees and do "
        "not tint white ones, and highlights roll off before they clip. Set to 1 when a bird "
        "is found; 0 lets a look recolour the bird"))


class DeblurParams(Renamed):
    """Undo a slight movement of the subject (lumora.single.deblur, issue #120)."""

    OLD_NAMES = {"deg": "angle_deg"}

    amount: float = Field(0.0, ge=0, le=1, description=(
        "Take a slight motion blur (3-25 px) out of the bird or main subject; its length and "
        "direction are measured. 0.5-0.8 is natural; does nothing for missed focus"))
    mask: str = Field("bird", description="Named mask; 'subject' when there is no 'bird'")
    length: float = Field(0.0, ge=0, le=0.05, description=(
        "Measured movement, fraction of the longer side"))
    angle_deg: float = Field(0.0, ge=0, le=180, description="Measured direction, counter-clockwise")


class GroundParams(BaseModel):
    """Clean sand or snow (lumora.single.ground, issue #123). It replaces real ground, so
    tell the photographer: contests often forbid it."""

    clean: float = Field(0.0, ge=0, le=1, description=(
        "Take tracks, stains and broken crust off sand or snow, keeping its light, ripples, "
        "large things and their shadows. Only when asked for: the ground is rebuilt"))
    debris: float = Field(0.0, ge=0, le=1, description=(
        "Also take small dark bits off it; removes small plants too"))
    mask: str | MaskSpec = Field("foreground", description=(
        "The bare ground. Thin or small things on it (a board, a pole, branches) go with the "
        "stains: cut them out with segment_object and subtract them, {components: [{shape: "
        "{type: named, name: foreground}}, {op: subtract, shape: {type: named, name: "
        "board}}]}"))


class BackdropParams(BaseModel):
    """Even a studio / seamless backdrop (issue #159): inside `mask`, everything coarser
    than `detail_radius` (wrinkles, scuffs, uneven light) is replaced by a smooth quadratic
    fit of the backdrop; finer grain stays."""

    mask: str | MaskSpec | None = Field(None, description=(
        "The plain area to even out: a studio backdrop, or fog and clear sky with stains of "
        "colour. Leave people and things out, an edge taken in gets a hard rim"))
    amount: float = Field(0.0, ge=0, le=1, description=(
        "How far wrinkles, stains and uneven light in it give way to a smooth gradient"))
    detail_radius: float = Field(0.004, gt=0, le=0.02, description="Fraction of the diagonal")

    @model_validator(mode="after")
    def _needs_mask(self) -> BackdropParams:
        if self.amount > 0 and self.mask is None:
            raise ValueError("backdrop.amount > 0 needs a mask (e.g. a colour range of the "
                             "backdrop)")
        return self


class MonoParams(BaseModel):
    """Black-and-white conversion with a per-hue mixer (issue #155), like Lightroom's B&W
    panel: each weight brightens (+) or darkens (-) that hue's grey by up to one stop,
    scaled by saturation. All weights 0 is plain luminance. Colour grading after it tones
    the result."""

    enabled: bool = False
    red: float = Field(0.0, ge=-1, le=1, description=(
        "+ makes what was red brighter; the other colours alike"))
    orange: float = Field(0.0, ge=-1, le=1)
    yellow: float = Field(0.0, ge=-1, le=1)
    green: float = Field(0.0, ge=-1, le=1)
    aqua: float = Field(0.0, ge=-1, le=1)
    blue: float = Field(0.0, ge=-1, le=1)
    purple: float = Field(0.0, ge=-1, le=1)
    magenta: float = Field(0.0, ge=-1, le=1)


class LocalAdjustment(BaseModel):
    """An adjustment restricted to a mask.

    `mask` is either the name of a mask produced elsewhere (e.g. 'sky' from an AI model,
    passed to `render(..., masks=...)`) or a parametric `MaskSpec`.
    """

    mask: str | MaskSpec
    tone: ToneParams = ToneParams()
    color: ColorParams = ColorParams()
    presence: PresenceParams = PresenceParams()
    curve: ToneCurve = ToneCurve()
    hsl: HSLParams = HSLParams()
    detail: DetailParams = DetailParams()
    selective_color: SelectiveColorParams = SelectiveColorParams()
    feather_px: float = Field(0.0, description="Softens the edge of the mask")
    invert: bool = Field(False, description="Everywhere but the mask")
    amount: float = Field(1.0, ge=0, le=1, description="Strength of the whole adjustment")
    # Layer-style controls (issue #157)
    blend: BlendMode = Field("normal", description=(
        "How the adjusted layer combines with what is below: luminosity keeps colour "
        "(curves without saturation shifts), color keeps lightness"))
    band: Literal["all", "low", "high"] = Field("all", description=(
        "Keep only the low-frequency (tone/colour) or high-frequency (texture) part of the "
        "change, split at band_radius"))
    band_radius: float = Field(0.005, gt=0, le=0.03, description="Fraction of the diagonal")
    regrain: float = Field(0.0, ge=0, le=1, description=(
        "Re-add the fine grain the adjustment removed (avoids plastic-looking smoothing)"))


class FilmParams(BaseModel):
    stock: str | None = Field(None, description="Film look id, see list_film_stocks")
    strength: float = Field(1.0, ge=0, le=1, description=(
        "Of the stock's colour, curve and halation; not the grain or softness"))
    grain: float = Field(0.0, ge=0, le=1, description=(
        "Film grain, sized for a 35 mm frame. 1 = as strong as grain_film really is in a "
        "lab scan"))
    grain_film: str = Field("gold-400", description=(
        "Whose grain: a film or a version (film/version) from list_film_grains"))
    look_film: str | None = Field(None, description=(
        "Whose tone and colour: a film or a version (film/version) of the film library that has "
        "`look`. One roll as its scan shows it, not the film in general. `strength` applies"))
    look_cast: float = Field(1.0, ge=0, le=1, description=(
        "How much of look_film's cast greys take on. It comes from film, scan and light "
        "together: 1 = greys as in those scans, 0 = greys stay as they are"))
    halation: float = Field(0.0, ge=0, le=1, description="Red glow round bright lights")
    softness: float = Field(0.0, ge=0, le=1, description=(
        "Takes the hard digital edge off, like film and its scanner do. 1 = a 35 mm lab scan. "
        "Use it together with grain: sharp digital edges under grain look pasted on"))
    lut: str | None = Field(None, description="Path to a .cube or Hald CLUT .png")
    lut_strength: float = Field(1.0, ge=0, le=1)


class LightRays(BaseModel):
    """Beams that leave the bright openings of the picture, away from the light source
    (lumora.single.light). Without something bright near the line from the source there is
    no beam: light is extended, never invented."""

    x: float = Field(..., ge=-1, le=2, description=(
        "Where the light comes from (the sun, also behind clouds or outside the frame), "
        "0..1 of the width"))
    y: float = Field(..., ge=-1, le=2, description="0..1 of the height from the top")
    strength: float = Field(0.4, ge=0, le=1)
    length: float = Field(0.5, ge=0.05, le=1.5, description="Fraction of the diagonal")
    threshold: float = Field(0.7, ge=0.2, le=0.98, description=(
        "Display brightness from which something counts as an opening"))
    warmth: float = Field(0.0, ge=-1, le=1, description=(
        "0 = the colour of the opening itself, + warmer, - cooler"))
    aim_deg: float | None = Field(None, ge=0, le=360, description=(
        "Only beams in this direction: 0 right, 90 down, 180 left; null = all around"))
    spread_deg: float = Field(60.0, ge=5, le=360, description="Full angle around aim_deg")
    mask: str | MaskSpec | None = Field(None, description=(
        "Where beams may show, e.g. 'sky' or a far depth range; keeps near dark shapes "
        "in front of the light"))


class LightParams(BaseModel):
    """Shape the light that is in the picture (issue #125), after the local adjustments and
    in this order: sculpt, haze, rays, glow. Everything 0 is identity."""

    sculpt: float = Field(0.0, ge=0, le=1, description=(
        "Dodge and burn along the light that is there: lit slopes, clouds and walls get "
        "brighter, shaded ones darker, at most 1 stop; edges stay clean. 0.3-0.6 typical"))
    haze: float = Field(0.0, ge=0, le=1, description=(
        "Air between near and far: distant land takes the colour of the sky behind it, near "
        "land stays clear; needs masks sky and depth. 0.2-0.5 typical"))
    rays: list[LightRays] = Field(default_factory=list, max_length=4)
    glow: float = Field(0.0, ge=0, le=1, description=(
        "Soft bloom around bright areas (Orton effect); 0.15-0.4 typical"))
    glow_radius: float = Field(0.025, ge=0.003, le=0.1, description="Fraction of the diagonal")
    glow_threshold: float = Field(0.6, ge=0, le=0.95, description=(
        "Display brightness from which light starts to bloom"))
    glow_warmth: float = Field(0.0, ge=-1, le=1, description="+ warmer glow, - cooler")

    def is_identity(self) -> bool:
        return not (self.sculpt or self.haze or self.glow or any(r.strength for r in self.rays))


class HealSpot(BaseModel):
    """A spot or stroke to heal (lumora.single.heal)."""

    type: Literal["spot", "stroke"] = "spot"
    points: list[tuple[float, float]] = Field(
        ..., min_length=1, description="Normalised (x, y) from the top-left; a stroke is a "
                                       "polyline through them")
    radius: float = Field(0.01, gt=0, le=0.25, description="Fraction of the image width")
    source: tuple[float, float] | None = Field(
        None, description="Normalised offset (dx, dy) to copy texture from; null = auto")
    strength: float = Field(1.0, gt=0, le=1, description=(
        "How far the spot fades: 1 heals it, less leaves part of it (freckles)"))
    by: Literal["user", "detect", "ai", "blemish", "hair"] = Field(
        "user", description="Who placed it; 'blemish' / 'hair' entries come from "
                            "retouch.blemish_removal / stray_hair_removal and are detected "
                            "again when those change")


class ScriptedStep(BaseModel):
    """Pixels made outside by an AI's own script (lumora.single.scripted), adopted with
    submit_script. Applied after every other repair and before the grade."""

    id: str
    file: str = Field(..., description="The stored change; written by submit_script")
    strength: float = Field(1.0, ge=0, le=1)
    mask: str | MaskSpec | None = Field(None, description=(
        "Show the change only here; null = everywhere it was adopted"))
    note: str = ""
    made_on: str = Field("", description="Which repairs the picture held that was handed out")


def _mix_base(a: BaseParams, b: BaseParams, mixed: dict, t: float) -> dict:
    """Two camera looks fade into each other; a switch would show as a jump in a timelapse."""
    if a.profile != "camera" or b.profile != "camera":
        return mixed
    if a.curve != b.curve:
        import numpy as np

        from lumora.single.base import GENERAL_CURVE

        ca, cb = (np.array(p.curve or GENERAL_CURVE) for p in (a, b))
        xs = np.linspace(0, 1, 21)
        ys = (1 - t) * np.interp(xs, *ca.T) + t * np.interp(xs, *cb.T)
        mixed["curve"] = a.curve if t <= 0 else b.curve if t >= 1 else [
            (float(x), float(y)) for x, y in zip(xs, ys, strict=True)]
    if a.shift != b.shift:
        none = [(0.0, 0.0, 0.0)] * max(len(a.shift), len(b.shift))
        mixed["shift"] = [tuple(x + (y - x) * t for x, y in zip(r, s, strict=True))
                          for r, s in zip(a.shift or none, b.shift or none, strict=True)]
    if a.color != b.color:
        same = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        mixed["color"] = [tuple(x + (y - x) * t for x, y in zip(r, s, strict=True))
                          for r, s in zip(a.color or same, b.color or same, strict=True)]
    return mixed


class EditParams(BaseModel):
    base: BaseParams = BaseParams()
    lens: LensParams = LensParams()
    white_balance: WhiteBalanceParams = WhiteBalanceParams()
    calibration: CalibrationParams = CalibrationParams()
    tone: ToneParams = ToneParams()
    curve: ToneCurve = ToneCurve()
    presence: PresenceParams = PresenceParams()
    color: ColorParams = ColorParams()
    hsl: HSLParams = HSLParams()
    grading: ColorGradingParams = ColorGradingParams()
    palette: PaletteParams = PaletteParams()
    gradient_map: GradientMapParams = GradientMapParams()
    selective_color: SelectiveColorParams = SelectiveColorParams()
    mono: MonoParams = MonoParams()
    retouch: RetouchParams = RetouchParams()
    backdrop: BackdropParams = BackdropParams()
    protect: ProtectParams = ProtectParams()
    stars: StarParams = StarParams()
    detail: DetailParams = DetailParams()
    deblur: DeblurParams = DeblurParams()
    ground: GroundParams = GroundParams()
    local: list[LocalAdjustment] = []
    light: LightParams = LightParams()
    heal: list[HealSpot] = []
    scripted: list[ScriptedStep] = []
    film: FilmParams = FilmParams()
    geometry: GeometryParams = GeometryParams()
    effects: EffectsParams = EffectsParams()
    version: Literal[1] = 1

    def lerp(self, other: EditParams, t: float) -> EditParams:
        """Part `t` of the way to another parameter set (used for timelapse keyframes).

        Numbers, hues, curves and the camera look (base) are interpolated, a look that only
        one side has fades in or out; everything else (crops, masks, look ids) switches at
        t = 0.5.
        """
        from lumora.core.mix import mix_sections

        a, b = self.model_dump(), other.model_dump()
        merged = mix_sections(a, {k: v for k, v in b.items() if k not in ("local", "version")},
                              t, switch=0.5)
        merged["base"] = _mix_base(self.base, other.base, merged["base"], t)
        merged["local"] = a["local"] if t < 0.5 else b["local"]
        return EditParams.model_validate(merged)


def current_path(path: str) -> str:
    """Today's name of a dotted parameter path ("palette.warm_hue" was renamed)."""
    model: Any = EditParams
    out = []
    for key in path.split("."):
        if isinstance(model, type) and issubclass(model, BaseModel):
            key = current_name(model, key)
            field = model.model_fields.get(key)
            model = field.annotation if field else None
        out.append(key)
    return ".".join(out)
