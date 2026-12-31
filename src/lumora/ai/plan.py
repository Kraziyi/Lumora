"""Edit plans: what a grading model proposes, and how it becomes `EditParams`.

A model never touches pixels. It returns an `EditPlan` (scene analysis + the parameter
fields it wants to change + local adjustments + rationale). `apply_plan` validates the plan
against a whitelist, clamps out-of-range numbers to the `EditParams` bounds, resolves
semantic mask targets, and merges the result over the current edit. The deterministic
renderer does the rest.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

import numpy as np
from annotated_types import Ge, Gt, Le, Lt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from lumora.ai.task import TaskError, extract_json
from lumora.core.image import srgb_to_linear
from lumora.core.mix import mix_sections
from lumora.core.names import current_name, did_you_mean
from lumora.core.params import BlendMode, EditParams, LocalAdjustment
from lumora.masks.render import named_in, smoothstep
from lumora.masks.spec import LinearGradientMask, LuminanceRangeMask, MaskComponent, MaskSpec

PLAN_VERSION = "lumora.edit_plan/1"

# EditParams sections a model may change in a grading plan. Lens, base profile and LUT file
# paths stay under user control; geometry goes through the `framing` task (lumora.ai.framing),
# which keeps user-locked fields.
ALLOWED_GLOBAL: dict[str, set[str] | None] = {
    "white_balance": None,
    "tone": None,
    "curve": None,
    "presence": None,
    "color": None,
    "hsl": None,
    "grading": None,
    "palette": None,
    "gradient_map": None,
    "selective_color": None,
    "calibration": None,
    "retouch": None,
    "mono": None,
    "backdrop": None,
    "light": None,
    "protect": None,
    "stars": None,
    "detail": None,
    "deblur": {"amount"},
    "ground": None,
    "effects": None,
    "film": {"stock", "strength", "grain", "grain_film", "look_film", "look_cast", "halation",
             "softness"},
}
ALLOWED_LOCAL = ("tone", "curve", "color", "hsl", "presence", "detail", "selective_color")

# Semantic targets a model may name. Names with a matching mask in the request are used
# directly; "sky"/"foreground" fall back to a gradient at the model's horizon estimate.
SEMANTIC_TARGETS = ("sky", "foreground", "ground", "subject", "water", "mountain", "vegetation",
                    "milky_way", "people", "background", "face", "skin", "eyes", "brows",
                    "under_eyes", "smile_lines", "nose", "lips", "teeth", "cheekbones", "jaw",
                    "forehead", "person", "hair", "clothes", "bird", "bird_head", "bird_eye")
TARGET_ALIASES = {"mountains": "mountain", "trees": "vegetation",
                  "galaxy": "milky_way", "galactic_core": "milky_way", "ground": "foreground",
                  "eye": "eyes", "eyebrows": "brows", "brow": "brows", "lip": "lips",
                  "mouth": "lips", "under_eye": "under_eyes", "dark_circles": "under_eyes",
                  "nasolabial": "smile_lines", "laugh_lines": "smile_lines",
                  "cheeks": "cheekbones", "cheekbone": "cheekbones", "chin": "jaw",
                  "jawline": "jaw", "tooth": "teeth", "people": "person", "model": "person",
                  "body": "person", "subject": "person", "backdrop": "background",
                  "clothing": "clothes", "outfit": "clothes", "bird_body": "bird"}
HORIZON_FALLBACK = {"sky": False, "foreground": True, "ground": True}  # value: invert


class PlanError(TaskError):
    """The plan cannot be turned into valid EditParams."""


class SceneAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    genre: str = Field("other", description=(
        "e.g. milky_way, astro, aurora, night_city, blue_hour, golden_hour, sunset, sunrise, "
        "snow, forest, mountain, seascape, desert, fog, waterfall, cityscape, portrait, "
        "wildlife, other"))
    subjects: list[str] = []
    time_of_day: str | None = None
    lighting: str | None = None
    weather: str | None = None
    mood: str | None = None
    issues: list[str] = Field([], description="Technical problems seen in the preview")
    horizon_y: float | None = Field(
        None, ge=0, le=1, description="Horizon height, 0 = top edge, 1 = bottom edge")
    description: str = ""


Finish = Literal["natural", "crafted"]


class LightDesign(BaseModel):
    """What a crafted finish is built on, decided before any parameter."""

    model_config = ConfigDict(extra="ignore")

    light: str = Field(min_length=3, description=(
        "Where the light in the photo comes from and what it touches"))
    first_look: str = Field(min_length=3, description="The one place the eye goes first")
    quiet: str = Field(min_length=3, description="What gets darker, softer, less colourful")
    depth: str = Field("", description="How near, middle and far separate")
    colour: str = Field("", description="Colour of light against colour of shade")


class LocalEdit(BaseModel):
    """A local adjustment: either a semantic `target` or a parametric `mask`."""

    model_config = ConfigDict(extra="ignore")

    target: str | None = None
    mask: MaskSpec | None = None
    adjustments: dict[str, Any] = Field(
        default_factory=dict,
        description="Partial {tone, curve, color, hsl, presence, detail} for the masked area")
    invert: bool = False
    feather_px: float = Field(0.0, ge=0, le=500)
    amount: float = Field(1.0, ge=0, le=1)
    blend: BlendMode = "normal"
    band: Literal["all", "low", "high"] = "all"
    band_radius: float = Field(0.005, gt=0, le=0.03)
    regrain: float = Field(0.0, ge=0, le=1)
    reason: str = ""

    @model_validator(mode="after")
    def _one_mask(self) -> LocalEdit:
        if (self.target is None) == (self.mask is None):
            raise ValueError("a local edit needs exactly one of `target` or `mask`")
        return self


class Stage(BaseModel):
    """One step of a staged plan; each stage becomes an intermediate state people can see."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field("", description="Short label, e.g. 'tone', 'colour', 'sky', 'look'")
    adjustments: dict[str, Any] = Field(default_factory=dict)
    deltas: dict[str, Any] = Field(default_factory=dict)
    local: list[LocalEdit] = []
    remove_local: list[int] = []
    note: str = ""


class EditPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: str = PLAN_VERSION
    scene: SceneAnalysis = SceneAnalysis()
    intent: str = Field("", description="The look being aimed for, one sentence")
    light_design: LightDesign | None = Field(None, description="Finish crafted only")
    adjustments: dict[str, Any] = Field(
        default_factory=dict, description="Partial EditParams; only the fields to change")
    deltas: dict[str, Any] = Field(
        default_factory=dict,
        description="Partial EditParams of numbers added to the current values (relative)")
    local: list[LocalEdit] = Field([], description="Local adjustments to add")
    remove_local: list[int] = Field([], description="Indices of current local adjustments to drop")
    rationale: str = ""
    confidence: float = Field(0.5, ge=0, le=1)
    stages: list[Stage] = Field([], description=(
        "Optional ordered stages applied after the top-level changes; each one produces an "
        "intermediate state the photographer can see and branch from"))


def split_stages(plan: EditPlan) -> list[tuple[str, EditPlan]]:
    """The plan as an ordered list of (stage name, single-stage plan).

    Top-level changes form the first part; a plan without stages is one part named "".
    """
    parts: list[tuple[str, EditPlan]] = []
    if plan.adjustments or plan.deltas or plan.local or plan.remove_local or not plan.stages:
        parts.append(("", plan.model_copy(update={"stages": []})))
    for i, st in enumerate(plan.stages):
        parts.append((st.name or f"stage {i + 1}", EditPlan(
            scene=plan.scene, intent=plan.intent, adjustments=st.adjustments,
            deltas=st.deltas, local=st.local,
            remove_local=st.remove_local, rationale=st.note, confidence=plan.confidence)))
    return parts


# ---- sanitising -----------------------------------------------------------------------

def _bounds(field) -> tuple[float | None, float | None]:
    lo = hi = None
    for m in field.metadata:
        if isinstance(m, (Ge, Gt)):
            lo = float(m.ge if isinstance(m, Ge) else m.gt)
        elif isinstance(m, (Le, Lt)):
            hi = float(m.le if isinstance(m, Le) else m.lt)
    return lo, hi


def _sub_model(annotation) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    return None


def sanitize(model: type[BaseModel], data: Any, path: str, warnings: list[str],
             allowed: set[str] | None = None) -> dict[str, Any]:
    """Drop unknown/forbidden keys and clamp numbers to the field bounds of `model`.

    Values that pydantic will reject for other reasons (wrong types, malformed curves) are
    left in place so validation reports them.
    """
    if not isinstance(data, dict):
        warnings.append(f"{path}: expected an object, got {type(data).__name__}; ignored")
        return {}
    out: dict[str, Any] = {}
    for given, value in data.items():
        key = current_name(model, given, data)
        where = f"{path}.{key}" if path else key
        field = model.model_fields.get(key)
        if field is None or (allowed is not None and key not in allowed):
            hint = did_you_mean(key, allowed or model.model_fields) if field is None else ""
            warnings.append(f"{where}: not an editable field; ignored{hint}")
            continue
        sub = _sub_model(field.annotation)
        if sub is not None:
            out[key] = sanitize(sub, value, where, warnings)
            continue
        lo, hi = _bounds(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            out[key] = value
            continue
        v = float(value)
        if lo is not None and v < lo:
            warnings.append(f"{where}: {v:g} clamped to {lo:g}")
            v = lo
        if hi is not None and v > hi:
            warnings.append(f"{where}: {v:g} clamped to {hi:g}")
            v = hi
        out[key] = v
    return out


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_deltas(current: dict[str, Any], deltas: Any, path: str,
                    warnings: list[str]) -> dict[str, Any]:
    """Turn relative changes into absolute values: current + delta, for every number."""
    if not isinstance(deltas, dict):
        warnings.append(f"{path}: expected an object, got {type(deltas).__name__}; ignored")
        return {}
    out: dict[str, Any] = {}
    for key, d in deltas.items():
        where = f"{path}.{key}"
        cur = current.get(key) if isinstance(current, dict) else None
        if isinstance(d, dict):
            if isinstance(cur, dict):
                out[key] = _resolve_deltas(cur, d, where, warnings)
            else:
                warnings.append(f"{where}: not an editable field; ignored")
            continue
        num = (int, float)
        if isinstance(d, bool) or not isinstance(d, num):
            warnings.append(f"{where}: a delta must be a number; ignored")
            continue
        if cur is None and key == "temperature_k":
            warnings.append(f"{where}: no absolute white balance to change; use "
                            "color.temperature_shift instead; ignored")
            continue
        if isinstance(cur, bool) or not isinstance(cur, num):
            warnings.append(f"{where}: not a numeric field; ignored")
            continue
        out[key] = cur + d
    return out


# ---- masks ----------------------------------------------------------------------------

def horizon_mask(horizon_y: float, softness: float = 0.08) -> MaskSpec:
    """Gradient that is 1 above the horizon and 0 below it (sky approximation)."""
    y0 = max(0.0, horizon_y - softness)
    y1 = min(1.0, horizon_y + softness / 2)
    if y1 <= y0:
        y1 = min(1.0, y0 + 1e-3)
    return MaskSpec(components=[MaskComponent(
        shape=LinearGradientMask(x0=0.5, y0=y0, x1=0.5, y1=y1))])


SKIN_PRESENCE_MIN = {"clarity": -0.3, "texture": -0.5}  # skin never turns to wax (#155)


def _clamp_skin_presence(clean: dict[str, Any], warnings: list[str], where: str
                         ) -> dict[str, Any]:
    pres = clean.get("presence")
    if not isinstance(pres, dict):
        return clean
    for k, lo in SKIN_PRESENCE_MIN.items():
        if k in pres and pres[k] < lo:
            warnings.append(f"{where}.presence.{k}: {pres[k]:g} on skin clamped to {lo:g} "
                            "(keeps pores; lower turns skin to wax)")
            pres[k] = lo
    return clean


def _ordered_feather(edge: float, feather: float, ev: float, top: bool) -> float:
    """The least feather, at least `feather`, with which `ev` stops inside a brightness range
    do not turn tones round at its lower (or `top`) edge."""
    y = np.linspace(0.004, 1.0, 1000)
    stops = np.log2(srgb_to_linear(y))
    limit = 1.0 if top else edge
    f = feather
    while True:
        m = 1 - smoothstep(y, edge, edge + f) if top else smoothstep(y, edge - f, edge)
        # a little contrast must be left as well: a flat band is an outline too
        if (np.diff(stops + ev * m) >= 0.1 * np.diff(stops)).all() or f >= limit:
            return f
        f = min(limit, f * 1.1 + 0.005)


def _keep_tone_order(mask: MaskSpec, ev: float, inverted: bool, warnings: list[str],
                     where: str) -> MaskSpec:
    """Widen the feather of brightness ranges through which `ev` stops would make bright
    places darker than less bright ones: it draws a dark outline round bright clouds."""
    components = []
    for i, c in enumerate(mask.components):
        s = c.shape
        if isinstance(s, LuminanceRangeMask):
            turned = c.invert ^ (i > 0 and c.op == "subtract") ^ inverted ^ mask.invert
            e = (-ev if turned else ev) * c.opacity * mask.density
            top = e > 0
            edge = s.hi if top else s.lo
            if 0 < edge < 1 and e:
                start = max(s.feather, 1e-3)
                f = round(_ordered_feather(edge, start, e, top) + 5e-4, 3)
                if f > start + 1e-3:
                    warnings.append(
                        f"{where}.mask: luminance feather {s.feather:g} widened to {f:g}; "
                        f"{ev:+g} EV through a narrower edge makes brighter places darker than "
                        "their surroundings (an outline round clouds)")
                    c = c.model_copy(update={"shape": s.model_copy(
                        update={"feather": min(1.0, f)})})
        components.append(c)
    return mask.model_copy(update={"components": components})


def resolve_local(edit: LocalEdit, scene: SceneAnalysis, available_masks: set[str],
                  warnings: list[str], where: str) -> LocalAdjustment | None:
    adj = {k: v for k, v in edit.adjustments.items()}
    for k in list(adj):
        if k not in ALLOWED_LOCAL:
            warnings.append(f"{where}.adjustments.{k}: not editable locally; ignored")
            del adj[k]
    clean = sanitize(LocalAdjustment, adj, f"{where}.adjustments", warnings)
    invert = edit.invert
    have = ", ".join(sorted(available_masks)) or "none"
    if edit.mask is not None:
        mask: str | MaskSpec = edit.mask
        missing = sorted(named_in(mask) - available_masks)
        if missing:
            raise PlanError(f"{where}: unknown mask {', '.join(missing)}; available masks: "
                            f"{have}")
    else:
        name = edit.target.strip().lower()
        alias = TARGET_ALIASES.get(name)
        if name in available_masks:
            mask = name
        elif alias in available_masks:
            mask = alias
        elif name in HORIZON_FALLBACK and scene.horizon_y is not None:
            mask = horizon_mask(scene.horizon_y)
            invert = invert != HORIZON_FALLBACK[name]
            warnings.append(f"{where}: no '{name}' mask available; "
                            f"approximated with a gradient at horizon_y={scene.horizon_y:g}")
        else:
            warnings.append(f"{where}: no mask for target '{name}'; local edit dropped "
                            f"(available masks: {have})")
            return None
    ev = (clean.get("tone") or {}).get("exposure_ev", 0.0) * edit.amount
    if ev and isinstance(mask, MaskSpec) and edit.blend == "normal" and edit.band == "all":
        mask = _keep_tone_order(mask, ev, invert, warnings, where)
    if mask == "skin":
        clean = _clamp_skin_presence(clean, warnings, where)
    try:
        return LocalAdjustment(mask=mask, invert=invert, feather_px=edit.feather_px,
                               amount=edit.amount, blend=edit.blend, band=edit.band,
                               band_radius=edit.band_radius, regrain=edit.regrain, **clean)
    except ValidationError as e:
        raise PlanError(f"{where}: {e}") from e


# ---- heal ------------------------------------------------------------------------------

MAX_AI_HEAL = 200  # spots per plan
MAX_AI_HEAL_RADIUS = 0.03  # of the image width: blemishes, stray hairs, lint; not objects
MAX_AI_STROKE_POINTS = 24


def _sanitize_heal(value: Any, warnings: list[str]) -> list[dict[str, Any]] | None:
    """`adjustments.heal` from a model: the complete list of the model's own heal spots
    (replacing the ones it placed before; the photographer's and detected ones stay).
    Points are clamped into the frame, radii to MAX_AI_HEAL_RADIUS, the source is always
    chosen automatically. None when the plan has no `heal`."""
    if value is None:
        return None
    if not isinstance(value, list):
        warnings.append("adjustments.heal: must be a list of spots; ignored")
        return None
    out: list[dict[str, Any]] = []
    for i, v in enumerate(value):
        where = f"adjustments.heal[{i}]"
        if len(out) >= MAX_AI_HEAL:
            warnings.append(f"adjustments.heal: more than {MAX_AI_HEAL} spots; the rest "
                            "ignored (use retouch.blemish_removal for many blemishes)")
            break
        if not isinstance(v, dict):
            warnings.append(f"{where}: not an object; ignored")
            continue
        pts = v.get("points")
        if pts is None and "x" in v and "y" in v:
            pts = [[v["x"], v["y"]]]
        try:
            pts = [(float(np.clip(float(x), 0, 1)), float(np.clip(float(y), 0, 1)))
                   for x, y in pts][:MAX_AI_STROKE_POINTS]
            r = float(v.get("radius", 0.006))
        except (TypeError, ValueError):
            warnings.append(f"{where}: points must be [[x, y], ...] in 0..1; ignored")
            continue
        if not pts or not np.isfinite(r) or r <= 0:
            warnings.append(f"{where}: no points or no radius; ignored")
            continue
        if r > MAX_AI_HEAL_RADIUS:
            warnings.append(f"{where}.radius: {r:g} clamped to {MAX_AI_HEAL_RADIUS}")
            r = MAX_AI_HEAL_RADIUS
        if v.get("source") is not None:
            warnings.append(f"{where}.source: chosen automatically; ignored")
        kind = "stroke" if len(pts) > 1 else "spot"
        out.append({"type": kind, "points": pts, "radius": r, "source": None, "by": "ai"})
    return out


def _sanitize_rebuild(value: Any, warnings: list[str]) -> list[dict[str, Any]]:
    """`retouch.skin_rebuild` from a model: areas clamped into the frame and to
    MAX_REBUILD_RADIUS, at most MAX_REBUILD_AREAS, malformed ones dropped."""
    from lumora.core.params import MAX_REBUILD_AREAS, MAX_REBUILD_RADIUS

    where = "adjustments.retouch.skin_rebuild"
    if not isinstance(value, list):
        warnings.append(f"{where}: must be a list of areas; ignored")
        return []
    out: list[dict[str, Any]] = []
    for i, v in enumerate(value):
        if len(out) >= MAX_REBUILD_AREAS:
            warnings.append(f"{where}: more than {MAX_REBUILD_AREAS} areas; the rest ignored")
            break
        try:
            x, y, r = float(v["x"]), float(v["y"]), float(v["radius"])
            st = float(v.get("strength", 1.0))
        except (TypeError, KeyError, ValueError, AttributeError):
            warnings.append(f"{where}[{i}]: needs x, y and radius; ignored")
            continue
        if not all(np.isfinite([x, y, r, st])) or r <= 0:
            warnings.append(f"{where}[{i}]: not a usable area; ignored")
            continue
        if r > MAX_REBUILD_RADIUS:
            warnings.append(f"{where}[{i}].radius: {r:g} clamped to {MAX_REBUILD_RADIUS}")
            r = MAX_REBUILD_RADIUS
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= st <= 1):
            warnings.append(f"{where}[{i}]: clamped into the frame / 0..1 strength")
        out.append({"x": float(np.clip(x, 0, 1)), "y": float(np.clip(y, 0, 1)),
                    "radius": r, "strength": float(np.clip(st, 0, 1))})
    return out


# ---- apply ----------------------------------------------------------------------------

def apply_plan(current: EditParams, plan: EditPlan, available_masks: set[str] | None = None,
               strength: float = 1.0) -> tuple[EditParams, list[str]]:
    """Merge `plan` (all its stages, in order) over `current`.

    Returns the new params and a list of warnings. strength scales the plan: 0 keeps
    `current`, 1 applies the plan as proposed. Global numbers are interpolated; new local
    adjustments get their `amount` scaled. Raises PlanError if the result is not valid.
    """
    states = apply_stages(current, plan, available_masks, strength)
    return states[-1][1], [w for _, _, ws in states for w in ws]


def apply_stages(current: EditParams, plan: EditPlan, available_masks: set[str] | None = None,
                 strength: float = 1.0) -> list[tuple[str, EditParams, list[str]]]:
    """Apply a plan stage by stage: [(stage name, params after it, its warnings)]."""
    out = []
    for name, part in split_stages(plan):
        current, warnings = _apply_one(current, part, available_masks, strength)
        if name:
            warnings = [f"[{name}] {w}" for w in warnings]
        out.append((name, current, warnings))
    return out


def _apply_one(current: EditParams, plan: EditPlan, available_masks: set[str] | None,
               strength: float) -> tuple[EditParams, list[str]]:
    warnings: list[str] = []
    available_masks = {m.lower() for m in (available_masks or set())}
    strength = float(min(max(strength, 0.0), 1.0))

    adjustments = copy.deepcopy(plan.adjustments)
    if plan.deltas:
        rel = _resolve_deltas(current.model_dump(), plan.deltas, "deltas", warnings)
        for section, value in rel.items():
            fixed = adjustments.get(section)
            if isinstance(fixed, dict) and isinstance(value, dict):
                for k in set(fixed) & set(value):
                    warnings.append(f"deltas.{section}.{k}: also set in adjustments; "
                                    "the absolute value wins")
                adjustments[section] = _deep_merge(value, fixed)
            elif section not in adjustments:
                adjustments[section] = value

    patch: dict[str, Any] = {}
    ai_heal = _sanitize_heal(adjustments.pop("heal", None), warnings)
    for section, value in adjustments.items():
        if section not in ALLOWED_GLOBAL:
            warnings.append(f"adjustments.{section}: not editable by a model; ignored")
            continue
        field = EditParams.model_fields[section]
        if section == "retouch" and isinstance(value, dict) and "skin_rebuild" in value:
            value = dict(value)
            value["skin_rebuild"] = _sanitize_rebuild(value["skin_rebuild"], warnings)
        patch[section] = sanitize(field.annotation, value, f"adjustments.{section}", warnings,
                                  allowed=ALLOWED_GLOBAL[section])

    stock = patch.get("film", {}).get("stock")
    if stock is not None:
        from lumora.single.film import STOCKS

        if stock not in STOCKS:
            warnings.append(f"adjustments.film.stock: unknown film look '{stock}'; ignored")
            del patch["film"]["stock"]
    grain_film = patch.get("film", {}).get("grain_film")
    if grain_film is not None:
        from lumora.filmdata import library
        from lumora.single.film import GRAINS, grain_params

        try:
            if grain_film not in GRAINS:  # the edit names the version, not "the default"
                grain_params(grain_film)
                patch["film"]["grain_film"] = library.resolve(grain_film)
        except ValueError as e:
            warnings.append(f"adjustments.film.grain_film: {e}; ignored")
            del patch["film"]["grain_film"]
    look_film = patch.get("film", {}).get("look_film")
    if look_film is not None:
        from lumora.filmdata import library

        try:
            library.look(look_film)
            patch["film"]["look_film"] = library.resolve(look_film)
        except ValueError as e:
            warnings.append(f"adjustments.film.look_film: {e}; ignored")
            del patch["film"]["look_film"]

    base = current.model_dump()
    merged = _deep_merge(base, patch)
    if strength < 1.0:
        merged = {**merged, **mix_sections(base, {k: merged[k] for k in patch}, strength)}

    local = list(current.local)
    drop = set()
    for i in plan.remove_local:
        if 0 <= i < len(local):
            drop.add(i)
        else:
            warnings.append(f"remove_local: no local adjustment #{i}")
    local = [la for i, la in enumerate(local) if i not in drop]
    for i, edit in enumerate(plan.local):
        la = resolve_local(edit, plan.scene, available_masks, warnings, f"local[{i}]")
        if la is not None:
            if strength < 1.0:
                la = la.model_copy(update={"amount": la.amount * strength})
            local.append(la)
    merged["local"] = [la.model_dump() for la in local]
    if ai_heal is not None:
        keep = [hs for hs in merged["heal"] if hs["by"] != "ai"]
        merged["heal"] = keep + ([] if strength <= 0 else ai_heal)
    _cap_hue(base, merged, warnings)

    try:
        out = EditParams.model_validate(merged)
    except ValidationError as e:
        raise PlanError(str(e)) from e
    if "light" in patch:
        for i, r in enumerate(out.light.rays):
            missing = sorted(named_in(r.mask) - available_masks) if r.mask is not None else []
            if missing:
                raise PlanError(f"light.rays[{i}]: unknown mask {', '.join(missing)}; "
                                "available masks: " + (", ".join(sorted(available_masks))
                                                       or "none"))
    return out, warnings


# ---- hue cap --------------------------------------------------------------------------

HUE_CAP_DEG = 20.0  # summed HSL hue shift per band, global plus every local adjustment
# (or the strongest single shift, if larger: one band alone keeps its full +-30 degrees)
HUE_UNIT_DEG = 30.0  # hsl.<band>.hue = 1 is 30 degrees


def _hue_sources(d: dict[str, Any], band: str) -> list[tuple[dict[str, Any], str]]:
    out = [(d["hsl"][band], "hsl")]
    out += [(la["hsl"][band], f"local[{i}].hsl") for i, la in enumerate(d.get("local", []))]
    return out


def _cap_hue(current: dict[str, Any], merged: dict[str, Any], warnings: list[str]) -> None:
    """Hue shifts stack: a pixel in a local adjustment gets the global and the local shift
    of a band. Scale the shifts this plan changed so the sum stays within HUE_CAP_DEG, or
    within the strongest single shift when that is larger (issue #63); values the plan did
    not change (e.g. the photographer's) are kept."""
    from lumora.core.params import HSL_BANDS

    cur_local = current.get("local", [])
    for band in HSL_BANDS:
        src = _hue_sources(merged, band)
        total = sum(h["hue"] for h, _ in src) * HUE_UNIT_DEG
        cap = max(HUE_CAP_DEG, max(abs(h["hue"]) for h, _ in src) * HUE_UNIT_DEG)
        if abs(total) <= cap + 1e-6:
            continue
        old = [current["hsl"][band]["hue"]] + [
            la["hsl"][band]["hue"] for la in cur_local]
        changed = [i for i, (h, _) in enumerate(src)
                   if i >= len(old) or h["hue"] != old[i]]
        if not changed:
            continue
        fixed = sum(h["hue"] for i, (h, _) in enumerate(src) if i not in changed)
        moving = sum(src[i][0]["hue"] for i in changed)
        room = np.sign(total) * cap / HUE_UNIT_DEG - fixed
        f = float(np.clip(room / moving, 0.0, 1.0)) if moving else 1.0
        for i in changed:
            src[i][0]["hue"] = round(src[i][0]["hue"] * f, 4)
        names = ", ".join(f"{src[i][1]}.{band}.hue" for i in changed)
        warnings.append(f"{names}: summed hue shift {total:+.0f} deg capped at "
                        f"{cap:.0f} deg")


# ---- locks ----------------------------------------------------------------------------

def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """{"tone": {"exposure_ev": 1}} -> {"tone.exposure_ev": 1}; lists are leaves."""
    if not isinstance(d, dict):
        return {prefix: d}
    out: dict[str, Any] = {}
    for k, v in d.items():
        out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    return out


def changed_paths(before: EditParams, after: EditParams) -> list[str]:
    """Dotted paths of every field that differs (local adjustments count as `local`)."""
    a, b = flatten(before.model_dump(mode="json")), flatten(after.model_dump(mode="json"))
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def is_locked(path: str, locks: list[str] | set[str]) -> bool:
    return any(path == lk or path.startswith(lk + ".") for lk in locks)


def lock_violations(before: EditParams, after: EditParams, locks: list[str] | set[str]
                    ) -> list[str]:
    return [p for p in changed_paths(before, after) if is_locked(p, locks)]


def drop_locked(plan: EditPlan, locks: list[str] | set[str]) -> EditPlan:
    """A copy of `plan` without changes to locked fields (used for rule-based answers)."""
    if not locks:
        return plan

    def prune(d: dict[str, Any], prefix: str) -> dict[str, Any]:
        out = {}
        for k, v in d.items():
            path = f"{prefix}.{k}" if prefix else k
            if is_locked(path, locks):
                continue
            out[k] = prune(v, path) if isinstance(v, dict) else v
        return out

    keep_local = not is_locked("local", locks)

    def stage(part):
        return {"adjustments": prune(part.adjustments, ""), "deltas": prune(part.deltas, ""),
                "local": part.local if keep_local else [],
                "remove_local": part.remove_local if keep_local else []}

    stages = [st.model_copy(update=stage(st)) for st in plan.stages]
    return plan.model_copy(update={**stage(plan), "stages": stages})


def drop_light(plan: EditPlan) -> tuple[EditPlan, list[str]]:
    """`plan` without light shaping, which only a crafted finish may use."""
    def without(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "light"}

    parts = [plan, *plan.stages]
    if not any("light" in p.adjustments or "light" in p.deltas for p in parts):
        return plan, []
    stages = [st.model_copy(update={"adjustments": without(st.adjustments),
                                    "deltas": without(st.deltas)}) for st in plan.stages]
    return plan.model_copy(update={
        "adjustments": without(plan.adjustments), "deltas": without(plan.deltas),
        "stages": stages}), ["light: sculpt, rays and glow need finish 'crafted'; ignored"]


def parse_plan(text: str) -> EditPlan:
    """Parse a model reply into an EditPlan. Accepts bare JSON or JSON inside a code fence."""
    try:
        data = extract_json(text)
    except TaskError as e:
        raise PlanError(str(e)) from e
    try:
        return EditPlan.model_validate(data)
    except ValidationError as e:
        raise PlanError(str(e)) from e
