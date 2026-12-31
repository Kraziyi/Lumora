"""Tools for what the lens did to a photo: its profile (#131) and colour fringes (#127)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.agent.tools_common import ImageInput


class LensProfileInput(BaseModel):
    input_path: str
    lens: str | None = Field(None, description="Lens name, when the photo does not record it "
                                               "(manual or adapted lenses)")
    remove: bool = Field(False, description="Take the profile off again")


@tool("lens_profile", "Correct a lens by its measured profile: distortion, corner darkening and "
      "lateral colour; found by camera, lens, focal length and aperture. RAW files get it "
      "when their edit starts; call this for other files, to name a lens, or to remove it. "
      "Cameras already correct most JPEGs: check that straight lines are bent before adding a "
      "profile to one.", LensProfileInput, category="single")
def lens_profile_tool(inp: LensProfileInput) -> dict[str, Any]:
    """Correct distortion, corner darkening and lateral colour with the lens's measured profile
    (lensfun, `lens` extra), found by camera, lens, focal length and aperture; `lens` names it
    when EXIF does not, `remove` takes it off; `note` says what was done or why nothing was."""
    from lumora.ai.session import EditSession
    from lumora.single import lens_profile

    s = EditSession.open(inp.input_path)
    s._ensure_root()
    cur = s.current()
    if inp.remove:
        profile, note = None, "lens profile removed"
    else:
        fr = s.frame()
        h, w = fr.data.shape[:2]
        profile, note = lens_profile.lookup(fr.exif or {}, w, h, inp.lens)
        if profile is None:  # nothing found: keep what is there
            profile = cur.lens.profile
    if profile != cur.lens.profile:
        s.add_node("ai", params=cur.model_copy(update={
            "lens": cur.lens.model_copy(update={"profile": profile})}), by="profile",
            label=note, extra={"task": "lens_profile"})
    return {"image": str(s.image), "node": s.state.head, "note": note,
            "profile": profile.name if profile else None}


@tool("measure_fringing", "Measure purple/green fringes along high-contrast edges: share of "
      "edges, strength and the worst places. Measurement only.", ImageInput, category="single")
def measure_fringing_tool(inp: ImageInput) -> dict[str, Any]:
    """Purple and green fringes along high-contrast edges: share of edges, chroma, worst
    places; measures only."""
    from lumora.ai.session import EditSession
    from lumora.single.defringe import measure_fringing

    return measure_fringing(EditSession.open(inp.input_path).frame().data)


_DECISION = Decision("How much purple and green edge fringing to remove, optionally only inside "
                     "a mask; user-set amounts stay locked.", "defringe",
                     "amounts from the measured fringe strength; none when invisible")


class PrepareDefringeInput(BaseModel):
    input_path: str
    prompt: str | None = None
    include_spec: bool = Field(False, description="Also return full instructions and schema")


@tool("prepare_defringe", "Start an AI decision on removing colour fringes: the measurement and "
      "enlarged looks at the worst edges. Decide, then call submit_defringe.",
      PrepareDefringeInput, category="ai", decision=_DECISION)
def prepare_defringe_tool(inp: PrepareDefringeInput) -> dict[str, Any]:
    """Prepare a decision on colour fringes: the measurement and enlarged looks at the worst
    edges."""
    from lumora.ai import external
    from lumora.ai.fringing import prepare_defringe

    return external.describe(prepare_defringe(inp.input_path, inp.prompt), inp.include_spec)


class SubmitDefringeInput(BaseModel):
    request: str
    plan: dict[str, Any]
    output_path: str | None = None
    decided_by: str = "external-agent"


@tool("submit_defringe", "Submit the plan for a prepare_defringe request; recorded in the edit "
      "history.", SubmitDefringeInput, category="ai")
def submit_defringe_tool(inp: SubmitDefringeInput) -> dict[str, Any]:
    """Submit a defringe plan; recorded as a state."""
    from lumora.ai.fringing import submit_defringe
    from lumora.ai.task import TaskError

    try:
        return submit_defringe(inp.request, inp.plan, inp.decided_by, inp.output_path)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


class AutoDefringeInput(BaseModel):
    input_path: str
    prompt: str | None = None
    provider: str | None = None
    plan: dict[str, Any] | None = Field(None, description='{"purple": 0..1, "green": 0..1, '
                                                          '"mask": name or null}')
    decided_by: str = "external-agent"
    output_path: str | None = None


@tool("auto_defringe", "Remove purple/green edge fringes in one call: with a direct plan, a "
      "built-in provider chain, or the rule.", AutoDefringeInput, category="ai",
      decision=_DECISION)
def auto_defringe_tool(inp: AutoDefringeInput) -> dict[str, Any]:
    """Defringe in one step from a given plan, a built-in provider or the rule."""
    from lumora.ai.fringing import auto_defringe
    from lumora.ai.task import TaskError

    try:
        return auto_defringe(inp.input_path, inp.prompt, inp.provider, inp.plan,
                             inp.decided_by, inp.output_path)
    except (TaskError, ValueError) as e:
        return {"rejected": True, "reason": str(e)}
