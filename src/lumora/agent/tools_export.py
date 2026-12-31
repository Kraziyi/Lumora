"""Tools for what goes into exported files (#130, #134)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from lumora.agent.registry import Decision, tool
from lumora.core.export import ColorSpace, ExportOptions

_CAPTION = Decision("Title, caption and keywords for the file; nothing is written before the "
                    "user agrees.", "caption", "no suggestion")


class ExportLayersInput(BaseModel):
    input_path: str
    output_path: str = Field(..., description=".psd")
    node: str | None = Field(None, description="State to export (default HEAD)")
    regions: list[str] = Field([], description="Masks to also cut the finished picture into, "
                                               "e.g. sky, foreground, or one you made")
    color_space: ColorSpace = Field("srgb", description="Of the PSD, with its ICC profile")
    max_side: int | None = Field(None, ge=16)
    strip_gps: bool | None = Field(None, description=(
        "Leave out the location; null = decide by what the photo shows"))


@tool("edit_export_layers", "Layered 16-bit PSD of an edit for Photoshop: the photo before the "
      "edit, the global edit, every local adjustment behind its own mask, and regions as "
      "separate layers.", ExportLayersInput, category="export")
def edit_export_layers_tool(inp: ExportLayersInput) -> dict[str, Any]:
    """A state as a layered 16-bit PSD for Photoshop: the photo before the edit, the global
    edit, each local adjustment with its mask (group "Local adjustments"), and `regions` (sky,
    foreground, any named mask) as cut-outs of the finished picture. Left as it is, the stack
    shows the finished picture. Needs the `psd` extra; `composite_meteors` writes one with
    `layers_path`, every meteor on its own layer."""
    from lumora.ai.session import EditSession

    s = EditSession.open(inp.input_path)
    try:
        return s.export_layers(inp.output_path, inp.node, ExportOptions(
            color_space=inp.color_space, max_side=inp.max_side, strip_gps=inp.strip_gps),
            regions=inp.regions)
    except (KeyError, ValueError, RuntimeError) as e:
        return {"rejected": True, "reason": str(e)}


class PrepareCaptionInput(BaseModel):
    input_path: str
    prompt: str | None = Field(None, description="What the photographer says about the photo")
    include_spec: bool = Field(False, description="Also return full instructions and schema")


@tool("prepare_caption", "Start suggesting a title, caption and keywords for a photo. Look at "
      "the preview, then call submit_caption.", PrepareCaptionInput, category="export",
      decision=_CAPTION)
def prepare_caption_tool(inp: PrepareCaptionInput) -> dict[str, Any]:
    """Suggest a title, caption and keywords from the preview; the suggestion is kept, not
    written."""
    from lumora.ai import external
    from lumora.ai.caption import prepare_caption

    return external.describe(prepare_caption(inp.input_path, inp.prompt), inp.include_spec)


class SubmitCaptionInput(BaseModel):
    request: str
    plan: dict[str, Any] = Field(..., description="{title, caption, keywords, reason}")
    decided_by: str = "external-agent"


@tool("submit_caption", "Submit the suggestion for a prepare_caption request. It is kept, not "
      "written: show it to the user, then call set_caption.", SubmitCaptionInput,
      category="export")
def submit_caption_tool(inp: SubmitCaptionInput) -> dict[str, Any]:
    from lumora.ai.caption import submit_caption
    from lumora.ai.task import TaskError

    try:
        return submit_caption(inp.request, inp.plan, inp.decided_by)
    except TaskError as e:
        return {"rejected": True, "reason": str(e)}


class SetCaptionInput(BaseModel):
    input_path: str
    title: str | None = Field(None, description="null leaves it as it is")
    caption: str | None = Field(None, description="null leaves it as it is")
    keywords: list[str] | None = Field(None, description="Replaces the whole list; null leaves it")
    use_suggestion: bool = Field(False, description="Take the suggested words for the fields "
                                                    "not given here")
    clear: bool = Field(False, description="Remove title, caption and keywords")


@tool("set_caption", "Set the title, caption and keywords written into every export of a photo. "
      "Only call it with words the user gave or agreed to.", SetCaptionInput, category="export")
def set_caption_tool(inp: SetCaptionInput) -> dict[str, Any]:
    """The words the user gave or agreed to; every later export carries them (XMP), with the
    author, copyright and contact of `[export]` in `config.toml`."""
    from lumora.ai.caption import confirm_caption

    try:
        return confirm_caption(inp.input_path, inp.title, inp.caption, inp.keywords,
                               inp.use_suggestion, inp.clear)
    except ValueError as e:
        return {"rejected": True, "reason": str(e)}


class SoftProofInput(BaseModel):
    input_path: str
    printer_icc: str = Field(..., description="ICC profile of the printer and paper")
    output_path: str = Field(..., description="JPEG: the picture with colours the printer "
                                              "cannot reproduce painted magenta")
    node: str | None = Field(None, description="State to proof (default HEAD)")


@tool("soft_proof", "Before printing: which colours of an edit the printer and paper cannot "
      "reproduce, as a share of the picture and a marked image. Changes nothing.",
      SoftProofInput, category="export")
def soft_proof_tool(inp: SoftProofInput) -> dict[str, Any]:
    """Colours of an edit a printer cannot reproduce (its ICC profile): share of the picture
    and a marked image; needs the `proof` extra."""
    from pathlib import Path

    from lumora.ai.session import EditSession
    from lumora.core.frames import encode_jpeg
    from lumora.core.io import to_display
    from lumora.single.proof import out_of_gamut, proof_view

    s = EditSession.open(inp.input_path)
    out = Path(inp.output_path)
    if out.resolve() == s.image:
        return {"rejected": True, "reason": "refusing to overwrite the source image"}
    try:
        s._ensure_root()
        img = s.rendered(inp.node, 1600)
        mask = out_of_gamut(img, inp.printer_icc)
    except (KeyError, ValueError, OSError, RuntimeError) as e:
        return {"rejected": True, "reason": str(e)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_jpeg(proof_view(to_display(img), mask), 90))
    return {"output": str(out), "out_of_gamut_pct": round(float(mask.mean()) * 100, 2)}
